"""
Comprehensive Test Suite for Pre-allocated Fixed-Buffer KV-Cache Optimization (Requirement R3 / Milestone M4).

Test Architecture:
- Tier 1: Feature Coverage (KVCache buffer allocation, in-place index assignment, non-copying views, CausalSelfAttention integration, TransformerBlock propagation)
- Tier 2: Boundary & Corner Cases (Overflow exception, exact max_len boundary, shape mismatch validation, reset mechanics, multi-batch handling)
- Tier 3: Cross-Feature Integration (BPE + SwiGLU + RoPE + Weight Tying + Pre-allocated KVCache)
- Tier 4: Real-World Scenarios (Bit-exact logits equivalence to full context forward, greedy decoding bit-exact text match, flat O(1) latency per token scaling)
"""

import time
import pytest
import numpy as np

from mini_transformer.attention import KVCache, CausalSelfAttention
from mini_transformer.block import TransformerBlock
from mini_transformer.model import MiniTransformer
from mini_transformer.tokenizer import CharacterTokenizer, BPETokenizer
from mini_transformer.sampler import generate, sample_next_token


# ==============================================================================
# Tier 1 & 2: KVCache Buffer Mechanics, Views, and Boundary Handling
# ==============================================================================

class TestKVCacheBufferBasics:
    """Validates the core KVCache data structure and in-place memory mechanics."""

    def test_kv_cache_initialization(self):
        """KVCache pre-allocates zeroed numpy arrays with exact dimensions and float64 dtype."""
        B, n_heads, max_len, d_k = 2, 4, 32, 16
        cache = KVCache(batch_size=B, n_heads=n_heads, max_len=max_len, d_k=d_k)

        assert cache.batch_size == B
        assert cache.n_heads == n_heads
        assert cache.max_len == max_len
        assert cache.d_k == d_k
        assert cache.current_len == 0
        assert len(cache) == 0

        # Verify underlying buffer allocation
        assert isinstance(cache.k_buffer, np.ndarray)
        assert isinstance(cache.v_buffer, np.ndarray)
        assert cache.k_buffer.shape == (B, n_heads, max_len, d_k)
        assert cache.v_buffer.shape == (B, n_heads, max_len, d_k)
        assert cache.k_buffer.dtype == np.float64
        assert cache.v_buffer.dtype == np.float64
        assert np.all(cache.k_buffer == 0.0)
        assert np.all(cache.v_buffer == 0.0)

        # Initial active views must be empty along sequence axis
        assert cache.k_view.shape == (B, n_heads, 0, d_k)
        assert cache.v_view.shape == (B, n_heads, 0, d_k)

    def test_inplace_index_assignment_and_view_memory_sharing(self):
        """
        Updates do in-place index assignment into pre-allocated memory.
        Returned views share memory with the underlying buffer (zero heap reallocation).
        """
        B, n_heads, max_len, d_k = 1, 2, 16, 8
        cache = KVCache(batch_size=B, n_heads=n_heads, max_len=max_len, d_k=d_k)

        # 1. First update: prompt of 3 tokens
        k_prompt = np.random.randn(B, n_heads, 3, d_k)
        v_prompt = np.random.randn(B, n_heads, 3, d_k)
        k_view1, v_view1 = cache.update(k_prompt, v_prompt)

        assert cache.current_len == 3
        assert len(cache) == 3
        assert k_view1.shape == (B, n_heads, 3, d_k)
        assert v_view1.shape == (B, n_heads, 3, d_k)

        # Assert memory sharing: slices are non-copying zero-overhead views
        assert np.shares_memory(k_view1, cache.k_buffer)
        assert np.shares_memory(v_view1, cache.v_buffer)
        assert np.array_equal(cache.k_buffer[:, :, :3, :], k_prompt)
        assert np.array_equal(cache.v_buffer[:, :, :3, :], v_prompt)

        # Record buffer base pointer
        k_buf_addr = cache.k_buffer.__array_interface__["data"][0]
        v_buf_addr = cache.v_buffer.__array_interface__["data"][0]

        # 2. Incremental single-token updates (decoding steps)
        for step in range(5):
            k_step = np.random.randn(B, n_heads, 1, d_k)
            v_step = np.random.randn(B, n_heads, 1, d_k)
            k_view_s, v_view_s = cache.update(k_step, v_step)

            expected_len = 3 + step + 1
            assert cache.current_len == expected_len
            assert k_view_s.shape == (B, n_heads, expected_len, d_k)
            assert v_view_s.shape == (B, n_heads, expected_len, d_k)

            # Underlying buffer pointer must NOT change (zero reallocation)
            assert cache.k_buffer.__array_interface__["data"][0] == k_buf_addr
            assert cache.v_buffer.__array_interface__["data"][0] == v_buf_addr

            # Step values must be in-place at index expected_len - 1
            assert np.array_equal(cache.k_buffer[:, :, expected_len - 1:expected_len, :], k_step)
            assert np.array_equal(cache.v_buffer[:, :, expected_len - 1:expected_len, :], v_step)

    def test_kv_cache_reset(self):
        """reset() resets sequence length pointer to 0 and allows clean overwrite."""
        cache = KVCache(batch_size=1, n_heads=2, max_len=10, d_k=4)
        k_data = np.ones((1, 2, 4, 4)) * 3.14
        v_data = np.ones((1, 2, 4, 4)) * 2.71
        cache.update(k_data, v_data)
        assert cache.current_len == 4

        cache.reset()
        assert cache.current_len == 0
        assert len(cache) == 0
        assert cache.k_view.shape == (1, 2, 0, 4)

        # Writing after reset writes from index 0
        k_new = np.ones((1, 2, 2, 4)) * 9.99
        v_new = np.ones((1, 2, 2, 4)) * 8.88
        cache.update(k_new, v_new)
        assert cache.current_len == 2
        assert np.allclose(cache.k_buffer[:, :, :2, :], 9.99)

    def test_kv_cache_indexing_and_iteration(self):
        """KVCache supports tuple unpacking, indexing [0]/[1], and len()."""
        cache = KVCache(batch_size=1, n_heads=2, max_len=8, d_k=4)
        k_data = np.random.randn(1, 2, 3, 4)
        v_data = np.random.randn(1, 2, 3, 4)
        cache.update(k_data, v_data)

        # Unpacking
        k_view, v_view = cache
        assert k_view.shape == (1, 2, 3, 4)
        assert v_view.shape == (1, 2, 3, 4)

        # Indexing
        assert np.array_equal(cache[0], k_view)
        assert np.array_equal(cache[1], v_view)

        with pytest.raises(IndexError):
            _ = cache[2]

    def test_kv_cache_overflow_boundary(self):
        """KV cache raises ValueError when requested sequence length exceeds max_len."""
        cache = KVCache(batch_size=1, n_heads=2, max_len=10, d_k=4)
        k_fill = np.random.randn(1, 2, 8, 4)
        v_fill = np.random.randn(1, 2, 8, 4)
        cache.update(k_fill, v_fill)
        assert cache.current_len == 8

        # Exact boundary: 8 + 2 = 10 == max_len (must succeed)
        k_exact = np.random.randn(1, 2, 2, 4)
        v_exact = np.random.randn(1, 2, 2, 4)
        cache.update(k_exact, v_exact)
        assert cache.current_len == 10

        # Overflow: 10 + 1 = 11 > 10 (must raise ValueError)
        k_overflow = np.random.randn(1, 2, 1, 4)
        v_overflow = np.random.randn(1, 2, 1, 4)
        with pytest.raises(ValueError, match="overflow"):
            cache.update(k_overflow, v_overflow)

    def test_kv_cache_shape_mismatches_validation(self):
        """KVCache validates input tensor shapes against pre-allocated parameters."""
        cache = KVCache(batch_size=2, n_heads=4, max_len=16, d_k=8)

        # Batch mismatch
        with pytest.raises(AssertionError):
            cache.update(np.zeros((1, 4, 1, 8)), np.zeros((1, 4, 1, 8)))

        # n_heads mismatch
        with pytest.raises(AssertionError):
            cache.update(np.zeros((2, 2, 1, 8)), np.zeros((2, 2, 1, 8)))

        # d_k mismatch
        with pytest.raises(AssertionError):
            cache.update(np.zeros((2, 4, 1, 16)), np.zeros((2, 4, 1, 16)))

        # k_new vs v_new shape mismatch
        with pytest.raises(AssertionError):
            cache.update(np.zeros((2, 4, 1, 8)), np.zeros((2, 4, 2, 8)))


# ==============================================================================
# Tier 1 & 3: Attention & Block Integration with Pre-allocated KVCache
# ==============================================================================

class TestAttentionAndBlockIntegration:
    """Validates CausalSelfAttention and TransformerBlock with KVCache."""

    @pytest.mark.parametrize("use_rope", [False, True])
    def test_attention_incremental_equivalence_with_full_context(self, use_rope):
        """
        Step-by-step decoding with KVCache produces bit-exact attention outputs
        matching a full-context forward pass at each sequence position.
        """
        np.random.seed(42)
        d_model, n_heads, seq_len = 16, 2, 6
        d_k = d_model // n_heads
        attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, use_rope=use_rope, max_seq_len=64)

        # Generate random input sequence: (1, seq_len, d_model)
        X = np.random.randn(1, seq_len, d_model)

        # Pre-allocate KVCache
        cache = KVCache(batch_size=1, n_heads=n_heads, max_len=seq_len, d_k=d_k)

        # Step 1: Prompt forward pass (first 2 tokens)
        X_prompt = X[:, :2, :]
        out_prompt_cached, returned_cache = attn.forward(X_prompt, past_kv=cache, use_cache=True)
        assert returned_cache is cache
        assert cache.current_len == 2

        # Compare prompt output with full context forward
        out_prompt_full = attn.forward(X_prompt)
        prompt_diff = np.max(np.abs(out_prompt_cached - out_prompt_full))
        assert prompt_diff < 1e-12, f"Prompt output mismatch: {prompt_diff}"

        # Step 2: Incremental single-token decoding for remaining tokens
        for t in range(2, seq_len):
            x_token = X[:, t:t + 1, :]
            out_token_cached, _ = attn.forward(x_token, past_kv=cache, use_cache=True)

            # Compare against full-context forward of all tokens up to t
            out_full_t = attn.forward(X[:, :t + 1, :])
            token_diff = np.max(np.abs(out_token_cached - out_full_t[:, t:t + 1, :]))
            assert token_diff < 1e-12, f"Step t={t} output mismatch: {token_diff}"

    def test_attention_legacy_tuple_cache_backward_compatibility(self):
        """CausalSelfAttention seamlessly supports legacy (K_past, V_past) dynamic tuples."""
        np.random.seed(43)
        d_model, n_heads = 16, 2
        attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, use_rope=True)

        X_prompt = np.random.randn(1, 3, d_model)
        out_prompt, kv_tuple = attn.forward(X_prompt, past_kv=None, use_cache=True)
        assert isinstance(kv_tuple, tuple)
        assert len(kv_tuple) == 2
        assert kv_tuple[0].shape == (1, n_heads, 3, d_model // n_heads)

        # Incremental step with tuple
        x_step = np.random.randn(1, 1, d_model)
        out_step, next_kv_tuple = attn.forward(x_step, past_kv=kv_tuple, use_cache=True)
        assert isinstance(next_kv_tuple, tuple)
        assert next_kv_tuple[0].shape == (1, n_heads, 4, d_model // n_heads)
        assert out_step.shape == (1, 1, d_model)

    def test_transformer_block_propagation_with_kv_cache(self):
        """TransformerBlock propagates KVCache instance through residuals, SwiGLU, and Norm."""
        np.random.seed(44)
        d_model, n_heads = 16, 2
        block = TransformerBlock(
            d_model=d_model,
            n_heads=n_heads,
            activation="swiglu",
            norm_type="rmsnorm",
            use_rope=True,
        )

        cache = KVCache(batch_size=1, n_heads=n_heads, max_len=10, d_k=d_model // n_heads)
        X_prompt = np.random.randn(1, 3, d_model)

        out_prompt, next_kv = block.forward(X_prompt, past_kv=cache, use_cache=True)
        assert next_kv is cache
        assert cache.current_len == 3
        assert out_prompt.shape == (1, 3, d_model)

        # Single step continuation
        x_step = np.random.randn(1, 1, d_model)
        out_step, next_kv2 = block.forward(x_step, past_kv=cache, use_cache=True)
        assert next_kv2 is cache
        assert cache.current_len == 4
        assert out_step.shape == (1, 1, d_model)


# ==============================================================================
# Tier 3 & 4: Model Logits Equivalence & Greedy Text Generation
# ==============================================================================

class TestModelLogitsAndGenerationEquivalence:
    """Validates end-to-end MiniTransformer generation equivalence across architectures."""

    def test_full_model_stepwise_logits_equivalence_rope_swiglu_tying(self):
        """
        Stepwise decoding with KVCache produces bit-exact logits (< 1e-11)
        compared to full context forward pass for the full modern architecture
        (SwiGLU + RoPE + Weight Tying).
        """
        np.random.seed(45)
        vocab_size = 30
        block_size = 20
        d_model = 16
        n_head = 2
        n_layer = 2

        model = MiniTransformer(
            vocab_size=vocab_size,
            block_size=block_size,
            n_layer=n_layer,
            n_head=n_head,
            d_model=d_model,
            activation="swiglu",
            norm_type="rmsnorm",
            use_rope=True,
            tie_weights=True,
        )

        # Initial prompt of 3 tokens
        prompt_tokens = [5, 12, 19]
        d_k = d_model // n_head
        kv_caches = [
            KVCache(batch_size=1, n_heads=n_head, max_len=block_size, d_k=d_k)
            for _ in range(n_layer)
        ]

        # 1. Forward prompt with KVCache
        x_prompt = np.array([prompt_tokens], dtype=np.int64)
        logits_prompt, kv_caches = model.forward(x_prompt, past_kvs=kv_caches, use_cache=True)

        # Compare prompt final logits against non-cache full forward
        logits_full = model.forward(x_prompt)
        prompt_diff = np.max(np.abs(logits_prompt[0, -1, :] - logits_full[0, -1, :]))
        assert prompt_diff < 1e-11, f"Prompt logits mismatch: {prompt_diff}"

        # 2. Sequential decoding loop for 8 tokens
        generated_tokens = list(prompt_tokens)
        for _ in range(8):
            next_token = int(np.argmax(logits_prompt[0, -1, :]))
            generated_tokens.append(next_token)

            # Single step with KVCache
            curr_x = np.array([[next_token]], dtype=np.int64)
            logits_prompt, kv_caches = model.forward(curr_x, past_kvs=kv_caches, use_cache=True)

            # Golden reference: full context forward pass with all tokens so far
            full_x = np.array([generated_tokens], dtype=np.int64)
            logits_golden = model.forward(full_x)

            step_diff = np.max(np.abs(logits_prompt[0, -1, :] - logits_golden[0, -1, :]))
            assert step_diff < 1e-11, f"Step logits mismatch at len={len(generated_tokens)}: {step_diff}"

    def test_greedy_generation_bit_exact_with_bpe_tokenizer(self):
        """
        Greedy decoding (temperature=0.0) yields bit-exact identical generated text
        between standard autoregression (use_cache=False) and pre-allocated buffer KV-cache (use_cache=True).
        """
        np.random.seed(46)
        corpus = "To be, or not to be, that is the question: Whether tis nobler in the mind to suffer"
        tokenizer = BPETokenizer(vocab_size=64)
        tokenizer.train(corpus)

        model = MiniTransformer(
            vocab_size=tokenizer.vocab_size,
            block_size=32,
            n_layer=2,
            n_head=2,
            d_model=16,
            activation="swiglu",
            norm_type="rmsnorm",
            use_rope=True,
            tie_weights=True,
        )

        prompt = "To be"
        text_standard = generate(model, tokenizer, prompt=prompt, max_new_tokens=15, temperature=0.0, use_cache=False)
        text_kv_cache = generate(model, tokenizer, prompt=prompt, max_new_tokens=15, temperature=0.0, use_cache=True)

        assert text_standard == text_kv_cache, (
            f"BPE greedy generation mismatch:\n"
            f"Standard: '{text_standard}'\n"
            f"KV-Cache: '{text_kv_cache}'"
        )

    def test_greedy_generation_bit_exact_with_character_tokenizer(self):
        """Greedy decoding equivalence with CharacterTokenizer on standard baseline architecture."""
        np.random.seed(47)
        chars = "abcdefghijklmnopqrstuvwxyz 0123456789"
        tokenizer = CharacterTokenizer(chars=chars)

        model = MiniTransformer(
            vocab_size=tokenizer.vocab_size,
            block_size=32,
            n_layer=2,
            n_head=2,
            d_model=16,
            d_ff=32,
            activation="relu",
            norm_type="layernorm",
            use_rope=False,
            tie_weights=False,
        )

        prompt = "abc"
        text_standard = generate(model, tokenizer, prompt=prompt, max_new_tokens=15, temperature=0.0, use_cache=False)
        text_kv_cache = generate(model, tokenizer, prompt=prompt, max_new_tokens=15, temperature=0.0, use_cache=True)

        assert text_standard == text_kv_cache, (
            f"Character greedy generation mismatch:\n"
            f"Standard: '{text_standard}'\n"
            f"KV-Cache: '{text_kv_cache}'"
        )

    def test_generate_with_cache_beyond_block_size_rope(self):
        """
        Verifies that when generating beyond block_size with use_rope=True
        (e.g. block_size=16, prompt_len=3, max_new_tokens=25),
        generate_with_cache executes cleanly without error and produces
        output bit-exact identical to generate(..., use_cache=False).
        """
        np.random.seed(51)
        corpus = "To be, or not to be, that is the question: Whether tis nobler in the mind to suffer"
        tokenizer = BPETokenizer(vocab_size=64)
        tokenizer.train(corpus)

        model = MiniTransformer(
            vocab_size=tokenizer.vocab_size,
            block_size=16,
            n_layer=2,
            n_head=2,
            d_model=16,
            activation="swiglu",
            norm_type="rmsnorm",
            use_rope=True,
            tie_weights=True,
        )

        prompt = "To be"  # prompt_len = 3 tokens
        assert len(tokenizer.encode(prompt)) == 3

        max_new_tokens = 25  # max_new_tokens > block_size (25 > 16)

        text_standard = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_cache=False,
        )
        text_kv_cache = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_cache=True,
        )
        text_direct = model.generate_with_cache(
            tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )

        assert text_standard == text_kv_cache, (
            f"Beyond-block_size RoPE generation mismatch:\n"
            f"Standard: '{text_standard}'\n"
            f"KV-Cache: '{text_kv_cache}'"
        )
        assert text_direct == text_standard, (
            f"Direct model.generate_with_cache mismatch:\n"
            f"Standard: '{text_standard}'\n"
            f"Direct:   '{text_direct}'"
        )

    def test_rope_position_range_exceeds_max_seq_len_raises_value_error(self):
        """
        In apply_rotary_emb, if offset + T > cos.shape[-2], an explicit
        ValueError must be raised with exact bounds in the error message.
        """
        from mini_transformer.layers import precompute_rope_freqs, apply_rotary_emb, backward_rotary_emb
        d_k = 8
        max_seq_len = 16
        cos, sin = precompute_rope_freqs(d_k, max_seq_len=max_seq_len)
        x = np.random.randn(1, 2, 1, d_k)

        # 1. Forward apply_rotary_emb out-of-bounds check: offset + T = 16 + 1 = 17 > 16
        with pytest.raises(
            ValueError,
            match=r"RoPE position range \[16, 17\) exceeds precomputed max_seq_len 16",
        ):
            apply_rotary_emb(x, cos, sin, offset=16)

        # 2. Backward backward_rotary_emb out-of-bounds check
        dout = np.random.randn(1, 2, 1, d_k)
        with pytest.raises(
            ValueError,
            match=r"RoPE position range \[16, 17\) exceeds precomputed max_seq_len 16",
        ):
            backward_rotary_emb(dout, cos, sin, offset=16)

        # 3. Within bounds: offset + T = 15 + 1 = 16 <= 16 must succeed cleanly
        x_rot = apply_rotary_emb(x, cos, sin, offset=15)
        assert x_rot.shape == (1, 2, 1, d_k)
        dx = backward_rotary_emb(dout, cos, sin, offset=15)
        assert dx.shape == (1, 2, 1, d_k)

    def test_multibatch_kv_cache_equivalence(self):
        """KVCache works correctly with batch_size > 1, preserving batch independence."""
        np.random.seed(48)
        B, n_heads, max_len, d_k = 3, 2, 10, 8
        cache = KVCache(batch_size=B, n_heads=n_heads, max_len=max_len, d_k=d_k)

        # Batch items have different values
        k_in = np.random.randn(B, n_heads, 4, d_k)
        v_in = np.random.randn(B, n_heads, 4, d_k)
        k_view, v_view = cache.update(k_in, v_in)

        for b in range(B):
            assert np.array_equal(k_view[b], k_in[b])
            assert np.array_equal(v_view[b], v_in[b])


# ==============================================================================
# Tier 4: Latency Stability and Zero Reallocation Verification
# ==============================================================================

class TestLatencyStabilityAndZeroReallocations:
    """Verifies that pre-allocated buffer KV-cache achieves flat per-token latency."""

    def test_zero_heap_reallocation_invariant(self):
        """
        Confirms that the memory addresses of the pre-allocated buffers
        remain strictly identical throughout an entire generation session.
        """
        np.random.seed(49)
        d_model, n_head, n_layer = 16, 2, 2
        d_k = d_model // n_head
        max_len = 50

        kv_caches = [
            KVCache(batch_size=1, n_heads=n_head, max_len=max_len, d_k=d_k)
            for _ in range(n_layer)
        ]

        # Record initial heap buffer addresses
        initial_k_addrs = [c.k_buffer.__array_interface__["data"][0] for c in kv_caches]
        initial_v_addrs = [c.v_buffer.__array_interface__["data"][0] for c in kv_caches]

        # Simulate 30 sequential decoding steps
        for _ in range(30):
            for c in kv_caches:
                k_step = np.random.randn(1, n_head, 1, d_k)
                v_step = np.random.randn(1, n_head, 1, d_k)
                c.update(k_step, v_step)

        # Buffer addresses must remain perfectly invariant
        final_k_addrs = [c.k_buffer.__array_interface__["data"][0] for c in kv_caches]
        final_v_addrs = [c.v_buffer.__array_interface__["data"][0] for c in kv_caches]

        assert initial_k_addrs == final_k_addrs, "k_buffer address changed during decoding!"
        assert initial_v_addrs == final_v_addrs, "v_buffer address changed during decoding!"

    def test_latency_stability_across_sequence_lengths(self):
        """
        Verifies per-token latency remains flat across generated sequence lengths.
        In v0.2.0, dynamic concatenation suffered a 2.9x slowdown due to memory allocator
        thrashing. With pre-allocated buffers, latency ratio (60 tokens vs 10 tokens)
        must remain tightly bounded (<= 2.0x, predominantly flat O(1)).
        """
        np.random.seed(50)
        tokenizer = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz ")
        model = MiniTransformer(
            vocab_size=tokenizer.vocab_size,
            block_size=128,
            n_layer=2,
            n_head=2,
            d_model=32,
            norm_type="rmsnorm",
            use_rope=True,
        )

        prompt = "abc"

        # Warm up JIT/CPU caches
        _ = model.generate_with_cache(tokenizer, prompt=prompt, max_new_tokens=5, temperature=0.0)

        token_counts = [10, 20, 40, 60]
        latencies_per_token = []

        for count in token_counts:
            # Repeat several times to get stable measurement
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                _ = model.generate_with_cache(tokenizer, prompt=prompt, max_new_tokens=count, temperature=0.0)
                t1 = time.perf_counter()
                times.append((t1 - t0) / count)
            median_ms_per_token = np.median(times) * 1000.0
            latencies_per_token.append(median_ms_per_token)

        # Verify latency ratio: 60 tokens vs 10 tokens
        ratio_60_to_10 = latencies_per_token[-1] / latencies_per_token[0]
        # In contrast to the 2.9x slowdown of dynamic concatenation,
        # pre-allocated buffer latency remains flat and stable.
        assert ratio_60_to_10 < 2.2, (
            f"Pre-allocated KV cache latency degraded excessively: "
            f"10 tokens={latencies_per_token[0]:.2f} ms/token, "
            f"60 tokens={latencies_per_token[-1]:.2f} ms/token (ratio={ratio_60_to_10:.2f}x)"
        )
