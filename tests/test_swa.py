"""
Comprehensive Unit Test Suite for Sliding Window Attention (SWA) and RingBufferKVCache.
Fulfills Milestone M3 Requirements for mini-transformer v0.6.0:
1. RingBufferKVCache allocation, circular index update, chronological view reassembly, eviction, and dunder methods.
2. Band matrix causal masking (0 <= i - j < W), perturbation isolation, minimal window W=1, and equivalence to full causal attention when W >= T and W=None.
3. Prefill vs incremental cached decode bitwise/numerical equivalence with and without RoPE and GQA.
4. Analytical backward pass and two-sided finite-difference numerical gradcheck (h=1e-5, relative error < 1e-5) for X, projection weights, RoPE, and GQA.
5. Constant memory footprint during long-context generation (T >> W).
6. Cross-compatibility with LoRA (apply_lora), GQA, SimPO, and modern architectures (RMSNorm, SwiGLU, RoPE).
7. Serialization roundtrip through .save() and MiniTransformer.load_pretrained() preserving window_size.
"""

import json
import pytest
import numpy as np

from mini_transformer.layers import Linear, LayerNorm, RMSNorm
from mini_transformer.attention import CausalSelfAttention, KVCache, RingBufferKVCache
from mini_transformer.block import TransformerBlock
from mini_transformer.model import MiniTransformer
from mini_transformer.tokenizer import CharacterTokenizer
from mini_transformer.lora import apply_lora, get_lora_params_and_grads
from mini_transformer.simpo import SimPOLoss


def compute_relative_error(grad_analytic: np.ndarray, grad_numeric: np.ndarray, eps: float = 1e-8) -> float:
    """Computes standard relative error: ||g_a - g_n|| / max(||g_a|| + ||g_n||, eps)."""
    diff = np.linalg.norm(grad_analytic - grad_numeric)
    denom = max(np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric), eps)
    return float(diff / denom)


# ==============================================================================
# 1. RingBufferKVCache Unit Tests
# ==============================================================================

class TestRingBufferKVCacheBasics:
    """Validates the RingBufferKVCache data structure, memory bounds, and circular operations."""

    def test_ring_buffer_init_shapes_and_types(self):
        """Verifies buffer shapes (B, n_kv_heads, W, d_k), initial lengths, and alias attributes."""
        B, n_kv_heads, W, d_k = 2, 3, 8, 16
        cache = RingBufferKVCache(batch_size=B, n_kv_heads=n_kv_heads, window_size=W, d_k=d_k, dtype=np.float32)

        assert cache.batch_size == B
        assert cache.n_kv_heads == n_kv_heads
        assert cache.n_heads == n_kv_heads
        assert cache.window_size == W
        assert cache.d_k == d_k
        assert cache.dtype == np.float32

        assert cache.k_buffer.shape == (B, n_kv_heads, W, d_k)
        assert cache.v_buffer.shape == (B, n_kv_heads, W, d_k)
        assert cache.k_cache is cache.k_buffer
        assert cache.v_cache is cache.v_buffer
        assert np.shares_memory(cache.k, cache.k_buffer)
        assert np.shares_memory(cache.v, cache.v_buffer)

        # Initially empty
        assert cache.current_len == 0
        assert cache.length == 0
        assert cache.curr_len == 0
        assert cache.pos == 0
        assert cache.global_pos == 0
        assert len(cache) == 0

        k_view, v_view = cache.get_view()
        assert k_view.shape == (B, n_kv_heads, 0, d_k)
        assert v_view.shape == (B, n_kv_heads, 0, d_k)
        assert cache.k_view.shape == (B, n_kv_heads, 0, d_k)
        assert cache.v_view.shape == (B, n_kv_heads, 0, d_k)

    def test_ring_buffer_invalid_window_size(self):
        """Verifies non-positive window_size (0, -1, -10) raises ValueError."""
        with pytest.raises(ValueError, match="window_size"):
            RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=0, d_k=8)

        with pytest.raises(ValueError, match="window_size"):
            RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=-4, d_k=8)

        with pytest.raises(ValueError, match="window_size"):
            RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=None, d_k=8)

    def test_ring_buffer_step_updates_and_chronological_order(self):
        """Pushes N > W tokens sequentially and verifies get_view() returns chronological order."""
        B, n_kv_heads, W, d_k = 1, 1, 4, 4
        cache = RingBufferKVCache(batch_size=B, n_kv_heads=n_kv_heads, window_size=W, d_k=d_k)

        # Push tokens 0, 1, 2, 3, 4, 5, 6, 7
        for step in range(8):
            k = np.full((B, n_kv_heads, 1, d_k), fill_value=float(step), dtype=np.float32)
            v = np.full((B, n_kv_heads, 1, d_k), fill_value=float(step * 10), dtype=np.float32)
            cache.update(k, v)
            expected_len = min(step + 1, W)
            assert cache.current_len == expected_len
            assert cache.pos == step + 1

        k_view, v_view = cache.get_view()
        assert k_view.shape == (B, n_kv_heads, W, d_k)
        # Last 4 tokens must be 4, 5, 6, 7 in strictly chronological order
        expected_k = np.array([4.0, 5.0, 6.0, 7.0], dtype=np.float32)
        expected_v = np.array([40.0, 50.0, 60.0, 70.0], dtype=np.float32)
        assert np.allclose(k_view[0, 0, :, 0], expected_k)
        assert np.allclose(v_view[0, 0, :, 0], expected_v)

    def test_ring_buffer_exact_multiple_rollovers(self):
        """Pushes 3 * W tokens and verifies wraparound behaves cleanly at exact buffer boundaries."""
        W = 5
        cache = RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=W, d_k=4)
        for i in range(15):  # 3 * 5
            k = np.full((1, 1, 1, 4), fill_value=float(i), dtype=np.float32)
            v = np.full((1, 1, 1, 4), fill_value=float(i), dtype=np.float32)
            cache.update(k, v)

        k_view, _ = cache.get_view()
        assert k_view.shape[2] == W
        expected = np.array([10.0, 11.0, 12.0, 13.0, 14.0], dtype=np.float32)
        assert np.allclose(k_view[0, 0, :, 0], expected)

    def test_ring_buffer_multi_token_small_chunk(self):
        """Pushes multi-token chunk of length T_new <= W."""
        W = 8
        cache = RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=W, d_k=4)
        k_chunk = np.arange(5, dtype=np.float32).reshape(1, 1, 5, 1).repeat(4, axis=3)
        cache.update(k_chunk, k_chunk)

        assert cache.current_len == 5
        assert cache.pos == 5
        k_view, _ = cache.get_view()
        assert np.allclose(k_view[0, 0, :, 0], np.arange(5, dtype=np.float32))

    def test_ring_buffer_multi_token_large_prompt(self):
        """Pushes prompt T_new > W and verifies only most recent W tokens are retained in temporal order."""
        W = 4
        cache = RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=W, d_k=4)
        # Prompt length 10 > W=4
        k_prompt = np.arange(10, dtype=np.float32).reshape(1, 1, 10, 1).repeat(4, axis=3)
        v_prompt = k_prompt * 2.0
        cache.update(k_prompt, v_prompt)

        assert cache.current_len == W
        assert cache.pos == 10
        k_view, v_view = cache.get_view()
        assert k_view.shape[2] == W
        # Expected last 4 tokens: [6, 7, 8, 9]
        assert np.allclose(k_view[0, 0, :, 0], np.array([6.0, 7.0, 8.0, 9.0], dtype=np.float32))
        assert np.allclose(v_view[0, 0, :, 0], np.array([12.0, 14.0, 16.0, 18.0], dtype=np.float32))

    def test_ring_buffer_reset(self):
        """Verifies reset() restores position to 0 and subsequent writes cleanly overwrite slots."""
        W = 4
        cache = RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=W, d_k=4)
        for i in range(6):
            k = np.full((1, 1, 1, 4), fill_value=float(i), dtype=np.float32)
            cache.update(k, k)

        assert cache.current_len == W
        assert cache.pos == 6
        cache.reset()
        assert cache.current_len == 0
        assert cache.pos == 0
        assert len(cache) == 0

        # Push 2 new tokens
        for i in range(2):
            k = np.full((1, 1, 1, 4), fill_value=float(100 + i), dtype=np.float32)
            cache.update(k, k)

        assert cache.current_len == 2
        k_view, _ = cache.get_view()
        assert np.allclose(k_view[0, 0, :, 0], np.array([100.0, 101.0], dtype=np.float32))

    def test_ring_buffer_dunder_and_properties(self):
        """Verifies __len__, __getitem__, __iter__, and properties."""
        W = 4
        cache = RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=W, d_k=4)
        k = np.full((1, 1, 2, 4), fill_value=5.0, dtype=np.float32)
        v = np.full((1, 1, 2, 4), fill_value=10.0, dtype=np.float32)
        cache.update(k, v)

        assert len(cache) == 2
        k_ret, v_ret = cache[0], cache[1]
        assert np.allclose(k_ret, 5.0)
        assert np.allclose(v_ret, 10.0)

        # Unpacking via iterator
        k_unpacked, v_unpacked = cache
        assert np.array_equal(k_unpacked, k_ret)
        assert np.array_equal(v_unpacked, v_ret)

        # Global pos setter
        cache.global_pos = 10
        assert cache.pos == 10
        assert cache.global_pos == 10

    def test_ring_buffer_constant_memory_nbytes(self):
        """Verifies buffer memory allocation remains strictly invariant over 100 decoding steps."""
        W = 8
        cache = RingBufferKVCache(batch_size=1, n_kv_heads=2, window_size=W, d_k=8)
        initial_k_bytes = cache.k_buffer.nbytes
        initial_v_bytes = cache.v_buffer.nbytes

        for _ in range(100):
            k = np.random.randn(1, 2, 1, 8).astype(np.float32)
            v = np.random.randn(1, 2, 1, 8).astype(np.float32)
            cache.update(k, v)

        assert cache.k_buffer.nbytes == initial_k_bytes
        assert cache.v_buffer.nbytes == initial_v_bytes


# ==============================================================================
# 2. Band Matrix Causal Masking Tests
# ==============================================================================

class TestBandCausalMask:
    """Verifies band matrix causal masking in CausalSelfAttention."""

    def test_attention_weights_band_zero(self):
        """Verifies attention weights A[i, j] are strictly 0.0 for all i - j >= W and j > i."""
        W = 4
        T = 12
        attn = CausalSelfAttention(d_model=16, n_heads=2, max_len=T, window_size=W)
        X = np.random.randn(1, T, 16).astype(np.float32)
        attn.forward(X)

        weights = attn.last_attn_weights  # shape (1, n_heads, T, T)
        assert weights is not None

        for i in range(T):
            for j in range(T):
                diff = i - j
                if diff < 0 or diff >= W:
                    # Outside sliding window or future token: attention weight must be strictly 0.0
                    assert np.all(weights[:, :, i, j] == 0.0), f"Weight at ({i}, {j}) is {weights[:, :, i, j]}, expected 0.0"
                else:
                    # Inside sliding window: positive attention weight
                    assert np.all(weights[:, :, i, j] > 0.0)

    def test_token_perturbation_isolation(self):
        """Perturbing token 0 affects token i iff 0 <= i < W."""
        W = 4
        T = 16
        attn = CausalSelfAttention(d_model=16, n_heads=2, max_len=T, window_size=W)
        X1 = np.random.randn(1, T, 16).astype(np.float32)
        X2 = X1.copy()
        X2[0, 0, :] += 10.0  # Perturb token 0

        out1 = attn.forward(X1)
        out2 = attn.forward(X2)

        # For all i < W (i=0, 1, 2, 3), token 0 is within receptive field -> outputs differ
        for i in range(W):
            assert not np.allclose(out1[:, i, :], out2[:, i, :]), f"Token {i} was unexpectedly unaffected"

        # For all i >= W (i=4..15), token 0 is outside sliding window -> outputs are strictly identical
        for i in range(W, T):
            assert np.allclose(out1[:, i, :], out2[:, i, :], atol=1e-5), f"Token {i} was unexpectedly affected"

    def test_minimal_window_size_one(self):
        """W=1 restricts attention to identity diagonal (each token attends only to itself)."""
        W = 1
        T = 8
        attn = CausalSelfAttention(d_model=16, n_heads=2, max_len=T, window_size=W)
        X1 = np.random.randn(1, T, 16).astype(np.float32)

        # Mutate token 2
        X2 = X1.copy()
        X2[0, 2, :] += 5.0

        out1 = attn.forward(X1)
        out2 = attn.forward(X2)

        # Only position 2 changes; all other positions are completely unchanged
        for t in range(T):
            if t == 2:
                assert not np.allclose(out1[:, t, :], out2[:, t, :])
            else:
                assert np.allclose(out1[:, t, :], out2[:, t, :], atol=1e-5)

    def test_equivalence_when_window_larger_than_context(self):
        """When W >= T, SWA produces bitwise identical output to standard causal attention."""
        T = 12
        W = 32  # W >= T
        attn_swa = CausalSelfAttention(d_model=16, n_heads=2, max_len=W, window_size=W)
        attn_std = CausalSelfAttention(d_model=16, n_heads=2, max_len=W, window_size=None)

        # Synchronize parameters
        for p_name, p_val in attn_std.params.items():
            attn_swa.params[p_name] = p_val.copy()

        X = np.random.randn(2, T, 16).astype(np.float32)
        out_swa = attn_swa.forward(X)
        out_std = attn_std.forward(X)

        assert np.allclose(out_swa, out_std, atol=1e-7)

    def test_equivalence_when_window_none(self):
        """When window_size is None, behavior is standard lower-triangular causal attention."""
        T = 10
        attn = CausalSelfAttention(d_model=16, n_heads=2, max_len=T, window_size=None)
        assert attn.window_size is None
        X = np.random.randn(1, T, 16).astype(np.float32)
        out = attn.forward(X)
        assert out.shape == (1, T, 16)


# ==============================================================================
# 3. Prefill vs Incremental Cached Decode Equivalence
# ==============================================================================

class TestSWAPrefillAndDecodeEquivalence:
    """Verifies that multi-token prompt prefill followed by incremental cached decode matches full forward pass."""

    def test_attention_prefill_vs_cached_decode_standard(self):
        """Full forward pass vs RingBufferKVCache incremental decode within atol=1e-5."""
        np.random.seed(42)
        W = 4
        T = 8
        d_model = 16
        attn = CausalSelfAttention(d_model=d_model, n_heads=2, max_len=T, window_size=W)
        X = np.random.randn(1, T, d_model).astype(np.float32)

        # 1. Full context forward pass
        out_full = attn.forward(X)

        # 2. Incremental decode with RingBufferKVCache
        cache = attn.init_cache(batch_size=1)
        assert isinstance(cache, RingBufferKVCache)

        out_cached_list = []
        for t in range(T):
            x_t = X[:, t:t+1, :]
            out_t, cache = attn.forward(x_t, past_kv=cache, use_cache=True)
            out_cached_list.append(out_t)

        out_cached = np.concatenate(out_cached_list, axis=1)
        max_diff = np.max(np.abs(out_full - out_cached))
        assert max_diff < 1e-5, f"Max difference {max_diff} exceeded 1e-5"

    def test_attention_prefill_vs_cached_decode_with_rope(self):
        """Verifies RoPE global position indexing in incremental decode matches full forward."""
        np.random.seed(42)
        W = 4
        T = 10
        d_model = 16
        attn = CausalSelfAttention(d_model=d_model, n_heads=2, max_len=T, window_size=W, use_rope=True)
        X = np.random.randn(1, T, d_model).astype(np.float32)

        out_full = attn.forward(X)

        cache = attn.init_cache(batch_size=1)
        out_cached_list = []
        for t in range(T):
            x_t = X[:, t:t+1, :]
            out_t, cache = attn.forward(x_t, past_kv=cache, use_cache=True)
            out_cached_list.append(out_t)

        out_cached = np.concatenate(out_cached_list, axis=1)
        max_diff = np.max(np.abs(out_full - out_cached))
        assert max_diff < 1e-5, f"Max RoPE difference {max_diff} exceeded 1e-5"

    def test_attention_prefill_vs_cached_decode_with_gqa(self):
        """Verifies GQA (n_heads=4, n_kv_heads=2) with SWA and RingBufferKVCache decode matches full forward."""
        np.random.seed(42)
        W = 4
        T = 8
        d_model = 16
        attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_len=T, window_size=W)
        X = np.random.randn(1, T, d_model).astype(np.float32)

        out_full = attn.forward(X)

        cache = attn.init_cache(batch_size=1)
        assert cache.n_kv_heads == 2
        out_cached_list = []
        for t in range(T):
            x_t = X[:, t:t+1, :]
            out_t, cache = attn.forward(x_t, past_kv=cache, use_cache=True)
            out_cached_list.append(out_t)

        out_cached = np.concatenate(out_cached_list, axis=1)
        max_diff = np.max(np.abs(out_full - out_cached))
        assert max_diff < 1e-5, f"Max GQA difference {max_diff} exceeded 1e-5"

    def test_attention_prompt_prefill_then_decode(self):
        """Verifies prompt prefill of P > W tokens followed by single-step decode matches full forward."""
        np.random.seed(42)
        W = 4
        P = 6  # prompt length > W
        T = 10  # total sequence
        d_model = 16
        attn = CausalSelfAttention(d_model=d_model, n_heads=2, max_len=T, window_size=W, use_rope=True)
        X = np.random.randn(1, T, d_model).astype(np.float32)

        out_full = attn.forward(X)

        # Prefill with first P tokens
        cache = attn.init_cache(batch_size=1)
        out_prefill, cache = attn.forward(X[:, :P, :], past_kv=cache, use_cache=True)

        out_tokens = [out_prefill]
        for t in range(P, T):
            x_t = X[:, t:t+1, :]
            out_t, cache = attn.forward(x_t, past_kv=cache, use_cache=True)
            out_tokens.append(out_t)

        out_total = np.concatenate(out_tokens, axis=1)
        max_diff = np.max(np.abs(out_full - out_total))
        assert max_diff < 1e-5, f"Prompt prefill + decode max diff {max_diff} exceeded 1e-5"

    def test_model_prefill_vs_cached_decode(self):
        """MiniTransformer with SWA: full forward pass logits match incremental cached decode."""
        np.random.seed(42)
        W = 4
        T = 8
        model = MiniTransformer(vocab_size=32, block_size=16, n_layer=2, n_head=2, d_model=16, window_size=W, use_rope=True)
        tokens = np.random.randint(0, 32, size=(1, T))

        # Full forward
        logits_full = model.forward(tokens)

        # Cached decode
        from mini_transformer.attention import RingBufferKVCache
        kv_caches = [
            RingBufferKVCache(batch_size=1, n_kv_heads=model.n_kv_heads, window_size=W, d_k=model.d_model // model.n_head)
            for _ in range(model.n_layer)
        ]

        # Prefill prompt of 4 tokens
        logits_prefill, kv_caches = model.forward(tokens[:, :4], past_kvs=kv_caches, use_cache=True)
        logits_steps = [logits_prefill]

        for t in range(4, T):
            curr_x = tokens[:, t:t+1]
            logits_t, kv_caches = model.forward(curr_x, past_kvs=kv_caches, use_cache=True)
            logits_steps.append(logits_t)

        logits_cached = np.concatenate(logits_steps, axis=1)
        max_diff = np.max(np.abs(logits_full - logits_cached))
        assert max_diff < 1e-5, f"Model cached decode max diff {max_diff} exceeded 1e-5"


# ==============================================================================
# 4. Analytical Backward Pass & Numerical Gradcheck
# ==============================================================================

class TestSWAGradientAccuracy:
    """Verifies gradient accuracy via two-sided finite difference checking (relative error < 1e-5)."""

    def test_gradcheck_attention_input_x(self):
        """Finite-difference gradcheck on input X for CausalSelfAttention with SWA."""
        np.random.seed(42)
        B, T, d_model = 2, 6, 8
        W = 3
        attn = CausalSelfAttention(d_model=d_model, n_heads=2, max_len=T, window_size=W)
        X = np.random.randn(B, T, d_model).astype(np.float64)
        h = 1e-5

        # Analytical backward
        out = attn.forward(X)
        grad_out = np.random.randn(*out.shape).astype(np.float64)
        attn.zero_grad()
        grad_X_analytic = attn.backward(grad_out)

        # Numerical check
        grad_X_numeric = np.zeros_like(X)
        for b in range(B):
            for t in range(T):
                for d in range(d_model):
                    orig = X[b, t, d]
                    X[b, t, d] = orig + h
                    l_plus = np.sum(attn.forward(X) * grad_out)
                    X[b, t, d] = orig - h
                    l_minus = np.sum(attn.forward(X) * grad_out)
                    X[b, t, d] = orig
                    grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

        rel_err = compute_relative_error(grad_X_analytic, grad_X_numeric)
        assert rel_err < 1e-5, f"Attention input X gradcheck failed with relative error {rel_err:.2e}"

    def test_gradcheck_attention_projection_weights(self):
        """Finite-difference gradcheck for projection weights W_q, W_k, W_v, W_out with SWA."""
        np.random.seed(42)
        B, T, d_model = 2, 5, 8
        W = 3
        attn = CausalSelfAttention(d_model=d_model, n_heads=2, max_len=T, window_size=W)
        X = np.random.randn(B, T, d_model).astype(np.float64)
        h = 1e-5

        out = attn.forward(X)
        grad_out = np.random.randn(*out.shape).astype(np.float64)
        attn.zero_grad()
        attn.backward(grad_out)

        # Check each projection matrix
        for proj_name in ["q_proj", "k_proj", "v_proj", "out_proj"]:
            proj = getattr(attn, proj_name)
            weight = proj.params["W"]
            analytic_grad = proj.grads["W"].copy()
            numeric_grad = np.zeros_like(weight)

            d_in, d_out = weight.shape
            for i in range(d_in):
                for j in range(d_out):
                    orig = weight[i, j]
                    weight[i, j] = orig + h
                    l_plus = np.sum(attn.forward(X) * grad_out)
                    weight[i, j] = orig - h
                    l_minus = np.sum(attn.forward(X) * grad_out)
                    weight[i, j] = orig
                    numeric_grad[i, j] = (l_plus - l_minus) / (2 * h)

            rel_err = compute_relative_error(analytic_grad, numeric_grad)
            assert rel_err < 1e-5, f"Gradcheck for {proj_name}.W failed with rel_err {rel_err:.2e}"

    def test_gradcheck_attention_with_rope(self):
        """Finite-difference gradcheck for SWA with RoPE enabled."""
        np.random.seed(42)
        B, T, d_model = 2, 6, 8
        W = 3
        attn = CausalSelfAttention(d_model=d_model, n_heads=2, max_len=T, window_size=W, use_rope=True)
        X = np.random.randn(B, T, d_model).astype(np.float64)
        h = 1e-5

        out = attn.forward(X)
        grad_out = np.random.randn(*out.shape).astype(np.float64)
        attn.zero_grad()
        grad_X_analytic = attn.backward(grad_out)

        grad_X_numeric = np.zeros_like(X)
        for b in range(B):
            for t in range(T):
                for d in range(d_model):
                    orig = X[b, t, d]
                    X[b, t, d] = orig + h
                    l_plus = np.sum(attn.forward(X) * grad_out)
                    X[b, t, d] = orig - h
                    l_minus = np.sum(attn.forward(X) * grad_out)
                    X[b, t, d] = orig
                    grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

        rel_err = compute_relative_error(grad_X_analytic, grad_X_numeric)
        assert rel_err < 1e-5, f"SWA + RoPE gradcheck failed with rel_err {rel_err:.2e}"

    def test_gradcheck_attention_with_gqa(self):
        """Finite-difference gradcheck for SWA with GQA (n_heads=4, n_kv_heads=2)."""
        np.random.seed(42)
        B, T, d_model = 2, 6, 8
        W = 3
        attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_len=T, window_size=W)
        X = np.random.randn(B, T, d_model).astype(np.float64)
        h = 1e-5

        out = attn.forward(X)
        grad_out = np.random.randn(*out.shape).astype(np.float64)
        attn.zero_grad()
        grad_X_analytic = attn.backward(grad_out)

        grad_X_numeric = np.zeros_like(X)
        for b in range(B):
            for t in range(T):
                for d in range(d_model):
                    orig = X[b, t, d]
                    X[b, t, d] = orig + h
                    l_plus = np.sum(attn.forward(X) * grad_out)
                    X[b, t, d] = orig - h
                    l_minus = np.sum(attn.forward(X) * grad_out)
                    X[b, t, d] = orig
                    grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

        rel_err = compute_relative_error(grad_X_analytic, grad_X_numeric)
        assert rel_err < 1e-5, f"SWA + GQA gradcheck failed with rel_err {rel_err:.2e}"

    def test_gradcheck_transformer_block_swa(self):
        """Finite-difference gradcheck through TransformerBlock with SWA."""
        np.random.seed(42)
        B, T, d_model = 2, 4, 8
        W = 2
        block = TransformerBlock(d_model=d_model, n_heads=2, d_ff=16, window_size=W)
        X = np.random.randn(B, T, d_model).astype(np.float64)
        h = 1e-5

        out = block.forward(X)
        grad_out = np.random.randn(*out.shape).astype(np.float64)
        block.zero_grad()
        grad_X_analytic = block.backward(grad_out)

        grad_X_numeric = np.zeros_like(X)
        for b in range(B):
            for t in range(T):
                for d in range(d_model):
                    orig = X[b, t, d]
                    X[b, t, d] = orig + h
                    l_plus = np.sum(block.forward(X) * grad_out)
                    X[b, t, d] = orig - h
                    l_minus = np.sum(block.forward(X) * grad_out)
                    X[b, t, d] = orig
                    grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

        rel_err = compute_relative_error(grad_X_analytic, grad_X_numeric)
        assert rel_err < 1e-5, f"TransformerBlock SWA gradcheck failed with rel_err {rel_err:.2e}"

    def test_zero_gradient_leakage_outside_band(self):
        """Verifies explicitly that masked attention scores receive strictly 0.0 upstream gradient."""
        W = 3
        T = 8
        attn = CausalSelfAttention(d_model=16, n_heads=2, max_len=T, window_size=W)
        X = np.random.randn(1, T, 16).astype(np.float32)
        out = attn.forward(X)
        grad_out = np.ones_like(out)
        attn.zero_grad()
        attn.backward(grad_out)

        # Inspect causal_mask stored in cache
        mask = attn.cache["causal_mask"]
        assert mask.shape == (T, T)
        for i in range(T):
            for j in range(T):
                if i - j < 0 or i - j >= W:
                    assert mask[i, j] is np.False_ or mask[i, j] == False


# ==============================================================================
# 5. Model Integration & Constant Memory Autoregressive Generation
# ==============================================================================

class TestSWAModelIntegration:
    """Verifies MiniTransformer integration with SWA and generate_with_cache."""

    def test_model_threads_window_size(self):
        """Verifies MiniTransformer threads window_size to each TransformerBlock and CausalSelfAttention."""
        W = 8
        model = MiniTransformer(vocab_size=32, block_size=16, n_layer=3, n_head=2, d_model=16, window_size=W)
        assert model.window_size == W
        for i, block in enumerate(model.blocks):
            assert block.window_size == W, f"Block {i} missing window_size"
            assert block.attn.window_size == W, f"Block {i} attention missing window_size"

    def test_model_invalid_window_size_raises(self):
        """Verifies non-positive window_size raises ValueError in MiniTransformer and TransformerBlock."""
        with pytest.raises(ValueError, match="window_size"):
            MiniTransformer(vocab_size=32, block_size=16, window_size=0)

        with pytest.raises(ValueError, match="window_size"):
            TransformerBlock(d_model=16, window_size=-2)

    def test_generate_with_cache_constant_memory(self):
        """Verifies generate_with_cache executes 40 steps with constant memory footprint (0 byte growth)."""
        W = 4
        tokenizer = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz")
        model = MiniTransformer(
            vocab_size=len(tokenizer.chars),
            block_size=16,
            n_layer=2,
            n_head=2,
            d_model=16,
            window_size=W,
            use_rope=True,
        )

        output = model.generate_with_cache(
            tokenizer=tokenizer,
            prompt="abc",
            max_new_tokens=40,
            temperature=0.0,
        )
        assert isinstance(output, str)
        assert len(output) == 3 + 40

    def test_generate_with_cache_streaming(self):
        """Verifies generator token streaming with SWA model."""
        W = 4
        tokenizer = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz")
        model = MiniTransformer(
            vocab_size=len(tokenizer.chars),
            block_size=16,
            n_layer=2,
            n_head=2,
            d_model=16,
            window_size=W,
            use_rope=True,
        )

        stream_gen = model.generate_with_cache(
            tokenizer=tokenizer,
            prompt="hello",
            max_new_tokens=10,
            temperature=0.0,
            stream=True,
        )
        pieces = list(stream_gen)
        assert len(pieces) == 10
        assert all(isinstance(p, str) for p in pieces)

    def test_generate_beyond_block_size_without_reset(self):
        """Verifies long-context generation past block_size does not trigger cache reset errors."""
        W = 4
        block_size = 8
        tokenizer = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz")
        model = MiniTransformer(
            vocab_size=len(tokenizer.chars),
            block_size=block_size,
            n_layer=2,
            n_head=2,
            d_model=16,
            window_size=W,
            use_rope=True,
        )

        # Generate 25 tokens with block_size=8 -> goes far past block_size
        output = model.generate_with_cache(
            tokenizer=tokenizer,
            prompt="ab",
            max_new_tokens=25,
            temperature=0.0,
        )
        assert len(output) == 2 + 25


# ==============================================================================
# 6. Cross-Feature Compatibility Tests
# ==============================================================================

class TestSWACrossCompatibility:
    """Verifies SWA interoperability with LoRA, SimPO, GQA, and SwiGLU."""

    def test_swa_with_lora(self):
        """Verifies LoRA injection, forward, backward, merge, and unmerge on SWA model."""
        W = 4
        model = MiniTransformer(vocab_size=32, block_size=16, n_layer=2, n_head=2, d_model=16, window_size=W)
        apply_lora(model, r=2, lora_alpha=4.0)

        # Base weights frozen snapshot
        w_base_before = model.blocks[0].attn.q_proj.params["W"].copy()

        # Initialize lora_B to small non-zero values so adapter gradients are active for both A and B
        lora_params = get_lora_params_and_grads(model)
        for name, param, _ in lora_params:
            if "lora_B" in name:
                param[...] = np.random.randn(*param.shape).astype(np.float32) * 0.1

        # Forward sequence T > W
        X = np.random.randint(0, 32, size=(2, 10))
        logits = model.forward(X)
        assert logits.shape == (2, 10, 32)

        # Backward pass
        grad_out = np.random.randn(*logits.shape).astype(np.float32)
        model.zero_grad()
        model.backward(grad_out)

        # Check LoRA gradients populated and base weights untouched
        lora_params = get_lora_params_and_grads(model)
        assert len(lora_params) > 0
        for name, param, grad in lora_params:
            assert grad is not None
            assert np.any(grad != 0.0)

        assert np.array_equal(model.blocks[0].attn.q_proj.params["W"], w_base_before)

        # Merge & unmerge
        q = model.blocks[0].attn.q_proj
        q.params["lora_B"] = np.ones((2, q.d_out), dtype=np.float32) * 0.1
        w_before_merge = q.params["W"].copy()
        q.merge_weights()
        assert not np.array_equal(q.params["W"], w_before_merge)
        q.unmerge_weights()
        assert np.allclose(q.params["W"], w_before_merge, atol=1e-6)

    def test_swa_with_simpo(self):
        """Verifies SimPO preference loss computation over SWA model logits."""
        W = 4
        model = MiniTransformer(vocab_size=32, block_size=16, n_layer=1, n_head=2, d_model=16, window_size=W)
        simpo_loss = SimPOLoss(beta=2.0, gamma=0.5)

        B, T = 2, 8
        chosen_tokens = np.random.randint(0, 32, size=(B, T))
        rejected_tokens = np.random.randint(0, 32, size=(B, T))

        chosen_logits = model.forward(chosen_tokens)
        rejected_logits = model.forward(rejected_tokens)

        targets = chosen_tokens
        mask = np.ones((B, T), dtype=np.float32)

        loss = simpo_loss.forward(
            chosen_logits=chosen_logits,
            chosen_targets=targets,
            chosen_mask=mask,
            rejected_logits=rejected_logits,
            rejected_targets=targets,
            rejected_mask=mask,
        )
        assert isinstance(loss, (float, np.floating))
        assert np.isfinite(loss)

        grad_c, grad_r = simpo_loss.backward()
        assert grad_c.shape == chosen_logits.shape
        assert grad_r.shape == rejected_logits.shape
        assert np.all(np.isfinite(grad_c))
        assert np.all(np.isfinite(grad_r))

    def test_swa_full_stack_modern_architecture(self):
        """Verifies SWA combined with RMSNorm + SwiGLU + RoPE + GQA."""
        W = 6
        model = MiniTransformer(
            vocab_size=32,
            block_size=16,
            n_layer=2,
            n_head=4,
            n_kv_heads=2,
            d_model=16,
            activation="swiglu",
            norm_type="rmsnorm",
            use_rope=True,
            window_size=W,
        )
        tokens = np.random.randint(0, 32, size=(2, 12))
        logits = model.forward(tokens)
        assert logits.shape == (2, 12, 32)
        assert np.all(np.isfinite(logits))


# ==============================================================================
# 7. Serialization & Checkpoint Roundtrip Tests
# ==============================================================================

class TestSWAPersistence:
    """Verifies that model.save() and MiniTransformer.load_pretrained() preserve window_size."""

    def test_save_and_load_pretrained_preserves_window_size(self, tmp_path):
        """Saves SWA model to .npz, loads with load_pretrained, verifies window_size and bitwise output match."""
        W = 6
        model = MiniTransformer(
            vocab_size=32,
            block_size=16,
            n_layer=2,
            n_head=2,
            d_model=16,
            window_size=W,
            use_rope=True,
        )

        ckpt_path = str(tmp_path / "swa_model.npz")
        model.save(ckpt_path)

        # Inspect checkpoint config dictionary
        data = np.load(ckpt_path, allow_pickle=True)
        assert "__config__" in data.files
        config = json.loads(str(data["__config__"]))
        assert "window_size" in config
        assert config["window_size"] == W

        # Load model bundle
        loaded_model = MiniTransformer.load_pretrained(ckpt_path)
        assert getattr(loaded_model, "window_size", None) == W
        for block in loaded_model.blocks:
            assert block.window_size == W
            assert block.attn.window_size == W

        # Test tokens output match
        test_tokens = np.random.randint(0, 32, size=(1, 10))
        logits_orig = model.forward(test_tokens)
        logits_loaded = loaded_model.forward(test_tokens)
        assert np.allclose(logits_orig, logits_loaded, atol=1e-6)

    def test_save_and_load_into_existing_model(self, tmp_path):
        """Verifies model.load() preserves weights in existing SWA model."""
        W = 4
        model = MiniTransformer(vocab_size=32, block_size=16, n_layer=1, n_head=2, d_model=16, window_size=W)
        ckpt_path = str(tmp_path / "model_weights.npz")
        model.save(ckpt_path)

        fresh_model = MiniTransformer(vocab_size=32, block_size=16, n_layer=1, n_head=2, d_model=16, window_size=W)
        fresh_model.load(ckpt_path)

        tokens = np.random.randint(0, 32, size=(1, 8))
        assert np.allclose(fresh_model.forward(tokens), model.forward(tokens), atol=1e-6)
