"""
Comprehensive Unit & Integration Test Suite for Milestone M1:
Hybrid Attention (SWA + Global Attention + Attention Sinks) and Long-Context Engine (T=4096..8192).

Covers:
1. RingBufferKVCache with Attention Sinks (pinning, circular wraparound, get_view, get_positions, memory_bytes, legacy dtype guard).
2. CausalSelfAttention sink+window causal masking, dense vs tiled online-softmax parity, chunked prefill parity, numerical gradcheck (< 1e-5), and FlashAttention-recompute tiled backward parity.
3. TransformerBlock & MiniTransformer per-layer hybrid scheduling (global_attn_every, global_layers, sink_tokens, layer_attention_types, init_kv_cache, forward_with_cache).
4. Full-forward vs KV-cache & chunked prefill parity + generate_with_cache streaming/non-streaming parity.
5. Needle / System-prompt retention at T > 2048 (T=2560, 4096, 8192) vs pure SWA.
6. RoPE auto-extension beyond 2048 and low-RAM execution at T=4096 and T=8192.
7. Save / Load round-trip and legacy checkpoint backward compatibility.
"""

import json
import tracemalloc
import numpy as np
import pytest

from mini_transformer.attention import CausalSelfAttention, KVCache, RingBufferKVCache
from mini_transformer.block import TransformerBlock
from mini_transformer.model import MiniTransformer
from mini_transformer.tokenizer import CharacterTokenizer


def compute_relative_error(grad_analytic: np.ndarray, grad_numeric: np.ndarray, eps: float = 1e-8) -> float:
    diff = np.linalg.norm(grad_analytic - grad_numeric)
    denom = max(np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric), eps)
    return float(diff / denom)


# ==============================================================================
# 1. RingBufferKVCache + Attention Sinks & KVCache Properties
# ==============================================================================


class TestRingBufferSinksAndKVCache:
    def test_kv_cache_defaults_and_properties(self):
        cache = KVCache(batch_size=2, n_heads=4, max_len=16, d_k=8)
        assert cache.dtype == np.float64
        assert cache.seq_len == 0
        assert cache.memory_bytes == 2 * 4 * 16 * 8 * 8 * 2
        k = np.ones((2, 4, 3, 8), dtype=np.float64)
        v = np.ones((2, 4, 3, 8), dtype=np.float64)
        cache.update(k, v)
        assert cache.seq_len == 3
        assert np.array_equal(cache.get_positions(), np.array([0, 1, 2], dtype=np.int64))

    def test_ring_buffer_legacy_fifth_positional_dtype_guard(self):
        cache = RingBufferKVCache(1, 2, 8, 16, np.float32)
        assert cache.dtype == np.float32
        assert cache.sink_tokens == 0
        assert cache.memory_bytes == 2 * (1 * 2 * 8 * 16 * 4)

    def test_ring_buffer_invalid_params(self):
        with pytest.raises(ValueError, match="sink_tokens"):
            RingBufferKVCache(1, 2, 8, 16, sink_tokens=-1)
        with pytest.raises(ValueError, match="sink_tokens"):
            RingBufferKVCache(1, 2, 8, 16, sink_tokens=True)
        with pytest.raises(ValueError, match="window_size"):
            RingBufferKVCache(1, 2, 0, 16, sink_tokens=2)
        with pytest.raises(ValueError, match="window_size"):
            RingBufferKVCache(1, 2, True, 16, sink_tokens=2)

    def test_ring_buffer_sink_pinning_and_wraparound(self):
        B, H, W, d_k, S = 1, 2, 4, 4, 3
        cache = RingBufferKVCache(B, H, W, d_k, sink_tokens=S, dtype=np.float32)
        initial_mem = cache.memory_bytes
        expected_mem = 2 * ((B * H * W * d_k) + (B * H * S * d_k)) * 4
        assert initial_mem == expected_mem

        # Push tokens 0..19 one by one
        for step in range(20):
            k = np.full((B, H, 1, d_k), float(step), dtype=np.float32)
            v = np.full((B, H, 1, d_k), float(step * 10), dtype=np.float32)
            k_view, v_view = cache.update(k, v)
            assert cache.seq_len == step + 1
            assert cache.memory_bytes == initial_mem

            if step + 1 <= S:
                assert cache.current_len == step + 1
                expected_pos = np.arange(0, step + 1, dtype=np.int64)
            else:
                n_ring = min(step + 1 - S, W)
                assert cache.current_len == S + n_ring
                expected_pos = np.concatenate([
                    np.arange(0, S, dtype=np.int64),
                    np.arange(step + 1 - n_ring, step + 1, dtype=np.int64),
                ])
            assert np.array_equal(cache.get_positions(), expected_pos)
            assert np.allclose(k_view[0, 0, :, 0], expected_pos.astype(np.float32))
            assert np.allclose(v_view[0, 0, :, 0], expected_pos.astype(np.float32) * 10.0)

        cache.reset()
        assert cache.seq_len == 0
        assert cache.current_len == 0
        assert cache.get_positions().size == 0

    def test_ring_buffer_chunk_crossing_sink_to_ring_and_large_chunk(self):
        B, H, W, d_k, S = 1, 1, 4, 2, 3
        cache = RingBufferKVCache(B, H, W, d_k, sink_tokens=S, dtype=np.float32)

        # First 2 tokens (inside sink)
        k1 = np.arange(2, dtype=np.float32).reshape(1, 1, 2, 1).repeat(d_k, axis=3)
        cache.update(k1, k1)
        assert np.array_equal(cache.get_positions(), np.array([0, 1]))

        # Chunk of 5 tokens crossing sink boundary (positions 2, 3, 4, 5, 6)
        k2 = np.arange(2, 7, dtype=np.float32).reshape(1, 1, 5, 1).repeat(d_k, axis=3)
        k_view, _ = cache.update(k2, k2)
        assert cache.seq_len == 7
        assert cache.current_len == S + W
        assert np.array_equal(cache.get_positions(), np.array([0, 1, 2, 3, 4, 5, 6]))
        assert np.allclose(k_view[0, 0, :, 0], [0, 1, 2, 3, 4, 5, 6])

        # Large chunk pushing past wraparound (positions 7..16)
        k3 = np.arange(7, 17, dtype=np.float32).reshape(1, 1, 10, 1).repeat(d_k, axis=3)
        k_view, _ = cache.update(k3, k3)
        assert cache.seq_len == 17
        assert cache.current_len == S + W
        assert np.array_equal(cache.get_positions(), np.array([0, 1, 2, 13, 14, 15, 16]))
        assert np.allclose(k_view[0, 0, :, 0], [0, 1, 2, 13, 14, 15, 16])


# ==============================================================================
# 2. CausalSelfAttention: Sink+Window Mask, Tiled Parity, & Gradcheck
# ==============================================================================


class TestCausalSelfAttentionSinksAndTiled:
    def test_sink_window_causal_mask_and_perturbation(self):
        np.random.seed(7)
        W, S, T = 4, 2, 12
        attn = CausalSelfAttention(d_model=16, n_heads=2, max_seq_len=T, window_size=W, sink_tokens=S)
        X1 = np.random.randn(1, T, 16).astype(np.float64)
        attn.forward(X1)
        weights = attn.last_attn_weights
        assert weights is not None

        for i in range(T):
            for j in range(T):
                diff = i - j
                allowed = (diff >= 0) and ((diff < W) or (j < S))
                if allowed:
                    assert np.all(weights[:, :, i, j] > 0.0), f"Expected positive weight at ({i}, {j})"
                else:
                    assert np.all(weights[:, :, i, j] == 0.0), f"Expected zero weight at ({i}, {j})"

        # Perturb sink token j=1 -> affects i >= W + S
        X2 = X1.copy()
        X2[0, 1, :] += 5.0
        out1 = attn.forward(X1)
        out2 = attn.forward(X2)
        assert not np.allclose(out1[:, -1, :], out2[:, -1, :])

        # Perturb evicted middle token j=2 (>= S) -> zero effect on i=11 (11 - 2 = 9 >= W)
        X3 = X1.copy()
        X3[0, 2, :] += 5.0
        out3 = attn.forward(X3)
        assert np.allclose(out1[:, -1, :], out3[:, -1, :], atol=1e-12)

    def test_full_vs_incremental_and_chunked_prefill_with_sinks(self):
        np.random.seed(11)
        W, S, T = 4, 2, 15
        attn = CausalSelfAttention(
            d_model=16, n_heads=4, n_kv_heads=2, max_seq_len=T, use_rope=True, window_size=W, sink_tokens=S
        )
        X = np.random.randn(1, T, 16).astype(np.float32)
        out_full = attn.forward(X)

        # Single-token incremental decode
        cache1 = attn.init_cache(batch_size=1)
        assert isinstance(cache1, RingBufferKVCache) and cache1.sink_tokens == S
        outs1 = []
        for t in range(T):
            o_t, cache1 = attn.forward(X[:, t:t + 1, :], past_kv=cache1, use_cache=True)
            outs1.append(o_t)
        assert np.max(np.abs(out_full - np.concatenate(outs1, axis=1))) < 1e-5

        # Multi-token chunked prefill crossing sink & wraparound boundaries (chunks of 3, 5, 4, 3)
        cache2 = attn.init_cache(batch_size=1)
        outs2 = []
        for s, e in [(0, 3), (3, 8), (8, 12), (12, 15)]:
            o_c, cache2 = attn.forward(X[:, s:e, :], past_kv=cache2, use_cache=True)
            outs2.append(o_c)
        assert np.max(np.abs(out_full - np.concatenate(outs2, axis=1))) < 1e-5

    def test_tiled_eval_forward_matches_dense_and_tiled_backward_matches_dense(self):
        np.random.seed(23)
        B, T, d_model = 1, 520, 16
        attn_tiled = CausalSelfAttention(
            d_model=d_model, n_heads=4, n_kv_heads=2, use_rope=True, max_seq_len=T, window_size=64, sink_tokens=4
        )
        X = np.random.randn(B, T, d_model).astype(np.float64)

        # Dense reference forward at T=520 (force dense math via manual projection & matmul)
        Q = attn_tiled.q_proj.forward(X).reshape(B, T, 4, 4).transpose(0, 2, 1, 3)
        K = attn_tiled.k_proj.forward(X).reshape(B, T, 2, 4).transpose(0, 2, 1, 3)
        V = attn_tiled.v_proj.forward(X).reshape(B, T, 2, 4).transpose(0, 2, 1, 3)
        from mini_transformer.layers import apply_rotary_emb
        Q = apply_rotary_emb(Q, attn_tiled.cos, attn_tiled.sin)
        K = apply_rotary_emb(K, attn_tiled.cos, attn_tiled.sin)
        K_rep = np.repeat(K, 2, axis=1)
        V_rep = np.repeat(V, 2, axis=1)
        q_pos = np.arange(T)[:, None]
        k_pos = np.arange(T)[None, :]
        mask = ((q_pos - k_pos) >= 0) & (((q_pos - k_pos) < 64) | (k_pos < 4))
        scores = np.where(mask, np.matmul(Q, K_rep.transpose(0, 1, 3, 2)) * attn_tiled.scale, -np.inf)
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - scores_max)
        P = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        ctx = np.matmul(P, V_rep).transpose(0, 2, 1, 3).reshape(B, T, d_model)
        out_ref = attn_tiled.out_proj.forward(ctx)

        # Eval tiled forward
        attn_tiled.eval()
        out_eval_tiled = attn_tiled.forward(X)
        assert attn_tiled.last_attn_weights is None
        assert len(attn_tiled.cache) == 0
        assert np.max(np.abs(out_eval_tiled - out_ref)) < 1e-11

        # Train tiled forward + FlashAttention-recompute tiled backward
        attn_tiled.train()
        out_train_tiled = attn_tiled.forward(X)
        assert attn_tiled.cache.get("tiled") is True
        assert np.max(np.abs(out_train_tiled - out_ref)) < 1e-11

        grad_out = np.random.randn(*out_train_tiled.shape).astype(np.float64)
        attn_tiled.zero_grad()
        grad_X_tiled = attn_tiled.backward(grad_out)

        # Analytical dense gradient reference
        d_ctx = np.matmul(grad_out, attn_tiled.out_proj.params["W"].T).reshape(B, T, 4, 4).transpose(0, 2, 1, 3)
        dP = np.matmul(d_ctx, V_rep.transpose(0, 1, 3, 2))
        dS = P * (dP - np.sum(dP * P, axis=-1, keepdims=True)) * attn_tiled.scale
        dQ = np.matmul(dS, K_rep)
        dK_rep = np.matmul(dS.transpose(0, 1, 3, 2), Q)
        dV_rep = np.matmul(P.transpose(0, 1, 3, 2), d_ctx)
        dK = np.sum(dK_rep.reshape(B, 2, 2, T, 4), axis=2)
        dV = np.sum(dV_rep.reshape(B, 2, 2, T, 4), axis=2)
        from mini_transformer.layers import backward_rotary_emb
        dQ = backward_rotary_emb(dQ, attn_tiled.cos, attn_tiled.sin)
        dK = backward_rotary_emb(dK, attn_tiled.cos, attn_tiled.sin)
        grad_X_ref = (
            np.matmul(dQ.transpose(0, 2, 1, 3).reshape(B, T, d_model), attn_tiled.q_proj.params["W"].T)
            + np.matmul(dK.transpose(0, 2, 1, 3).reshape(B, T, 8), attn_tiled.k_proj.params["W"].T)
            + np.matmul(dV.transpose(0, 2, 1, 3).reshape(B, T, 8), attn_tiled.v_proj.params["W"].T)
        )
        assert np.max(np.abs(grad_X_tiled - grad_X_ref)) < 1e-11

    def test_gradcheck_attention_and_block_with_sinks(self):
        np.random.seed(42)
        B, T, d_model = 2, 7, 8
        h = 1e-5

        attn = CausalSelfAttention(
            d_model=d_model, n_heads=4, n_kv_heads=2, max_seq_len=T, use_rope=True, window_size=3, sink_tokens=2
        )
        X = np.random.randn(B, T, d_model).astype(np.float64)
        out = attn.forward(X)
        grad_out = np.random.randn(*out.shape).astype(np.float64)
        attn.zero_grad()
        grad_X_analytic = attn.backward(grad_out)

        grad_X_num = np.zeros_like(X)
        for b in range(B):
            for t in range(T):
                for d in range(d_model):
                    orig = X[b, t, d]
                    X[b, t, d] = orig + h
                    lp = np.sum(attn.forward(X) * grad_out)
                    X[b, t, d] = orig - h
                    lm = np.sum(attn.forward(X) * grad_out)
                    X[b, t, d] = orig
                    grad_X_num[b, t, d] = (lp - lm) / (2 * h)
        assert compute_relative_error(grad_X_analytic, grad_X_num) < 1e-5

        for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            proj = getattr(attn, proj_name)
            W_mat = proj.params["W"]
            analytic = proj.grads["W"].copy()
            numeric = np.zeros_like(W_mat)
            for i in range(W_mat.shape[0]):
                for j in range(W_mat.shape[1]):
                    orig = W_mat[i, j]
                    W_mat[i, j] = orig + h
                    lp = np.sum(attn.forward(X) * grad_out)
                    W_mat[i, j] = orig - h
                    lm = np.sum(attn.forward(X) * grad_out)
                    W_mat[i, j] = orig
                    numeric[i, j] = (lp - lm) / (2 * h)
            assert compute_relative_error(analytic, numeric) < 1e-5

        # TransformerBlock gradcheck with SwiGLU + RMSNorm + RoPE + GQA + Sinks
        block = TransformerBlock(
            d_model=d_model, n_heads=4, n_kv_heads=2, d_ff=16,
            activation="swiglu", norm_type="rmsnorm", use_rope=True,
            max_seq_len=T, window_size=3, sink_tokens=2,
        )
        X_blk = np.random.randn(B, T, d_model).astype(np.float64)
        out_blk = block.forward(X_blk)
        g_out_blk = np.random.randn(*out_blk.shape).astype(np.float64)
        block.zero_grad()
        g_X_blk = block.backward(g_out_blk)

        g_X_blk_num = np.zeros_like(X_blk)
        for b in range(B):
            for t in range(T):
                for d in range(d_model):
                    orig = X_blk[b, t, d]
                    X_blk[b, t, d] = orig + h
                    lp = np.sum(block.forward(X_blk) * g_out_blk)
                    X_blk[b, t, d] = orig - h
                    lm = np.sum(block.forward(X_blk) * g_out_blk)
                    X_blk[b, t, d] = orig
                    g_X_blk_num[b, t, d] = (lp - lm) / (2 * h)
        assert compute_relative_error(g_X_blk, g_X_blk_num) < 1e-5


# ==============================================================================
# 3. MiniTransformer Hybrid Topology & init_kv_cache
# ==============================================================================


class TestHybridTopologyAndCaches:
    def test_hybrid_layer_attention_types_and_init_kv_cache(self):
        m1 = MiniTransformer(
            vocab_size=32, block_size=64, n_layer=4, n_head=4, n_kv_heads=2, d_model=16,
            window_size=8, global_attn_every=2, sink_tokens=3, use_rope=True,
        )
        assert m1.layer_attention_types == ["swa+sink", "global", "swa+sink", "global"]
        caches1 = m1.init_kv_cache(batch_size=2, max_seq_len=32, dtype=np.float32)
        assert isinstance(caches1[0], RingBufferKVCache) and caches1[0].sink_tokens == 3
        assert isinstance(caches1[1], KVCache) and caches1[1].max_len == 32
        assert isinstance(caches1[2], RingBufferKVCache) and caches1[2].window_size == 8
        assert isinstance(caches1[3], KVCache)

        m2 = MiniTransformer(
            vocab_size=32, block_size=64, n_layer=4, n_head=2, d_model=16,
            window_size=8, global_layers=[0, 3], sink_tokens=0,
        )
        assert m2.layer_attention_types == ["global", "swa", "swa", "global"]

    def test_invalid_hybrid_params_raise(self):
        with pytest.raises(ValueError, match="global_attn_every"):
            MiniTransformer(vocab_size=32, block_size=16, n_layer=2, window_size=4, global_attn_every=0)
        with pytest.raises(ValueError, match="global_attn_every"):
            MiniTransformer(vocab_size=32, block_size=16, n_layer=2, window_size=4, global_attn_every=True)
        with pytest.raises(ValueError, match="global_layers"):
            MiniTransformer(vocab_size=32, block_size=16, n_layer=2, window_size=4, global_layers=[2])
        with pytest.raises(ValueError, match="sink_tokens"):
            MiniTransformer(vocab_size=32, block_size=16, n_layer=2, window_size=4, sink_tokens=-2)
        with pytest.raises(ValueError, match="sink_tokens"):
            TransformerBlock(d_model=16, window_size=4, sink_tokens=True)


# ==============================================================================
# 4. Full-Forward vs KV-Cache, forward_with_cache, & Chunked Prefill Parity
# ==============================================================================


class TestHybridFullVsCachedParity:
    def test_hybrid_full_vs_chunked_prefill_and_decode(self):
        np.random.seed(123)
        model = MiniTransformer(
            vocab_size=32, block_size=64, n_layer=4, n_head=4, n_kv_heads=2, d_model=16,
            activation="swiglu", norm_type="rmsnorm", use_rope=True,
            window_size=6, global_attn_every=2, sink_tokens=2,
        )
        model.eval()
        tokens = np.random.randint(0, 32, size=(1, 22))
        logits_full = model.forward(tokens)

        caches = model.init_kv_cache(batch_size=1, max_seq_len=64, dtype=np.float32)
        chunks = [tokens[:, 0:5], tokens[:, 5:10], tokens[:, 10:15], tokens[:, 15:18]]
        cached_logits = []
        for ch in chunks:
            lc, caches = model.forward_with_cache(ch, past_kvs=caches)
            cached_logits.append(lc)
        for t in range(18, 22):
            lt, caches = model.forward_with_cache(tokens[:, t:t + 1], past_kvs=caches)
            cached_logits.append(lt)

        logits_cached = np.concatenate(cached_logits, axis=1)
        assert np.max(np.abs(logits_full - logits_cached)) < 1e-5

    def test_generate_with_cache_matches_uncached_greedy(self):
        np.random.seed(99)
        tok = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz ")
        model = MiniTransformer(
            vocab_size=len(tok.chars), block_size=64, n_layer=4, n_head=2, d_model=16,
            use_rope=True, window_size=6, global_attn_every=2, sink_tokens=2,
        )
        model.eval()
        out_no_cache = model.generate(
            tokenizer=tok, prompt="hello world test", max_new_tokens=12, temperature=0.0, use_cache=False
        )
        out_cached = model.generate_with_cache(
            tok, "hello world test", max_new_tokens=12, temperature=0.0, prefill_chunk_size=5
        )
        out_stream = tok.decode(tok.encode("hello world test")) + "".join(
            list(
                model.generate_with_cache(
                    tok, "hello world test", max_new_tokens=12, temperature=0.0, stream=True, prefill_chunk_size=5
                )
            )
        )
        assert out_cached == out_no_cache
        assert out_stream == out_no_cache


# ==============================================================================
# 5. Needle / System-Prompt Retention (T > 2048 & T=4096..8192)
# ==============================================================================


class TestLongContextNeedleAndSystemPromptRetention:
    def test_system_prompt_sensitivity_at_2560_and_4096(self):
        np.random.seed(17)
        for T in (2560, 4096):
            base_tokens = np.random.randint(1, 32, size=(1, T), dtype=np.int64)
            mut_tokens = base_tokens.copy()
            mut_tokens[0, 1] = (mut_tokens[0, 1] + 5) % 32

            # Pure SWA (W=128, sink=0): token 1 is evicted -> 0.0 logit delta at last token
            swa_only = MiniTransformer(
                vocab_size=32, block_size=T, n_layer=2, n_head=2, d_model=16,
                use_rope=True, window_size=128, sink_tokens=0,
            )
            swa_only.eval()
            delta_swa = np.max(np.abs(
                swa_only.forward(base_tokens)[:, -1, :] - swa_only.forward(mut_tokens)[:, -1, :]
            ))
            assert delta_swa == 0.0

            # SWA + Sinks (W=128, sink=4): retains token 1
            swa_sink = MiniTransformer(
                vocab_size=32, block_size=T, n_layer=2, n_head=2, d_model=16,
                use_rope=True, window_size=128, sink_tokens=4,
            )
            swa_sink.eval()
            delta_sink = np.max(np.abs(
                swa_sink.forward(base_tokens)[:, -1, :] - swa_sink.forward(mut_tokens)[:, -1, :]
            ))
            assert delta_sink > 1e-6

            # Hybrid (W=128, global_attn_every=2): retains token 1
            hybrid = MiniTransformer(
                vocab_size=32, block_size=T, n_layer=2, n_head=2, d_model=16,
                use_rope=True, window_size=128, global_attn_every=2, sink_tokens=0,
            )
            hybrid.eval()
            delta_hybrid = np.max(np.abs(
                hybrid.forward(base_tokens)[:, -1, :] - hybrid.forward(mut_tokens)[:, -1, :]
            ))
            assert delta_hybrid > 1e-6

    @staticmethod
    def _configure_needle_copy_model(model: MiniTransformer, needle_a: int, needle_b: int, filler: int):
        """Sets deterministic weights so layer 0/1 copies early needle token signal at pos 0 to final logit."""
        d = model.d_model
        # Zero all weights first
        for _, p, _ in model.get_all_params_and_grads():
            p.fill(0.0)
        # Keep norm gammas at 1.0
        for blk in model.blocks:
            blk.ln1.params["gamma"].fill(1.0)
            blk.ln2.params["gamma"].fill(1.0)
        model.ln_f.params["gamma"].fill(1.0)

        # Embedding: needle_a -> +e0, needle_b -> -e0, filler -> e1 (orthogonal key/query channel)
        model.tok_emb.params["W"][needle_a, 0] = 5.0
        model.tok_emb.params["W"][needle_b, 0] = -5.0
        model.tok_emb.params["W"][needle_a, 1] = 5.0
        model.tok_emb.params["W"][needle_b, 1] = 5.0
        model.tok_emb.params["W"][filler, 1] = 0.0

        # Query attends strongly along channel 1 on needle tokens (high key on channel 1 at pos 0)
        for blk in model.blocks:
            blk.attn.q_proj.params["W"][1, 1] = 2.0
            blk.attn.k_proj.params["W"][1, 1] = 2.0
            # Value & out_proj carry channel 0 (needle sign) into residual stream
            blk.attn.v_proj.params["W"][0, 0] = 2.0
            blk.attn.out_proj.params["W"][0, 0] = 2.0

        # Also boost query bias/activation via residual channel 2 for filler at final pos
        model.tok_emb.params["W"][filler, 2] = 1.0
        for blk in model.blocks:
            blk.attn.q_proj.params["W"][2, 1] = 4.0

        # LM head reads channel 0 -> positive prefers needle_a, negative prefers needle_b
        model.lm_head.params["W"][0, needle_a] = 5.0
        model.lm_head.params["W"][0, needle_b] = -5.0

    @pytest.mark.parametrize("seq_len", [4096, 8192])
    def test_needle_retrieval_at_4096_and_8192(self, seq_len):
        chars = ["x", "a", "b", "c", "d", "e", "f", "g"]
        tok = CharacterTokenizer(chars)
        needle_a = int(tok.encode("a")[0])
        needle_b = int(tok.encode("b")[0])
        filler = int(tok.encode("x")[0])

        # 1. Pure SWA (W=128, sink=0): loses needle at pos 0
        swa = MiniTransformer(
            vocab_size=len(chars), block_size=seq_len, n_layer=2, n_head=2, d_model=8,
            norm_type="rmsnorm", use_rope=False, window_size=128, sink_tokens=0,
        )
        self._configure_needle_copy_model(swa, needle_a, needle_b, filler)
        swa.eval()

        seq_a = np.full((1, seq_len), filler, dtype=np.int64)
        seq_a[0, 0] = needle_a
        seq_b = seq_a.copy()
        seq_b[0, 0] = needle_b

        swa_logits_a = swa.forward(seq_a)[0, -1, :]
        swa_logits_b = swa.forward(seq_b)[0, -1, :]
        assert np.allclose(swa_logits_a, swa_logits_b, atol=1e-12)

        # 2. Hybrid + Attention Sinks (W=128, global_attn_every=2, sink_tokens=4): retrieves needle A vs B
        hybrid = MiniTransformer(
            vocab_size=len(chars), block_size=seq_len, n_layer=2, n_head=2, d_model=8,
            norm_type="rmsnorm", use_rope=False, window_size=128, global_attn_every=2, sink_tokens=4,
        )
        self._configure_needle_copy_model(hybrid, needle_a, needle_b, filler)
        hybrid.eval()

        hyb_logits_a = hybrid.forward(seq_a)[0, -1, :]
        hyb_logits_b = hybrid.forward(seq_b)[0, -1, :]
        assert int(np.argmax(hyb_logits_a)) == needle_a
        assert int(np.argmax(hyb_logits_b)) == needle_b

        # Verify generate_with_cache also retrieves needle A vs B over 4k/8k prompt
        prompt_a = "a" + "x" * (seq_len - 2)
        prompt_b = "b" + "x" * (seq_len - 2)
        gen_a = hybrid.generate_with_cache(
            tok, prompt_a, max_new_tokens=1, temperature=0.0, include_prompt=False, prefill_chunk_size=256
        )
        gen_b = hybrid.generate_with_cache(
            tok, prompt_b, max_new_tokens=1, temperature=0.0, include_prompt=False, prefill_chunk_size=256
        )
        assert gen_a == "a"
        assert gen_b == "b"


# ==============================================================================
# 6. RoPE Auto-Extension & Low-RAM T=4096..8192 Execution
# ==============================================================================


class TestRoPEExtensionAndLowMemory8192:
    def test_rope_auto_extends_past_2048_to_8192(self):
        attn = CausalSelfAttention(
            d_model=16, n_heads=2, use_rope=True, max_seq_len=512, window_size=128, sink_tokens=4
        )
        attn.eval()
        X = np.random.randn(1, 4096, 16).astype(np.float32)
        out = attn.forward(X)
        assert out.shape == (1, 4096, 16)
        assert attn.cos.shape[-2] >= 4096
        assert np.all(np.isfinite(out))

    def test_hybrid_8192_low_memory_forward_and_generate(self):
        np.random.seed(5)
        tok = CharacterTokenizer("abcdefgh")
        model = MiniTransformer(
            vocab_size=len(tok.chars), block_size=8192, n_layer=4, n_head=2, n_kv_heads=1,
            d_model=16, activation="swiglu", norm_type="rmsnorm", use_rope=True,
            window_size=128, global_layers=[3], sink_tokens=4,
        )
        model.eval()
        idx = np.random.randint(0, len(tok.chars), size=(1, 8192), dtype=np.int64)

        tracemalloc.start()
        logits = model.forward(idx)
        _, peak_forward_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert logits.shape == (1, 8192, len(tok.chars))
        assert np.all(np.isfinite(logits))
        assert peak_forward_bytes < 250 * 1024 * 1024  # well under ~330-415 MiB budget

        prompt = "abcdefgh" * 1024  # 8192 tokens
        tracemalloc.start()
        gen_out = model.generate_with_cache(
            tok, prompt, max_new_tokens=4, temperature=0.0, include_prompt=False, prefill_chunk_size=512
        )
        _, peak_gen_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert len(gen_out) == 4
        assert peak_gen_bytes < 250 * 1024 * 1024


# ==============================================================================
# 7. Save / Load Round-Trip & Legacy Checkpoint Compatibility
# ==============================================================================


class TestHybridPersistence:
    def test_save_load_roundtrip_preserves_hybrid_config(self, tmp_path):
        np.random.seed(31)
        model = MiniTransformer(
            vocab_size=32, block_size=64, n_layer=4, n_head=4, n_kv_heads=2, d_model=16,
            activation="swiglu", norm_type="rmsnorm", use_rope=True, rope_base=50000.0,
            window_size=8, global_layers=[0, 3], sink_tokens=2,
        )
        ckpt = str(tmp_path / "hybrid.npz")
        model.save(ckpt)

        data = np.load(ckpt, allow_pickle=True)
        cfg = json.loads(str(data["__config__"]))
        assert cfg["global_layers"] == [0, 3]
        assert cfg["sink_tokens"] == 2
        assert cfg["rope_base"] == 50000.0

        loaded = MiniTransformer.load_pretrained(ckpt)
        assert loaded.window_size == 8
        assert loaded.global_layers == [0, 3]
        assert loaded.sink_tokens == 2
        assert loaded.rope_base == 50000.0
        assert loaded.layer_attention_types == ["global", "swa+sink", "swa+sink", "global"]

        tokens = np.random.randint(0, 32, size=(1, 20))
        model.eval()
        loaded.eval()
        assert np.allclose(model.forward(tokens), loaded.forward(tokens), atol=1e-6)

    def test_load_legacy_checkpoint_defaults_cleanly(self, tmp_path):
        model = MiniTransformer(vocab_size=32, block_size=32, n_layer=2, n_head=2, d_model=16, window_size=4)
        ckpt = str(tmp_path / "legacy.npz")
        model.save(ckpt)

        # Strip v0.7.0 hybrid config keys to simulate v0.6.0 checkpoint
        raw = dict(np.load(ckpt, allow_pickle=True))
        cfg = json.loads(str(raw["__config__"]))
        for k in ("global_attn_every", "global_layers", "sink_tokens", "rope_base"):
            cfg.pop(k, None)
        raw["__config__"] = np.array(json.dumps(cfg))
        legacy_ckpt = str(tmp_path / "legacy_v060.npz")
        np.savez_compressed(legacy_ckpt, **raw)

        loaded = MiniTransformer.load_pretrained(legacy_ckpt)
        assert loaded.window_size == 4
        assert loaded.global_attn_every is None
        assert loaded.global_layers is None
        assert loaded.sink_tokens == 0
        assert loaded.rope_base == 10000.0
        assert loaded.layer_attention_types == ["swa", "swa"]


# ==============================================================================
# 8. Replaced Projection Layer Compatibility (Quantized / PEFT without "W")
# ==============================================================================


class TestReplacedProjectionCompatibility:
    def test_attn_params_proxy_handles_replaced_projection_without_W(self):
        from mini_transformer.layers import Module

        class MockQuantizedProj(Module):
            def __init__(self, d_in: int, d_out: int):
                super().__init__()
                self.params["W_q"] = np.ones((d_in, d_out), dtype=np.int8)
                self.params["scales"] = np.ones((d_in,), dtype=np.float32)
                self.params["lora_A"] = np.random.randn(d_in, 2).astype(np.float32) * 0.01
                self.grads["lora_A"] = np.zeros_like(self.params["lora_A"])

            def forward(self, X: np.ndarray) -> np.ndarray:
                w = self.params["W_q"].astype(np.float32) * 0.01
                return np.matmul(X, w)

        attn = CausalSelfAttention(d_model=16, n_heads=2, window_size=4, sink_tokens=2)
        attn.q_proj = MockQuantizedProj(16, 16)

        # Must not raise KeyError: 'W' when inspecting/iterating params, get_params, get_grads
        param_keys = set(attn.params.keys())
        assert "q_proj.W_q" in param_keys
        assert "q_proj.scales" in param_keys
        assert "q_proj.lora_A" in param_keys
        assert "q_proj.W" not in attn.params
        assert "k_proj.W" in attn.params
        assert len(attn.params) == len(list(attn.params.items()))

        all_params = dict((name, p) for name, p, _ in attn.get_params())
        assert "q_proj.W_q" in all_params
        all_grads = dict(attn.get_grads())
        assert "q_proj.lora_A" in all_grads

        attn.params["q_proj.lora_A"] = np.zeros((16, 2), dtype=np.float32)
        assert np.all(attn.q_proj.params["lora_A"] == 0.0)

        X = np.random.randn(1, 8, 16).astype(np.float32)
        out = attn.forward(X)
        assert out.shape == (1, 8, 16)
        assert np.all(np.isfinite(out))

    def test_attn_params_proxy_dict_methods_and_sync_after_replacement(self):
        from mini_transformer.layers import Linear, Module

        class MockQuantizedProj(Module):
            def __init__(self, d_in: int, d_out: int):
                super().__init__()
                self.params["W_q"] = np.ones((d_in, d_out), dtype=np.int8)
                self.params["scales"] = np.ones((d_in,), dtype=np.float32)

        attn = CausalSelfAttention(d_model=16, n_heads=2, bias=True, window_size=4, sink_tokens=2)

        # update() with mapping, iterable of pairs, and kwargs
        w_q = np.full((16, 16), 3.14, dtype=np.float64)
        w_k = np.full((16, 16), -2.5, dtype=np.float64)
        attn.params.update({"q_proj.W": w_q})
        attn.params.update([("k_proj.W", w_k)])
        assert np.allclose(attn.q_proj.params["W"], w_q)
        assert np.allclose(attn.params["q_proj.W"], w_q)
        assert np.allclose(attn.k_proj.params["W"], w_k)
        assert np.allclose(attn.params["k_proj.W"], w_k)

        # |= (__ior__)
        w_v = np.full((16, 16), 1.25, dtype=np.float64)
        attn.params |= {"v_proj.W": w_v}
        assert np.allclose(attn.v_proj.params["W"], w_v)
        assert np.allclose(attn.params["v_proj.W"], w_v)

        # setdefault() preserves existing key and writes new key to underlying module
        existing = attn.params.setdefault("q_proj.W", np.zeros((16, 16), dtype=np.float64))
        assert np.allclose(existing, w_q)
        assert np.allclose(attn.q_proj.params["W"], w_q)

        extra_val = np.array([42.0], dtype=np.float64)
        added = attn.params.setdefault("q_proj.extra", extra_val)
        assert np.array_equal(added, extra_val)
        assert np.array_equal(attn.q_proj.params["extra"], extra_val)

        # pop() and __delitem__() propagate to underlying module params
        popped = attn.params.pop("q_proj.extra")
        assert np.array_equal(popped, extra_val)
        assert "extra" not in attn.q_proj.params
        assert "q_proj.extra" not in attn.params
        assert attn.params.pop("q_proj.nonexistent", "fallback") == "fallback"

        # copy(), ==, !=, |, __ror__
        snapshot = attn.params.copy()
        assert type(snapshot) is dict
        assert attn.params == snapshot
        assert snapshot == attn.params
        assert not (attn.params != snapshot)

        merged_r = attn.params | {"custom_tag": 7}
        merged_l = {"custom_tag": 7} | attn.params
        assert type(merged_r) is dict and merged_r["custom_tag"] == 7
        assert type(merged_l) is dict and merged_l["custom_tag"] == 7
        assert "q_proj.W" in merged_r and "q_proj.W" in merged_l

        # Replace q_proj -> repr(), ==, !=, copy() must reflect replacement immediately without prior reads
        attn.q_proj = MockQuantizedProj(16, 16)
        rep = repr(attn.params)
        assert "q_proj.W_q" in rep
        assert "'q_proj.W'" not in rep
        assert not (attn.params == snapshot)
        assert not (snapshot == attn.params)
        assert attn.params != snapshot

        snap_quant = attn.params.copy()
        assert "q_proj.W_q" in snap_quant and "q_proj.W" not in snap_quant
        assert attn.params == snap_quant

        # Replace with bias-free Linear -> repr() and == reflect removal of q_proj.b immediately
        attn.q_proj = Linear(16, 16, bias=False)
        rep_linear = repr(attn.params)
        assert "'q_proj.W'" in rep_linear
        assert "'q_proj.b'" not in rep_linear
        assert attn.params != snap_quant

        # popitem() and clear() stay synchronized with underlying modules
        k_popped, _ = attn.params.popitem()
        mod_popped, sub_popped = k_popped.split(".", 1)
        assert sub_popped not in getattr(attn, mod_popped).params
        attn.params.clear()
        assert len(attn.params) == 0
        for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            assert len(getattr(attn, proj_name).params) == 0


# ==============================================================================
# 9. Additional Hybrid & Tiled Backward Edge Cases
# ==============================================================================


class TestHybridEdgeCases:
    def test_sink_tokens_greater_than_window_size_end_to_end_parity(self):
        np.random.seed(77)
        model = MiniTransformer(
            vocab_size=32, block_size=64, n_layer=4, n_head=4, n_kv_heads=2, d_model=16,
            activation="swiglu", norm_type="rmsnorm", use_rope=True,
            window_size=4, global_attn_every=2, sink_tokens=6,
        )
        assert model.layer_attention_types == ["swa+sink", "global", "swa+sink", "global"]
        model.eval()

        tokens = np.random.randint(0, 32, size=(1, 28), dtype=np.int64)
        logits_full = model.forward(tokens)

        caches = model.init_kv_cache(batch_size=1, max_seq_len=64, dtype=np.float32)
        assert isinstance(caches[0], RingBufferKVCache)
        assert caches[0].sink_tokens == 6 and caches[0].window_size == 4

        # Chunk boundaries inside sinks (0:4), crossing sink->ring (4:9), wrapping ring (9:15, 15:23), plus 1-by-1
        cached_parts = []
        for s, e in [(0, 4), (4, 9), (9, 15), (15, 23)]:
            lc, caches = model.forward_with_cache(tokens[:, s:e], past_kvs=caches)
            cached_parts.append(lc)
        for t in range(23, 28):
            lt, caches = model.forward_with_cache(tokens[:, t:t + 1], past_kvs=caches)
            cached_parts.append(lt)

        logits_cached = np.concatenate(cached_parts, axis=1)
        assert np.max(np.abs(logits_full - logits_cached)) < 1e-5

    def test_hybrid_save_load_vs_load_pretrained_fp_and_int8(self, tmp_path):
        np.random.seed(88)
        model = MiniTransformer(
            vocab_size=32, block_size=64, n_layer=4, n_head=4, n_kv_heads=2, d_model=16,
            activation="swiglu", norm_type="rmsnorm", use_rope=True, rope_base=20000.0,
            tie_weights=True, window_size=4, global_attn_every=2, sink_tokens=6,
        )
        model.eval()
        tokens = np.random.randint(0, 32, size=(1, 24), dtype=np.int64)
        ref_logits = model.forward(tokens)

        # FP save -> model.load() vs MiniTransformer.load_pretrained()
        fp_ckpt = str(tmp_path / "hybrid_fp.npz")
        model.save(fp_ckpt, quantize_int8=False)

        loaded_fp = MiniTransformer(
            vocab_size=32, block_size=64, n_layer=4, n_head=4, n_kv_heads=2, d_model=16,
            activation="swiglu", norm_type="rmsnorm", use_rope=True, rope_base=20000.0,
            tie_weights=True, window_size=4, global_attn_every=2, sink_tokens=6,
        )
        loaded_fp.load(fp_ckpt)
        loaded_fp.eval()
        pretrained_fp = MiniTransformer.load_pretrained(fp_ckpt)
        pretrained_fp.eval()

        assert np.allclose(loaded_fp.forward(tokens), ref_logits, atol=1e-12)
        assert np.allclose(loaded_fp.forward(tokens), pretrained_fp.forward(tokens), atol=1e-12)

        # INT8 quantized save -> model.load() vs MiniTransformer.load_pretrained()
        q_ckpt = str(tmp_path / "hybrid_int8.npz")
        model.save(q_ckpt, quantize_int8=True)

        loaded_q = MiniTransformer(
            vocab_size=32, block_size=64, n_layer=4, n_head=4, n_kv_heads=2, d_model=16,
            activation="swiglu", norm_type="rmsnorm", use_rope=True, rope_base=20000.0,
            tie_weights=True, window_size=4, global_attn_every=2, sink_tokens=6,
        )
        loaded_q.load(q_ckpt)
        loaded_q.eval()
        pretrained_q = MiniTransformer.load_pretrained(q_ckpt)
        pretrained_q.eval()

        logits_load_q = loaded_q.forward(tokens)
        logits_pre_q = pretrained_q.forward(tokens)
        assert np.all(np.isfinite(logits_load_q))
        assert np.allclose(logits_load_q, logits_pre_q, atol=1e-12)
        assert np.max(np.abs(logits_load_q - ref_logits)) < 0.2

    @pytest.mark.parametrize("T,window_size,sink_tokens", [
        (513, 64, 4),
        (513, 64, 600),  # T <= sink_tokens edge case
    ])
    def test_tiled_backward_param_grads_with_bias_gqa_and_sinks(self, T, window_size, sink_tokens):
        from mini_transformer.layers import apply_rotary_emb, backward_rotary_emb

        np.random.seed(101 + sink_tokens)
        B, d_model, n_heads, n_kv_heads = 1, 16, 4, 2
        d_k = d_model // n_heads
        num_groups = n_heads // n_kv_heads

        attn = CausalSelfAttention(
            d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, bias=True,
            use_rope=True, max_seq_len=T, window_size=window_size, sink_tokens=sink_tokens,
        )
        X = np.random.randn(B, T, d_model).astype(np.float64)

        attn.train()
        out_tiled = attn.forward(X)
        assert attn.cache.get("tiled") is True

        grad_out = np.random.randn(*out_tiled.shape).astype(np.float64)
        attn.zero_grad()
        grad_X_tiled = attn.backward(grad_out)

        # Dense analytical reference for forward, grad_X, and all projection W & b grads
        Q = attn.q_proj.forward(X).reshape(B, T, n_heads, d_k).transpose(0, 2, 1, 3)
        K = attn.k_proj.forward(X).reshape(B, T, n_kv_heads, d_k).transpose(0, 2, 1, 3)
        V = attn.v_proj.forward(X).reshape(B, T, n_kv_heads, d_k).transpose(0, 2, 1, 3)
        Q = apply_rotary_emb(Q, attn.cos, attn.sin)
        K = apply_rotary_emb(K, attn.cos, attn.sin)
        K_rep = np.repeat(K, num_groups, axis=1)
        V_rep = np.repeat(V, num_groups, axis=1)

        q_pos = np.arange(T)[:, None]
        k_pos = np.arange(T)[None, :]
        mask = ((q_pos - k_pos) >= 0) & (((q_pos - k_pos) < window_size) | (k_pos < sink_tokens))
        scores = np.where(mask, np.matmul(Q, K_rep.transpose(0, 1, 3, 2)) * attn.scale, -np.inf)
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - scores_max)
        P = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        ctx = np.matmul(P, V_rep).transpose(0, 2, 1, 3).reshape(B, T, d_model)
        out_ref = np.matmul(ctx, attn.out_proj.params["W"]) + attn.out_proj.params["b"]
        assert np.max(np.abs(out_tiled - out_ref)) < 1e-11

        d_out_W_ref = ctx.reshape(-1, d_model).T @ grad_out.reshape(-1, d_model)
        d_out_b_ref = np.sum(grad_out, axis=(0, 1))
        d_ctx = np.matmul(grad_out, attn.out_proj.params["W"].T).reshape(B, T, n_heads, d_k).transpose(0, 2, 1, 3)
        dP = np.matmul(d_ctx, V_rep.transpose(0, 1, 3, 2))
        dS = P * (dP - np.sum(dP * P, axis=-1, keepdims=True)) * attn.scale
        dQ = backward_rotary_emb(np.matmul(dS, K_rep), attn.cos, attn.sin)
        dK = backward_rotary_emb(
            np.sum(np.matmul(dS.transpose(0, 1, 3, 2), Q).reshape(B, n_kv_heads, num_groups, T, d_k), axis=2),
            attn.cos,
            attn.sin,
        )
        dV = np.sum(
            np.matmul(P.transpose(0, 1, 3, 2), d_ctx).reshape(B, n_kv_heads, num_groups, T, d_k),
            axis=2,
        )

        dQ_2d = dQ.transpose(0, 2, 1, 3).reshape(-1, d_model)
        dK_2d = dK.transpose(0, 2, 1, 3).reshape(-1, n_kv_heads * d_k)
        dV_2d = dV.transpose(0, 2, 1, 3).reshape(-1, n_kv_heads * d_k)
        X_2d = X.reshape(-1, d_model)

        d_q_W_ref = X_2d.T @ dQ_2d
        d_q_b_ref = np.sum(dQ_2d, axis=0)
        d_k_W_ref = X_2d.T @ dK_2d
        d_k_b_ref = np.sum(dK_2d, axis=0)
        d_v_W_ref = X_2d.T @ dV_2d
        d_v_b_ref = np.sum(dV_2d, axis=0)

        grad_X_ref = (
            dQ_2d @ attn.q_proj.params["W"].T
            + dK_2d @ attn.k_proj.params["W"].T
            + dV_2d @ attn.v_proj.params["W"].T
        ).reshape(B, T, d_model)

        assert np.max(np.abs(grad_X_tiled - grad_X_ref)) < 1e-11
        assert np.max(np.abs(attn.q_proj.grads["W"] - d_q_W_ref)) < 1e-11
        assert np.max(np.abs(attn.q_proj.grads["b"] - d_q_b_ref)) < 1e-11
        assert np.max(np.abs(attn.k_proj.grads["W"] - d_k_W_ref)) < 1e-11
        assert np.max(np.abs(attn.k_proj.grads["b"] - d_k_b_ref)) < 1e-11
        assert np.max(np.abs(attn.v_proj.grads["W"] - d_v_W_ref)) < 1e-11
        assert np.max(np.abs(attn.v_proj.grads["b"] - d_v_b_ref)) < 1e-11
        assert np.max(np.abs(attn.out_proj.grads["W"] - d_out_W_ref)) < 1e-11
        assert np.max(np.abs(attn.out_proj.grads["b"] - d_out_b_ref)) < 1e-11
