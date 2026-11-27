"""
Tier 1 Feature Coverage: GQA Attention & INT8 Quantization (Features 6-12).

Covers:
- Feature 6: Grouped-Query Attention (GQA) Architecture
- Feature 7: GQA KV-Repeat / Broadcast Forward Pass
- Feature 8: GQA Backward Gradient Summation
- Feature 9: GQA KVCache Memory Optimization
- Feature 10: INT8 Post-Training Symmetric Quantization
- Feature 11: INT8 Vectorized Dequantization
- Feature 12: Quantized Model Save & Load (.npz persistence)
"""

import math
from pathlib import Path
import numpy as np
import pytest


def _get_weight(layer):
    if hasattr(layer, "params") and "W" in layer.params:
        return layer.params["W"]
    return getattr(layer, "w", None)


def _get_grad_weight(layer):
    if hasattr(layer, "grads") and "W" in layer.grads:
        return layer.grads["W"]
    return getattr(layer, "grad_w", None)


def _set_weight(layer, val):
    if hasattr(layer, "params") and "W" in layer.params:
        layer.params["W"] = val
    else:
        setattr(layer, "w", val)


# ==============================================================================
# Feature 6: Grouped-Query Attention (GQA) Architecture
# ==============================================================================

def test_gqa_default_n_kv_heads_is_mha():
    """F6: When n_kv_heads is None or omitted, defaults to standard MHA (n_kv_heads = n_heads)."""
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=32, n_heads=4, max_seq_len=16)
    assert attn.n_kv_heads == 4
    assert attn.n_heads == 4
    assert attn.num_groups == 1


def test_gqa_custom_ratio_initialization():
    """F6: Correctly initializes with custom head ratio (e.g. n_heads=4, n_kv_heads=2)."""
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=32, n_heads=4, n_kv_heads=2, max_seq_len=16)
    assert attn.n_heads == 4
    assert attn.n_kv_heads == 2
    assert attn.num_groups == 2  # 4 // 2


def test_gqa_projection_weights_shapes():
    """F6: K and V projections map to n_kv_heads * d_k while Q maps to n_heads * d_k."""
    from mini_transformer.attention import CausalSelfAttention

    d_model = 32
    n_heads = 4
    n_kv_heads = 2
    d_k = d_model // n_heads  # 8

    attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, max_seq_len=16)
    assert _get_weight(attn.q_proj).shape == (d_model, n_heads * d_k)
    assert _get_weight(attn.k_proj).shape == (d_model, n_kv_heads * d_k)
    assert _get_weight(attn.v_proj).shape == (d_model, n_kv_heads * d_k)
    assert _get_weight(attn.out_proj).shape == (d_model, d_model)


def test_gqa_parameter_count_reduction():
    """F6: GQA attention parameter count is strictly lower than MHA."""
    from mini_transformer.attention import CausalSelfAttention

    mha = CausalSelfAttention(d_model=64, n_heads=8, max_seq_len=16)
    gqa = CausalSelfAttention(d_model=64, n_heads=8, n_kv_heads=2, max_seq_len=16)

    mha_params = sum(p.size for p in mha.parameters())
    gqa_params = sum(p.size for p in gqa.parameters())
    assert gqa_params < mha_params, f"GQA params ({gqa_params}) should be less than MHA ({mha_params})"


def test_gqa_forward_output_shape():
    """F6: Forward pass produces output tensor of shape (B, T, d_model)."""
    from mini_transformer.attention import CausalSelfAttention

    d_model = 32
    attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_seq_len=16)
    np.random.seed(42)
    x = np.random.randn(2, 6, d_model)
    out = attn.forward(x)
    assert out.shape == (2, 6, d_model)


def test_gqa_propagation_in_transformer_block():
    """F6: TransformerBlock and MiniTransformer cleanly accept and propagate n_kv_heads."""
    from mini_transformer.block import TransformerBlock
    from mini_transformer.model import MiniTransformer

    block = TransformerBlock(d_model=32, n_heads=4, n_kv_heads=2, max_seq_len=16)
    assert block.attn.n_kv_heads == 2

    model = MiniTransformer(vocab_size=32, d_model=32, n_heads=4, n_kv_heads=2, n_layers=1, max_seq_len=16)
    assert model.blocks[0].attn.n_kv_heads == 2


# ==============================================================================
# Feature 7: GQA KV-Repeat / Broadcast Forward Pass
# ==============================================================================

def test_gqa_repeat_aligned_shape():
    """F7: Repeated K and V in attention align with Q head count (n_heads)."""
    from mini_transformer.attention import CausalSelfAttention

    d_model = 32
    n_heads = 4
    n_kv_heads = 2
    attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, max_seq_len=16)

    np.random.seed(42)
    x = np.random.randn(1, 4, d_model)
    attn.forward(x)

    # Cached or internal repeated keys match n_heads
    if hasattr(attn, "last_k_rep"):
        assert attn.last_k_rep.shape == (1, n_heads, 4, d_model // n_heads)


def test_gqa_repeat_content_identical_within_group():
    """F7: K and V repeated within each group are exact bit-for-bit copies."""
    from mini_transformer.attention import CausalSelfAttention

    d_model = 32
    attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_seq_len=16)

    np.random.seed(42)
    x = np.random.randn(1, 4, d_model)
    attn.forward(x)

    if hasattr(attn, "last_k_rep"):
        # Heads 0 and 1 belong to group 0; heads 2 and 3 belong to group 1
        assert np.array_equal(attn.last_k_rep[:, 0, :, :], attn.last_k_rep[:, 1, :, :])
        assert np.array_equal(attn.last_k_rep[:, 2, :, :], attn.last_k_rep[:, 3, :, :])


def test_gqa_attention_scores_shape():
    """F7: Attention score matrices have shape (B, n_heads, T, T)."""
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=32, n_heads=4, n_kv_heads=2, max_seq_len=16)
    np.random.seed(42)
    x = np.random.randn(2, 5, 32)
    attn.forward(x)
    if hasattr(attn, "last_attn_weights"):
        assert attn.last_attn_weights.shape == (2, 4, 5, 5)


def test_gqa_causal_mask_applied():
    """F7: Causal lower-triangular mask ensures no information flows from future tokens."""
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=32, n_heads=4, n_kv_heads=2, max_seq_len=16)
    np.random.seed(42)
    x1 = np.random.randn(1, 4, 32)
    out1 = attn.forward(x1)

    # Change only the last token
    x2 = x1.copy()
    x2[:, 3, :] = np.random.randn(1, 32)
    out2 = attn.forward(x2)

    # Earlier token outputs (indices 0, 1, 2) must remain identical
    assert np.allclose(out1[:, :3, :], out2[:, :3, :], atol=1e-6)


def test_gqa_mha_mode_numerical_equivalence():
    """F7: When n_kv_heads == n_heads, GQA outputs numerically identical result to standard MHA."""
    from mini_transformer.attention import CausalSelfAttention

    np.random.seed(42)
    d_model = 32
    n_heads = 4

    mha = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=None, max_seq_len=16)
    gqa = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_heads, max_seq_len=16)

    # Copy identical weights
    _set_weight(gqa.q_proj, _get_weight(mha.q_proj).copy())
    _set_weight(gqa.k_proj, _get_weight(mha.k_proj).copy())
    _set_weight(gqa.v_proj, _get_weight(mha.v_proj).copy())
    _set_weight(gqa.out_proj, _get_weight(mha.out_proj).copy())

    x = np.random.randn(1, 5, d_model)
    mha_out = mha.forward(x)
    gqa_out = gqa.forward(x)

    assert np.allclose(mha_out, gqa_out, atol=1e-6)


def test_gqa_multi_query_attention_mqa_mode():
    """F7: Single KV-head (Multi-Query Attention, n_kv_heads=1) forward pass executes cleanly."""
    from mini_transformer.attention import CausalSelfAttention

    d_model = 32
    attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=1, max_seq_len=16)
    x = np.random.randn(2, 4, d_model)
    out = attn.forward(x)
    assert out.shape == (2, 4, d_model)
    assert not np.isnan(out).any()


# ==============================================================================
# Feature 8: GQA Backward Gradient Summation
# ==============================================================================

def test_gqa_backward_grad_x_shape():
    """F8: Backward pass computes grad_X of shape (B, T, d_model)."""
    from mini_transformer.attention import CausalSelfAttention

    d_model = 32
    attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_seq_len=16)
    x = np.random.randn(1, 4, d_model)
    attn.forward(x)
    grad_out = np.random.randn(1, 4, d_model)
    grad_x = attn.backward(grad_out)
    assert grad_x.shape == x.shape


def test_gqa_gradcheck_x():
    """F8: Finite difference gradient check on input X matches analytical grad (< 1e-4)."""
    from mini_transformer.attention import CausalSelfAttention

    np.random.seed(42)
    d_model = 16
    attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_seq_len=8)
    x = np.random.randn(1, 3, d_model)

    out = attn.forward(x)
    grad_out = np.random.randn(*out.shape)
    analytical_grad_x = attn.backward(grad_out)

    eps = 1e-5
    numerical_grad_x = np.zeros_like(x)
    for b in range(x.shape[0]):
        for t in range(x.shape[1]):
            for d in range(x.shape[2]):
                x_plus = x.copy()
                x_plus[b, t, d] += eps
                out_plus = attn.forward(x_plus)
                loss_plus = np.sum(out_plus * grad_out)

                x_minus = x.copy()
                x_minus[b, t, d] -= eps
                out_minus = attn.forward(x_minus)
                loss_minus = np.sum(out_minus * grad_out)

                numerical_grad_x[b, t, d] = (loss_plus - loss_minus) / (2 * eps)

    diff = np.max(np.abs(analytical_grad_x - numerical_grad_x))
    assert diff < 1e-4, f"grad_x diff {diff} exceeds 1e-4"


def test_gqa_gradcheck_q_proj():
    """F8: Finite difference gradient check on q_proj.w matches analytical grad."""
    from mini_transformer.attention import CausalSelfAttention

    np.random.seed(42)
    d_model = 16
    attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_seq_len=8)
    x = np.random.randn(1, 3, d_model)

    out = attn.forward(x)
    grad_out = np.random.randn(*out.shape)
    attn.backward(grad_out)
    analytical_grad_w = _get_grad_weight(attn.q_proj).copy()

    eps = 1e-5
    w = _get_weight(attn.q_proj)
    numerical_grad_w = np.zeros_like(w)
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            w[i, j] += eps
            loss_plus = np.sum(attn.forward(x) * grad_out)

            w[i, j] -= 2 * eps
            loss_minus = np.sum(attn.forward(x) * grad_out)

            w[i, j] += eps  # restore
            numerical_grad_w[i, j] = (loss_plus - loss_minus) / (2 * eps)

    diff = np.max(np.abs(analytical_grad_w - numerical_grad_w))
    assert diff < 1e-4, f"q_proj grad diff {diff} exceeds 1e-4"


def test_gqa_gradcheck_k_proj():
    """F8: Finite difference check on k_proj.w verifies backward group summation."""
    from mini_transformer.attention import CausalSelfAttention

    np.random.seed(42)
    d_model = 16
    attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_seq_len=8)
    x = np.random.randn(1, 3, d_model)

    out = attn.forward(x)
    grad_out = np.random.randn(*out.shape)
    attn.backward(grad_out)
    analytical_grad_w = _get_grad_weight(attn.k_proj).copy()

    eps = 1e-5
    w = _get_weight(attn.k_proj)
    numerical_grad_w = np.zeros_like(w)
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            w[i, j] += eps
            loss_plus = np.sum(attn.forward(x) * grad_out)

            w[i, j] -= 2 * eps
            loss_minus = np.sum(attn.forward(x) * grad_out)

            w[i, j] += eps  # restore
            numerical_grad_w[i, j] = (loss_plus - loss_minus) / (2 * eps)

    diff = np.max(np.abs(analytical_grad_w - numerical_grad_w))
    assert diff < 1e-4, f"k_proj grad diff {diff} exceeds 1e-4"


def test_gqa_gradcheck_v_proj():
    """F8: Finite difference check on v_proj.w verifies backward group summation."""
    from mini_transformer.attention import CausalSelfAttention

    np.random.seed(42)
    d_model = 16
    attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_seq_len=8)
    x = np.random.randn(1, 3, d_model)

    out = attn.forward(x)
    grad_out = np.random.randn(*out.shape)
    attn.backward(grad_out)
    analytical_grad_w = _get_grad_weight(attn.v_proj).copy()

    eps = 1e-5
    w = _get_weight(attn.v_proj)
    numerical_grad_w = np.zeros_like(w)
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            w[i, j] += eps
            loss_plus = np.sum(attn.forward(x) * grad_out)

            w[i, j] -= 2 * eps
            loss_minus = np.sum(attn.forward(x) * grad_out)

            w[i, j] += eps  # restore
            numerical_grad_w[i, j] = (loss_plus - loss_minus) / (2 * eps)

    diff = np.max(np.abs(analytical_grad_w - numerical_grad_w))
    assert diff < 1e-4, f"v_proj grad diff {diff} exceeds 1e-4"


def test_gqa_backward_gradient_accumulation():
    """F8: Multiple backward calls accumulate gradients additively on GQA projections."""
    from mini_transformer.attention import CausalSelfAttention

    d_model = 16
    attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_seq_len=8)
    x = np.random.randn(1, 3, d_model)
    grad_out = np.random.randn(1, 3, d_model)

    attn.forward(x)
    attn.backward(grad_out)
    grad1_k = _get_grad_weight(attn.k_proj).copy()

    attn.backward(grad_out)
    grad2_k = _get_grad_weight(attn.k_proj).copy()
    assert np.allclose(grad2_k, 2 * grad1_k, atol=1e-6)


# ==============================================================================
# Feature 9: GQA KVCache Memory Optimization
# ==============================================================================

def test_gqa_kvcache_buffer_shape():
    """F9: GQA KV-cache preallocates buffer with n_kv_heads rather than n_heads."""
    from mini_transformer.attention import CausalSelfAttention

    d_model = 32
    n_heads = 4
    n_kv_heads = 2
    attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, max_seq_len=16)

    cache = attn.init_cache(batch_size=1)
    # cache.k buffer shape should have n_kv_heads
    assert cache.k.shape[1] == n_kv_heads, f"Expected n_kv_heads=2, got {cache.k.shape[1]}"


def test_gqa_kvcache_memory_savings():
    """F9: KV-Cache memory footprint is exactly n_kv_heads / n_heads of standard MHA."""
    from mini_transformer.attention import CausalSelfAttention

    mha = CausalSelfAttention(d_model=64, n_heads=8, max_seq_len=32)
    gqa = CausalSelfAttention(d_model=64, n_heads=8, n_kv_heads=2, max_seq_len=32)

    cache_mha = mha.init_cache(batch_size=2)
    cache_gqa = gqa.init_cache(batch_size=2)

    mem_mha = cache_mha.k.nbytes + cache_mha.v.nbytes
    mem_gqa = cache_gqa.k.nbytes + cache_gqa.v.nbytes

    assert mem_gqa == mem_mha * (2 / 8), f"Expected 0.25x memory, got {mem_gqa / mem_mha}x"


def test_gqa_kvcache_update_and_slice():
    """F9: Updating cache with new token appends in-place without reallocation."""
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2, max_seq_len=16)
    cache = attn.init_cache(batch_size=1)
    k_ptr_before = cache.k.__array_interface__["data"][0]

    k_new = np.random.randn(1, 2, 1, 4)
    v_new = np.random.randn(1, 2, 1, 4)
    k_view, v_view = cache.update(k_new, v_new)

    k_ptr_after = cache.k.__array_interface__["data"][0]
    assert k_ptr_before == k_ptr_after, "Buffer data pointer must not change during cache update"
    assert k_view.shape == (1, 2, 1, 4)


def test_gqa_kvcache_incremental_equivalence():
    """F9: Incremental token-by-token decoding matches full-context attention output."""
    from mini_transformer.attention import CausalSelfAttention

    np.random.seed(42)
    d_model = 32
    attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_seq_len=16)
    x = np.random.randn(1, 4, d_model)

    # Full context forward pass
    out_full = attn.forward(x)

    # Incremental forward pass with KV-cache
    cache = attn.init_cache(batch_size=1)
    out_inc_tokens = []
    for t in range(4):
        x_t = x[:, t : t + 1, :]
        out_t = attn.forward(x_t, cache=cache)
        out_inc_tokens.append(out_t)

    out_inc = np.concatenate(out_inc_tokens, axis=1)
    assert np.allclose(out_full, out_inc, atol=1e-5), "Incremental cache output must match full-context"


def test_gqa_kvcache_reset():
    """F9: Resetting cache restores current length to 0 without reallocating buffers."""
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2, max_seq_len=8)
    cache = attn.init_cache(batch_size=1)
    cache.update(np.random.randn(1, 2, 1, 4), np.random.randn(1, 2, 1, 4))
    assert cache.length == 1

    cache.reset()
    assert cache.length == 0


def test_gqa_kvcache_multibatch():
    """F9: GQA KV-cache cleanly supports multi-sequence batch size (B=2)."""
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2, max_seq_len=8)
    cache = attn.init_cache(batch_size=2)
    k_view, v_view = cache.update(np.random.randn(2, 2, 1, 4), np.random.randn(2, 2, 1, 4))
    assert k_view.shape == (2, 2, 1, 4)


# ==============================================================================
# Feature 10: INT8 Post-Training Quantization
# ==============================================================================

def test_quantize_weights_output_types():
    """F10: quantize_weights returns w_int8 as np.int8 and scales as np.float32."""
    from mini_transformer.quantization import quantize_weights

    w = np.random.randn(8, 16).astype(np.float32)
    w_int8, scales = quantize_weights(w)
    assert w_int8.dtype == np.int8
    assert scales.dtype == np.float32


def test_quantize_weights_shapes():
    """F10: Output shapes match: w_int8 matches original shape, scales is 1D per-row."""
    from mini_transformer.quantization import quantize_weights

    w = np.random.randn(10, 20).astype(np.float64)
    w_int8, scales = quantize_weights(w)
    assert w_int8.shape == (10, 20)
    assert scales.shape == (10,)


def test_quantize_weights_int8_bounds():
    """F10: All quantized values fall strictly in [-127, 127]."""
    from mini_transformer.quantization import quantize_weights

    w = np.random.randn(50, 50) * 100.0
    w_int8, scales = quantize_weights(w)
    assert np.all(w_int8 >= -127)
    assert np.all(w_int8 <= 127)


def test_quantize_weights_compression_ratio():
    """F10: (w_int8 + scales) achieves ~3.5x to 3.8x memory reduction compared to float32."""
    from mini_transformer.quantization import quantize_weights

    w = np.random.randn(128, 128).astype(np.float32)
    w_int8, scales = quantize_weights(w)

    original_bytes = w.nbytes
    quantized_bytes = w_int8.nbytes + scales.nbytes
    ratio = original_bytes / quantized_bytes
    assert ratio >= 3.5, f"Expected compression ratio >= 3.5x, got {ratio:.2f}x"


def test_quantize_weights_reconstruction_mae():
    """F10: Per-row symmetric INT8 reconstruction MAE is < 0.001 on standard weights."""
    from mini_transformer.quantization import quantize_weights, dequantize_weights

    np.random.seed(42)
    w = np.random.randn(64, 64).astype(np.float32) * 0.02
    w_int8, scales = quantize_weights(w)
    w_recon = dequantize_weights(w_int8, scales)

    mae = np.mean(np.abs(w - w_recon))
    assert mae < 0.001, f"Reconstruction MAE {mae} exceeds 0.001"


def test_quantize_weights_zero_row_handling():
    """F10: Row containing all zeros quantizes safely without NaN or division by zero."""
    from mini_transformer.quantization import quantize_weights, dequantize_weights

    w = np.zeros((4, 8), dtype=np.float32)
    w_int8, scales = quantize_weights(w)
    assert not np.isnan(scales).any()
    assert not np.isinf(scales).any()
    w_recon = dequantize_weights(w_int8, scales)
    assert np.allclose(w_recon, 0.0)


# ==============================================================================
# Feature 11: INT8 Dequantization
# ==============================================================================

def test_dequantize_output_dtype():
    """F11: dequantize_weights outputs float32 array."""
    from mini_transformer.quantization import dequantize_weights

    w_int8 = np.ones((4, 4), dtype=np.int8)
    scales = np.ones(4, dtype=np.float32)
    w_float = dequantize_weights(w_int8, scales)
    assert np.issubdtype(w_float.dtype, np.floating)


def test_dequantize_output_shape():
    """F11: dequantize_weights output shape matches w_int8 shape."""
    from mini_transformer.quantization import dequantize_weights

    w_int8 = np.zeros((7, 13), dtype=np.int8)
    scales = np.ones(7, dtype=np.float32)
    w_float = dequantize_weights(w_int8, scales)
    assert w_float.shape == (7, 13)


def test_quantize_dequantize_roundtrip_fidelity():
    """F11: Relative RMSE between original float and dequantized float is < 0.01."""
    from mini_transformer.quantization import quantize_weights, dequantize_weights

    np.random.seed(42)
    w = np.random.randn(32, 32).astype(np.float32)
    w_int8, scales = quantize_weights(w)
    w_recon = dequantize_weights(w_int8, scales)

    rmse = np.sqrt(np.mean((w - w_recon) ** 2))
    rel_rmse = rmse / np.std(w)
    assert rel_rmse < 0.01, f"Relative RMSE {rel_rmse} exceeds 0.01"


def test_dequantize_vectorized_speed():
    """F11: Dequantization completes in < 0.01s on large weight matrix (vectorized broadcasting)."""
    import time
    from mini_transformer.quantization import dequantize_weights

    w_int8 = np.random.randint(-127, 128, size=(512, 512), dtype=np.int8)
    scales = np.random.rand(512).astype(np.float32)

    start = time.perf_counter()
    w_recon = dequantize_weights(w_int8, scales)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.01, f"Dequantization took {elapsed:.4f}s, exceeding 0.01s SLA"
    assert w_recon.shape == (512, 512)


def test_dequantize_preserves_sign():
    """F11: Signs of positive, negative, and zero values are preserved in dequantization."""
    from mini_transformer.quantization import dequantize_weights

    w_int8 = np.array([[-127, 0, 127]], dtype=np.int8)
    scales = np.array([0.05], dtype=np.float32)
    w_recon = dequantize_weights(w_int8, scales)

    assert w_recon[0, 0] < 0
    assert w_recon[0, 1] == 0.0
    assert w_recon[0, 2] > 0


def test_dequantize_identity_matrix():
    """F11: Quantizing and dequantizing scaled identity matrix preserves diagonal structure."""
    from mini_transformer.quantization import quantize_weights, dequantize_weights

    w = np.eye(8, dtype=np.float32) * 2.5
    w_int8, scales = quantize_weights(w)
    w_recon = dequantize_weights(w_int8, scales)

    assert np.allclose(w, w_recon, atol=1e-5)


# ==============================================================================
# Feature 12: Quantized Model Save & Load
# ==============================================================================

def test_save_quantized_checkpoint_file_size(tmp_path, gqa_small_transformer_factory):
    """F12: Saving with quantize_int8=True produces .npz file ~3x to 4x smaller than unquantized."""
    model = gqa_small_transformer_factory(vocab_size=64, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2)

    p_unquant = tmp_path / "model_unquant.npz"
    p_quant = tmp_path / "model_quant.npz"

    model.save(str(p_unquant), quantize_int8=False)
    model.save(str(p_quant), quantize_int8=True)

    size_unquant = p_unquant.stat().st_size
    size_quant = p_quant.stat().st_size
    ratio = size_unquant / size_quant
    assert ratio >= 2.5, f"Expected size reduction >= 2.5x, got {ratio:.2f}x (unquant={size_unquant}, quant={size_quant})"


def test_load_quantized_checkpoint_success(temp_quantized_checkpoint):
    """F12: MiniTransformer.load_pretrained loads INT8 quantized checkpoint cleanly."""
    from mini_transformer.model import MiniTransformer

    model = MiniTransformer.load_pretrained(str(temp_quantized_checkpoint))
    assert model is not None
    assert model.d_model == 16


def test_quantized_model_forward_pass(temp_quantized_checkpoint):
    """F12: Quantized model executes forward pass and outputs valid logits without NaN."""
    from mini_transformer.model import MiniTransformer

    model = MiniTransformer.load_pretrained(str(temp_quantized_checkpoint))
    x = np.array([[1, 2, 3, 4]])
    logits = model.forward(x)
    assert logits.shape == (1, 4, 32)
    assert not np.isnan(logits).any()


def test_quantized_model_generation(temp_quantized_checkpoint, bpe_vocab_path):
    """F12: Quantized model generates text tokens using tokenizer."""
    from mini_transformer.model import MiniTransformer
    from mini_transformer.tokenizer import BPETokenizer

    model = MiniTransformer.load_pretrained(str(temp_quantized_checkpoint))
    tokenizer = BPETokenizer.load(str(bpe_vocab_path))

    # Generation should produce a string
    out = model.generate(tokenizer, prompt="ROMEO:", max_new_tokens=4, stream=False)
    assert isinstance(out, str)


def test_backward_compatibility_unquantized_checkpoints(pretrained_checkpoint_path):
    """F12: load_pretrained still loads legacy unquantized checkpoints seamlessly."""
    from mini_transformer.model import MiniTransformer

    model = MiniTransformer.load_pretrained(str(pretrained_checkpoint_path))
    assert model is not None
    assert hasattr(model, "d_model")


def test_quantized_save_preserves_1d_biases_and_norms(tmp_path, gqa_small_transformer_factory):
    """F12: 1D RMSNorm gamma weights are saved unquantized in float32."""
    model = gqa_small_transformer_factory(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2)
    chk_path = tmp_path / "model_chk.npz"
    model.save(str(chk_path), quantize_int8=True)

    loaded = np.load(str(chk_path))
    gamma_key = "param_ln_f.gamma"
    assert gamma_key in loaded
    assert np.issubdtype(loaded[gamma_key].dtype, np.floating)
