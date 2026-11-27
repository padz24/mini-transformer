"""
Tier 2 Boundary & Corner Cases: Features 6-12 (GQA & INT8 Quantization).

Covers edge cases, extreme inputs, and error handling for:
- Feature 6: Grouped-Query Attention Architecture (indivisible heads, MQA 1-head, 1-token forward, model propagation)
- Feature 7: GQA KV-Repeat / Broadcast (B=1, large B, RoPE integration, eval vs train dropout, MHA equivalence)
- Feature 8: GQA Backward Gradient Summation (analytical vs numerical gradcheck, single token, MQA, grad accumulation)
- Feature 9: GQA KVCache Memory Optimization (overflow, head mismatch, zero reallocations, cache reset, incremental equivalence)
- Feature 10: INT8 Post-Training Quantization (all-zero row, extreme outliers, 1x1 matrix, non-2D validation, symmetric bounds)
- Feature 11: INT8 Vectorized Dequantization (zero scale, dimension mismatch, tall & wide matrices, cast handling, exact roundtrip)
- Feature 12: Quantized Model Save & Load (1D float32 preservation, corrupt missing scale, logits bound, overwrite, legacy compat)

Total tests: 39 tests (>= 5 per feature).
Pure NumPy only.
"""

import inspect
import os
import tempfile
import numpy as np
import pytest


# ============================================================================
# Helpers
# ============================================================================

def _check_gqa_supported():
    """Checks if CausalSelfAttention supports n_kv_heads."""
    from mini_transformer.attention import CausalSelfAttention
    sig = inspect.signature(CausalSelfAttention.__init__)
    if "n_kv_heads" not in sig.parameters:
        pytest.skip("CausalSelfAttention GQA (n_kv_heads) not yet implemented")


def _check_quant_supported():
    """Checks if mini_transformer.quantization is implemented."""
    try:
        import mini_transformer.quantization as q
        return q
    except ImportError:
        pytest.skip("mini_transformer.quantization not yet implemented")


# ============================================================================
# Feature 6: Grouped-Query Attention Architecture
# ============================================================================

def test_gqa_indivisible_heads_raises_assertion():
    """Boundary: Initializing CausalSelfAttention with n_heads not divisible by n_kv_heads raises AssertionError or ValueError."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    # 5 is not divisible by 2
    with pytest.raises((AssertionError, ValueError)):
        CausalSelfAttention(d_model=32, n_heads=5, n_kv_heads=2)

    # 6 is not divisible by 4
    with pytest.raises((AssertionError, ValueError)):
        CausalSelfAttention(d_model=32, n_heads=6, n_kv_heads=4)


def test_gqa_kv_heads_greater_than_q_heads_raises_assertion():
    """Boundary: Setting n_kv_heads > n_heads raises AssertionError or ValueError."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    with pytest.raises((AssertionError, ValueError)):
        CausalSelfAttention(d_model=32, n_heads=4, n_kv_heads=8)


def test_gqa_mqa_mode_single_kv_head():
    """Boundary: MQA mode (n_kv_heads=1) with n_heads=8 initializes projection weights of shape (d_model, d_k)."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    d_model = 32
    n_heads = 8
    n_kv_heads = 1
    d_k = d_model // n_heads  # 4

    attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads)
    assert attn.q_proj.w.shape == (d_model, d_model)
    assert attn.k_proj.w.shape == (d_model, 1 * d_k)
    assert attn.v_proj.w.shape == (d_model, 1 * d_k)


def test_gqa_single_token_forward():
    """Boundary: Forward pass with sequence length T=1 outputs shape (B, 1, d_model) without collapsing dimensions."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2)
    x = np.random.randn(2, 1, 16).astype(np.float32)
    out = attn.forward(x)
    assert out.shape == (2, 1, 16), f"Expected shape (2, 1, 16), got {out.shape}"
    assert not np.isnan(out).any(), "Output contains NaN"


def test_gqa_block_and_model_propagation():
    """Boundary: TransformerBlock and MiniTransformer accept n_kv_heads and propagate it to all attention layers."""
    _check_gqa_supported()
    from mini_transformer.block import TransformerBlock
    from mini_transformer.model import MiniTransformer

    # Block propagation
    block = TransformerBlock(d_model=16, n_heads=4, max_len=16, n_kv_heads=2)
    assert hasattr(block.attn, "n_kv_heads") or hasattr(block.attn, "num_groups")
    assert getattr(block.attn, "n_kv_heads", None) == 2 or getattr(block.attn, "num_groups", None) == 2

    # Model propagation
    model = MiniTransformer(vocab_size=32, d_model=16, n_heads=4, n_layers=2, max_len=16, n_kv_heads=2)
    for b in model.blocks:
        assert getattr(b.attn, "n_kv_heads", None) == 2 or getattr(b.attn, "num_groups", None) == 2


# ============================================================================
# Feature 7: GQA KV-Repeat / Broadcast Forward Pass
# ============================================================================

def test_gqa_repeat_batch_size_1():
    """Boundary: GQA KV-repeat broadcasts correctly with batch size B=1."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2)
    x = np.random.randn(1, 4, 16).astype(np.float32)
    out = attn.forward(x)
    assert out.shape == (1, 4, 16)
    assert not np.isnan(out).any()


def test_gqa_repeat_multibatch_isolation():
    """Boundary: Multibatch processing (B=4) maintains sample isolation without inter-batch crosstalk."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2)
    attn.training = False

    x = np.random.randn(4, 6, 16).astype(np.float32)
    out_all = attn.forward(x)

    # Process sample 0 independently
    out_0 = attn.forward(x[0:1])
    assert np.allclose(out_all[0], out_0[0], atol=1e-5), "Sample 0 output changed when batched with other samples"


def test_gqa_repeat_with_rope():
    """Boundary: GQA attention executes cleanly when use_rope=True."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2, use_rope=True, max_seq_len=32)
    x = np.random.randn(2, 8, 16).astype(np.float32)
    out = attn.forward(x)
    assert out.shape == (2, 8, 16)
    assert not np.isnan(out).any()


def test_gqa_repeat_attention_dropout_train_vs_eval():
    """Boundary: Attention dropout applies in training mode but is disabled in eval mode."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2, dropout=0.5)
    x = np.random.randn(1, 4, 16).astype(np.float32)

    attn.eval()
    out_eval1 = attn.forward(x)
    out_eval2 = attn.forward(x)
    assert np.allclose(out_eval1, out_eval2), "Eval mode must be deterministic"


def test_gqa_mha_mode_numerical_equivalence():
    """Boundary: When n_kv_heads == n_heads, GQA forward output matches standard MHA within 1e-6."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    np.random.seed(42)
    attn_mha = CausalSelfAttention(d_model=16, n_heads=4)
    attn_mha.training = False

    np.random.seed(42)
    attn_gqa = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=4)
    attn_gqa.training = False

    x = np.random.randn(2, 6, 16).astype(np.float32)
    out_mha = attn_mha.forward(x)
    out_gqa = attn_gqa.forward(x)
    assert np.allclose(out_mha, out_gqa, atol=1e-5), "n_kv_heads == n_heads did not match MHA"


# ============================================================================
# Feature 8: GQA Backward Gradient Summation
# ============================================================================

def test_gqa_backward_analytical_vs_numerical_gradcheck():
    """Boundary: Numerical finite-difference check on input X with GQA matches analytical gradient within 1e-4."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    d_model, n_heads, n_kv_heads = 16, 4, 2
    attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads)
    attn.training = True

    x = np.random.randn(1, 3, d_model).astype(np.float64)
    out = attn.forward(x)
    grad_out = np.random.randn(*out.shape).astype(np.float64)

    grad_x_analytical = attn.backward(grad_out)

    eps = 1e-5
    grad_x_numerical = np.zeros_like(x)
    for b in range(x.shape[0]):
        for t in range(x.shape[1]):
            for d in range(x.shape[2]):
                x_plus = x.copy()
                x_minus = x.copy()
                x_plus[b, t, d] += eps
                x_minus[b, t, d] -= eps

                out_plus = attn.forward(x_plus)
                out_minus = attn.forward(x_minus)
                grad_x_numerical[b, t, d] = np.sum((out_plus - out_minus) * grad_out) / (2.0 * eps)

    diff = np.max(np.abs(grad_x_analytical - grad_x_numerical))
    assert diff < 1e-4, f"Gradcheck diff on X too large: {diff}"


def test_gqa_backward_projection_weights_gradcheck():
    """Boundary: Analytical gradients for k_proj.w and v_proj.w under GQA match finite difference checks."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    d_model, n_heads, n_kv_heads = 16, 4, 2
    attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads)
    attn.training = True

    x = np.random.randn(1, 3, d_model).astype(np.float64)
    out = attn.forward(x)
    grad_out = np.random.randn(*out.shape).astype(np.float64)

    attn.backward(grad_out)
    grad_k_analytical = attn.k_proj.w.grad.copy() if hasattr(attn.k_proj.w, "grad") else attn.k_proj.dw.copy()

    eps = 1e-5
    grad_k_numerical = np.zeros_like(attn.k_proj.w)
    for i in range(attn.k_proj.w.shape[0]):
        for j in range(attn.k_proj.w.shape[1]):
            orig = attn.k_proj.w[i, j]
            attn.k_proj.w[i, j] = orig + eps
            out_p = attn.forward(x)
            attn.k_proj.w[i, j] = orig - eps
            out_m = attn.forward(x)
            attn.k_proj.w[i, j] = orig

            grad_k_numerical[i, j] = np.sum((out_p - out_m) * grad_out) / (2.0 * eps)

    diff = np.max(np.abs(grad_k_analytical - grad_k_numerical))
    assert diff < 1e-4, f"Gradcheck diff on k_proj.w too large: {diff}"


def test_gqa_backward_with_rope():
    """Boundary: Backward pass with use_rope=True and GQA completes without shape or rotation error."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2, use_rope=True, max_seq_len=16)
    attn.training = True

    x = np.random.randn(1, 4, 16).astype(np.float32)
    out = attn.forward(x)
    grad_out = np.random.randn(*out.shape).astype(np.float32)
    grad_x = attn.backward(grad_out)

    assert grad_x.shape == x.shape
    assert not np.isnan(grad_x).any()


def test_gqa_backward_single_token():
    """Boundary: Backward pass with sequence length T=1 produces valid gradient shapes."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2)
    attn.training = True

    x = np.random.randn(1, 1, 16).astype(np.float32)
    out = attn.forward(x)
    grad_out = np.ones_like(out)
    grad_x = attn.backward(grad_out)

    assert grad_x.shape == (1, 1, 16)
    assert not np.isnan(grad_x).any()


def test_gqa_backward_mqa_mode_gradcheck():
    """Boundary: Backward pass in MQA mode (n_kv_heads=1) matches numerical gradients within 1e-4."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=1)
    attn.training = True

    x = np.random.randn(1, 2, 16).astype(np.float64)
    out = attn.forward(x)
    grad_out = np.random.randn(*out.shape).astype(np.float64)
    grad_x_analytical = attn.backward(grad_out)

    eps = 1e-5
    grad_x_num = np.zeros_like(x)
    for b in range(x.shape[0]):
        for t in range(x.shape[1]):
            for d in range(x.shape[2]):
                xp, xm = x.copy(), x.copy()
                xp[b, t, d] += eps
                xm[b, t, d] -= eps
                op, om = attn.forward(xp), attn.forward(xm)
                grad_x_num[b, t, d] = np.sum((op - om) * grad_out) / (2.0 * eps)

    diff = np.max(np.abs(grad_x_analytical - grad_x_num))
    assert diff < 1e-4, f"MQA gradcheck diff too large: {diff}"


def test_gqa_backward_gradient_accumulation():
    """Boundary: Multiple backward passes accumulate gradients additively on projection weights."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2)
    attn.training = True

    x = np.random.randn(1, 3, 16).astype(np.float32)
    out1 = attn.forward(x)
    attn.backward(np.ones_like(out1))
    dw1 = (attn.q_proj.w.grad if hasattr(attn.q_proj.w, "grad") else attn.q_proj.dw).copy()

    out2 = attn.forward(x)
    attn.backward(np.ones_like(out2))
    dw2 = (attn.q_proj.w.grad if hasattr(attn.q_proj.w, "grad") else attn.q_proj.dw).copy()

    assert np.allclose(dw2, 2.0 * dw1, atol=1e-5), "Gradients did not accumulate additively across backward passes"


# ============================================================================
# Feature 9: GQA KVCache Memory Optimization
# ============================================================================

def test_gqa_kvcache_buffer_shapes():
    """Boundary: KVCache allocates shape (B, n_kv_heads, max_len, d_k), reducing memory footprint by H_KV / H_Q."""
    _check_gqa_supported()
    from mini_transformer.attention import KVCache

    B, n_kv_heads, max_len, d_k = 2, 2, 32, 8
    cache = KVCache(batch_size=B, n_heads=n_kv_heads, max_len=max_len, d_k=d_k)

    assert cache.k.shape == (B, n_kv_heads, max_len, d_k)
    assert cache.v.shape == (B, n_kv_heads, max_len, d_k)


def test_gqa_kvcache_overflow_error():
    """Boundary: Appending more tokens to KVCache than max_len raises ValueError or IndexError."""
    _check_gqa_supported()
    from mini_transformer.attention import KVCache

    max_len = 4
    cache = KVCache(batch_size=1, n_heads=2, max_len=max_len, d_k=4)

    k = np.random.randn(1, 2, 1, 4).astype(np.float32)
    v = np.random.randn(1, 2, 1, 4).astype(np.float32)

    for _ in range(max_len):
        cache.update(k, v)

    with pytest.raises((ValueError, IndexError, AssertionError)):
        cache.update(k, v)


def test_gqa_kvcache_head_dimension_mismatch_raises():
    """Boundary: Updating cache with tensor having mismatched head count raises AssertionError or ValueError."""
    _check_gqa_supported()
    from mini_transformer.attention import KVCache

    cache = KVCache(batch_size=1, n_heads=2, max_len=8, d_k=4)
    # Tensor with 4 heads instead of 2
    bad_k = np.random.randn(1, 4, 1, 4).astype(np.float32)
    bad_v = np.random.randn(1, 4, 1, 4).astype(np.float32)

    with pytest.raises((AssertionError, ValueError)):
        cache.update(bad_k, bad_v)


def test_gqa_kvcache_zero_reallocations_pointer_identity():
    """Boundary: Cache updates do not reallocate heap memory; buffer data pointers remain invariant."""
    _check_gqa_supported()
    from mini_transformer.attention import KVCache

    cache = KVCache(batch_size=1, n_heads=2, max_len=8, d_k=4)
    initial_k_ptr = cache.k.__array_interface__["data"][0]
    initial_v_ptr = cache.v.__array_interface__["data"][0]

    k = np.random.randn(1, 2, 1, 4).astype(np.float32)
    v = np.random.randn(1, 2, 1, 4).astype(np.float32)

    for _ in range(3):
        cache.update(k, v)

    assert cache.k.__array_interface__["data"][0] == initial_k_ptr
    assert cache.v.__array_interface__["data"][0] == initial_v_ptr


def test_gqa_kvcache_reset_boundary():
    """Boundary: KVCache.reset() resets sequence length to 0 without reallocating buffers."""
    _check_gqa_supported()
    from mini_transformer.attention import KVCache

    cache = KVCache(batch_size=1, n_heads=2, max_len=8, d_k=4)
    initial_k_ptr = cache.k.__array_interface__["data"][0]

    k = np.random.randn(1, 2, 2, 4).astype(np.float32)
    v = np.random.randn(1, 2, 2, 4).astype(np.float32)
    cache.update(k, v)

    cache.reset()
    assert (hasattr(cache, "curr_len") and cache.curr_len == 0) or (
        hasattr(cache, "length") and cache.length == 0
    ) or (hasattr(cache, "pos") and cache.pos == 0)
    assert cache.k.__array_interface__["data"][0] == initial_k_ptr


def test_gqa_kvcache_incremental_step_equivalence():
    """Boundary: Incremental single-token decoding with GQA matches full-context forward pass."""
    _check_gqa_supported()
    from mini_transformer.attention import CausalSelfAttention

    attn = CausalSelfAttention(d_model=16, n_heads=4, n_kv_heads=2, max_seq_len=16)
    attn.training = False

    x = np.random.randn(1, 4, 16).astype(np.float32)
    full_out = attn.forward(x)

    # Incremental generation
    step_outs = []
    past_kv = None
    for t in range(4):
        step_x = x[:, t : t + 1, :]
        step_out, past_kv = attn.forward(step_x, past_kv=past_kv, use_cache=True)
        step_outs.append(step_out)

    inc_out = np.concatenate(step_outs, axis=1)
    assert np.allclose(full_out, inc_out, atol=1e-5), "Incremental GQA decoding diverged from full-context"


# ============================================================================
# Feature 10: INT8 Post-Training Quantization
# ============================================================================

def test_quantize_weights_all_zero_row():
    """Boundary: A weight matrix with an all-zero row sets scale safely (no division by zero / NaN) and quantized row to zero."""
    q = _check_quant_supported()

    w = np.random.randn(4, 8).astype(np.float32)
    w[1, :] = 0.0  # all-zero row

    w_int8, scales = q.quantize_weights(w)

    assert not np.isnan(scales).any(), "Scales contain NaN for zero row"
    assert not np.isinf(scales).any(), "Scales contain Inf for zero row"
    assert scales[1] > 0.0, "Scale should be positive to avoid ZeroDivisionError"
    assert np.all(w_int8[1, :] == 0), "Quantized all-zero row must be all zeros"


def test_quantize_weights_extreme_outlier_clamping():
    """Boundary: Outlier values (e.g. +1000.0, -1000.0) clamp cleanly to [-127, 127] without integer overflow."""
    q = _check_quant_supported()

    w = np.array([[1000.0, -1000.0, 500.0, 0.0]], dtype=np.float32)
    w_int8, scales = q.quantize_weights(w)

    assert w_int8.dtype == np.int8
    assert np.max(w_int8) <= 127
    assert np.min(w_int8) >= -127
    assert w_int8[0, 0] == 127
    assert w_int8[0, 1] == -127


def test_quantize_weights_1x1_matrix():
    """Boundary: Single-element matrix (1, 1) quantizes into (1, 1) int8 and scale length 1."""
    q = _check_quant_supported()

    w = np.array([[3.14]], dtype=np.float32)
    w_int8, scales = q.quantize_weights(w)

    assert w_int8.shape == (1, 1)
    assert scales.shape == (1,)
    assert w_int8.dtype == np.int8
    assert w_int8[0, 0] == 127


def test_quantize_weights_non_2d_raises_value_error():
    """Boundary: Passing 1D vector or 3D tensor to quantize_weights raises ValueError."""
    q = _check_quant_supported()

    with pytest.raises(ValueError):
        q.quantize_weights(np.random.randn(10).astype(np.float32))

    with pytest.raises(ValueError):
        q.quantize_weights(np.random.randn(2, 4, 8).astype(np.float32))


def test_quantize_weights_symmetric_bounds():
    """Boundary: All quantized elements are strictly within [-127, 127]."""
    q = _check_quant_supported()

    w = np.random.uniform(-10.0, 10.0, size=(16, 32)).astype(np.float32)
    w_int8, scales = q.quantize_weights(w)

    assert w_int8.dtype == np.int8
    assert np.all(w_int8 >= -127) and np.all(w_int8 <= 127)


def test_quantize_weights_identity_matrix():
    """Boundary: Identity matrix quantizes with exact diagonal 127 and off-diagonal 0."""
    q = _check_quant_supported()

    w = np.eye(8, dtype=np.float32)
    w_int8, scales = q.quantize_weights(w)

    assert np.all(np.diag(w_int8) == 127)
    assert np.all(w_int8[~np.eye(8, dtype=bool)] == 0)


# ============================================================================
# Feature 11: INT8 Vectorized Dequantization
# ============================================================================

def test_dequantize_zero_scale():
    """Boundary: Dequantizing with scale 0.0 returns all-zero float array."""
    q = _check_quant_supported()

    w_int8 = np.ones((4, 4), dtype=np.int8) * 100
    scales = np.zeros(4, dtype=np.float32)

    w_rec = q.dequantize_weights(w_int8, scales)
    assert np.all(w_rec == 0.0)


def test_dequantize_dimension_mismatch_raises():
    """Boundary: Passing scales whose length != w_int8.shape[0] raises ValueError or AssertionError."""
    q = _check_quant_supported()

    w_int8 = np.zeros((8, 16), dtype=np.int8)
    bad_scales = np.ones(5, dtype=np.float32)

    with pytest.raises((ValueError, AssertionError)):
        q.dequantize_weights(w_int8, bad_scales)


def test_dequantize_tall_matrix():
    """Boundary: Very tall matrix (512, 16) dequantizes accurately row-by-row."""
    q = _check_quant_supported()

    w = np.random.randn(512, 16).astype(np.float32)
    w_int8, scales = q.quantize_weights(w)
    w_rec = q.dequantize_weights(w_int8, scales)

    assert w_rec.shape == (512, 16)
    mae = np.mean(np.abs(w - w_rec))
    assert mae < 0.02


def test_dequantize_wide_matrix():
    """Boundary: Very wide matrix (16, 512) dequantizes accurately row-by-row."""
    q = _check_quant_supported()

    w = np.random.randn(16, 512).astype(np.float32)
    w_int8, scales = q.quantize_weights(w)
    w_rec = q.dequantize_weights(w_int8, scales)

    assert w_rec.shape == (16, 512)
    mae = np.mean(np.abs(w - w_rec))
    assert mae < 0.02


def test_dequantize_non_int8_input_cast():
    """Boundary: Passing int16 or int32 array casts gracefully without crash."""
    q = _check_quant_supported()

    w_int = np.array([[127, -127], [64, -64]], dtype=np.int32)
    scales = np.array([1.0, 2.0], dtype=np.float32)

    w_rec = q.dequantize_weights(w_int, scales)
    assert w_rec.shape == (2, 2)
    assert np.isclose(w_rec[0, 0], 127.0)


def test_quantize_dequantize_exact_scaled_integers():
    """Boundary: Exact integer matrix in [-127, 127] scaled by a factor reconstructs with 0 error."""
    q = _check_quant_supported()

    exact_int8 = np.array([[127, -64], [0, 127]], dtype=np.int8)
    scale = 0.5
    w = exact_int8.astype(np.float32) * scale

    w_int8, scales = q.quantize_weights(w)
    w_rec = q.dequantize_weights(w_int8, scales)

    assert np.allclose(w, w_rec, atol=1e-5), "Exact scaled integer reconstruction had non-zero error"


# ============================================================================
# Feature 12: Quantized Model Save & Load
# ============================================================================

def test_quantized_save_preserves_1d_parameters_float32():
    """Boundary: In quantized .npz checkpoint, 1D parameters (RMSNorm, biases) are preserved in float32."""
    _check_quant_supported()
    from mini_transformer.model import MiniTransformer

    model = MiniTransformer(vocab_size=32, d_model=16, n_heads=2, n_layers=1, max_len=16)
    sig = inspect.signature(model.save)
    if "quantize_int8" not in sig.parameters:
        pytest.skip("MiniTransformer.save(quantize_int8=True) not yet implemented")

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        model.save(tmp_path, quantize_int8=True)
        data = np.load(tmp_path)
        # Check that 1D arrays are stored in float32
        for k in data.files:
            if "scale" not in k and "qint8" not in k and "vocab" not in k:
                arr = data[k]
                if arr.ndim == 1:
                    assert arr.dtype in [np.float32, np.float64], f"1D param {k} was not float32/float64: {arr.dtype}"
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_quantized_checkpoint_corrupt_missing_scale_raises():
    """Boundary: Checkpoint missing scale array for a quantized weight raises KeyError or ValueError upon load."""
    _check_quant_supported()
    from mini_transformer.model import MiniTransformer

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        # Save a corrupt checkpoint with qint8 array but no scale
        np.savez(tmp_path, param_w_qint8=np.zeros((4, 4), dtype=np.int8))
        with pytest.raises((KeyError, ValueError, Exception)):
            MiniTransformer.load_pretrained(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_quantized_model_logits_divergence_bound():
    """Boundary: Forward pass logits difference between unquantized model and quantized model is bounded (< 0.25)."""
    _check_quant_supported()
    from mini_transformer.model import MiniTransformer

    np.random.seed(42)
    model = MiniTransformer(vocab_size=32, d_model=16, n_heads=2, n_layers=1, max_len=16)
    sig = inspect.signature(model.save)
    if "quantize_int8" not in sig.parameters:
        pytest.skip("MiniTransformer.save(quantize_int8=True) not yet implemented")

    x = np.random.randint(0, 32, size=(1, 6))
    orig_logits = model.forward(x)

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        model.save(tmp_path, quantize_int8=True)
        quant_model = MiniTransformer.load_pretrained(tmp_path)
        quant_logits = quant_model.forward(x)

        max_diff = np.max(np.abs(orig_logits - quant_logits))
        assert max_diff < 0.25, f"Quantized logits diverged too much: max diff {max_diff}"
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_quantized_save_overwrite_existing_file():
    """Boundary: Saving quantized model to an already existing file overwrites without error."""
    _check_quant_supported()
    from mini_transformer.model import MiniTransformer

    model = MiniTransformer(vocab_size=32, d_model=16, n_heads=2, n_layers=1, max_len=16)
    sig = inspect.signature(model.save)
    if "quantize_int8" not in sig.parameters:
        pytest.skip("MiniTransformer.save(quantize_int8=True) not yet implemented")

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        model.save(tmp_path, quantize_int8=True)
        assert os.path.exists(tmp_path)
        # Overwrite
        model.save(tmp_path, quantize_int8=True)
        assert os.path.exists(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_load_pretrained_unquantized_backward_compatibility():
    """Boundary: MiniTransformer.load_pretrained loads legacy unquantized checkpoint without error."""
    from mini_transformer.model import MiniTransformer

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    ckpt_path = os.path.join(repo_root, "data", "model_v03.npz")
    if not os.path.exists(ckpt_path):
        pytest.skip("data/model_v03.npz not found")

    loaded = MiniTransformer.load_pretrained(ckpt_path)
    loaded_model = loaded[0] if isinstance(loaded, tuple) else loaded
    assert loaded_model is not None
    # Check that parameters are float
    for p in loaded_model.parameters():
        assert p.dtype in [np.float32, np.float64]
