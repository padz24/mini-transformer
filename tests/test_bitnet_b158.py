"""
Unit tests for BitNet b1.58 Ternary Quantization and Addition-Only GEMM.
Fulfills v0.9.0 Bagian 1 specification.
"""

import numpy as np
import pytest

from mini_transformer.bitnet import (
    quantize_weights_ternary,
    pack_ternary_matrix,
    unpack_ternary_matrix,
    quantize_activations_int8,
    addition_only_gemm,
    BitLinear,
    quantize_model_bitnet,
)
from mini_transformer.layers import Linear
from mini_transformer.model import MiniTransformer


def test_quantize_weights_ternary_values():
    """Verify weights are strictly ternary {-1, 0, +1} and scaled by mean(|W|)."""
    np.random.seed(42)
    w = np.random.randn(64, 128).astype(np.float32)

    w_ternary, gamma = quantize_weights_ternary(w)

    assert gamma > 0.0
    unique_vals = set(np.unique(w_ternary))
    assert unique_vals.issubset({-1.0, 0.0, 1.0})

    # Expected gamma is mean(|W|)
    expected_gamma = float(np.mean(np.abs(w)))
    assert np.isclose(gamma, expected_gamma, rtol=1e-5)


def test_pack_unpack_roundtrip():
    """Verify 2-bit packing encodes 4 ternary weights per byte and unpacks bit-exact."""
    np.random.seed(123)
    # Shapes with columns multiple of 4
    w = np.random.choice([-1.0, 0.0, 1.0], size=(32, 64)).astype(np.float32)

    packed, orig_shape = pack_ternary_matrix(w)
    assert packed.dtype == np.uint8
    assert packed.shape == (32 * 16,)  # 1D byte array: (32 * 64) // 4 = 512 bytes

    # Footprint reduction check: 4x reduction vs uint8, 16x reduction vs float32
    assert packed.nbytes == w.size // 4
    assert packed.nbytes / w.nbytes == 0.0625  # 93.75% memory reduction!

    unpacked = unpack_ternary_matrix(packed, orig_shape)
    assert np.array_equal(w, unpacked)


def test_quantize_activations_int8():
    """Verify activations are scaled into [-128, 127] with dynamic per-token scaling."""
    np.random.seed(42)
    x = np.random.randn(2, 16, 64).astype(np.float32) * 5.0

    x_int8, s_x = quantize_activations_int8(x)

    assert x_int8.dtype == np.int8
    assert np.all(x_int8 >= -128)
    assert np.all(x_int8 <= 127)
    assert s_x.shape == (2, 16, 1)

    # Dequantized approximate match
    x_approx = x_int8.astype(np.float32) * s_x
    corr = np.corrcoef(x.ravel(), x_approx.ravel())[0, 1]
    assert corr > 0.95


def test_addition_only_gemm():
    """Verify addition_only_gemm matches integer accumulation without float ops."""
    np.random.seed(99)
    x_int8 = np.random.randint(-128, 128, size=(4, 8, 32), dtype=np.int8)
    w_ternary = np.random.choice([-1.0, 0.0, 1.0], size=(32, 16)).astype(np.float32)

    acc = addition_only_gemm(x_int8, w_ternary)
    assert acc.shape == (4, 8, 16)
    assert acc.dtype == np.int32

    # Standard matrix multiply as oracle
    expected = np.matmul(x_int8.astype(np.int32), w_ternary.astype(np.int32))
    assert np.array_equal(acc, expected)


def test_bitlinear_forward_pass():
    """Verify BitLinear module runs addition-only accumulation and returns float scaled result."""
    np.random.seed(42)
    in_features, out_features = 32, 64
    layer = BitLinear(in_features, out_features, bias=True)

    x = np.random.randn(2, 8, in_features).astype(np.float32)
    out = layer.forward(x)

    assert out.shape == (2, 8, out_features)
    assert np.all(np.isfinite(out))

    # Test from_linear conversion
    lin = Linear(in_features, out_features, bias=False)
    bit_lin = BitLinear.from_linear(lin)
    out_converted = bit_lin.forward(x)
    assert out_converted.shape == (2, 8, out_features)


def test_quantize_model_bitnet():
    """Verify full transformer can be converted to BitNet b1.58."""
    model = MiniTransformer(
        vocab_size=100,
        block_size=32,
        n_layer=2,
        n_head=2,
        d_model=32,
        d_ff=64,
    )
    model.eval()

    x = np.array([[1, 5, 10, 20]], dtype=np.int64)
    orig_logits = model.forward(x)

    # Convert to BitNet
    quantized_model, stats = quantize_model_bitnet(model)

    assert stats["layers_converted"] > 0
    assert stats["memory_reduction_pct"] > 90.0

    # Ensure forward pass succeeds
    bit_logits = quantized_model.forward(x)
    assert bit_logits.shape == orig_logits.shape
    assert np.all(np.isfinite(bit_logits))
