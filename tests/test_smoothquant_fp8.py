"""
Unit tests for SmoothQuant and FP8 (E4M3 / E5M2) Emulation (v0.8.0).
Pure NumPy verification of activation outlier scaling and bit-exact quantized operations.
"""

import numpy as np
import pytest

from mini_transformer.layers import Linear
from mini_transformer.smoothquant import (
    SmoothQuantLinear,
    compute_smoothquant_factors,
    generate_fp8_tables,
    quantize_fp8,
)


def test_fp8_codebook_generation():
    e4m3_table = generate_fp8_tables("e4m3")
    e5m2_table = generate_fp8_tables("e5m2")

    # E4M3: max normal value is 448.0
    assert np.max(e4m3_table) == 448.0
    assert np.min(e4m3_table) == -448.0
    # E5M2: max normal value is 57344.0
    assert np.max(e5m2_table) == 57344.0
    assert np.min(e5m2_table) == -57344.0

    # Tables must be sorted strictly monotonically
    assert np.all(np.diff(e4m3_table) > 0)
    assert np.all(np.diff(e5m2_table) > 0)


def test_fp8_quantization_clamping_and_accuracy():
    np.random.seed(42)
    # Inputs within standard normal range [-3.0, 3.0]
    x = np.random.randn(100).astype(np.float32)
    q_e4m3 = quantize_fp8(x, fmt="e4m3")
    mae_e4m3 = np.mean(np.abs(x - q_e4m3))

    # E4M3 has 3 mantissa bits (step ~ 0.125), so mean error < 0.05
    assert mae_e4m3 < 0.05

    # Out of range clamping
    huge_val = np.array([1000.0, -1000.0])
    q_clamped = quantize_fp8(huge_val, fmt="e4m3")
    assert q_clamped[0] == 448.0
    assert q_clamped[1] == -448.0


def test_smoothquant_factor_computation():
    d_in, d_out = 16, 32
    # Simulate activation with 1 severe outlier channel (channel 5 has 50x magnitude)
    X = np.random.randn(10, 8, d_in).astype(np.float32)
    X[:, :, 5] *= 50.0

    W = np.random.randn(d_in, d_out).astype(np.float32)

    factors = compute_smoothquant_factors(X, W, alpha=0.5)
    assert factors.shape == (d_in,)
    assert factors[5] > np.mean(factors) * 2.0  # Outlier channel receives higher scaling


def test_smoothquant_linear_forward():
    d_in, d_out = 16, 24
    base_linear = Linear(d_in, d_out, bias=True)
    calib_X = np.random.randn(8, 16, d_in).astype(np.float32)

    sq_layer = SmoothQuantLinear.from_linear(
        base_linear,
        calibration_X=calib_X,
        alpha=0.5,
        quant_format="e4m3",
    )

    test_X = np.random.randn(2, 4, d_in).astype(np.float32)
    y_fp32 = base_linear.forward(test_X)
    y_sq = sq_layer.forward(test_X)

    assert y_sq.shape == y_fp32.shape
    # Reconstruction MAE must be low
    mae = np.mean(np.abs(y_sq - y_fp32))
    assert mae < 0.15
