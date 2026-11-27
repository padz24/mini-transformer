"""
Unit tests and analytical finite-difference gradient checks for DoRA (v0.8.0).
Pure NumPy validation of Weight-Decomposed Low-Rank Adaptation.
"""

import numpy as np
import pytest

from mini_transformer.layers import Linear
from mini_transformer.dora import (
    DoRALinear,
    apply_dora,
    get_dora_params_and_grads,
    merge_dora_weights,
    unmerge_dora_weights,
)
from mini_transformer.model import MiniTransformer


def test_dora_initialization_exact_identity():
    np.random.seed(42)
    d_in, d_out, r = 8, 12, 4
    base_linear = Linear(d_in, d_out, bias=True)
    dora = DoRALinear.from_linear(base_linear, r=r, lora_alpha=8.0)

    # At init, lora_B is all zeros, so delta_W is zero
    assert np.all(dora.params["lora_B"] == 0.0)
    # Output of DoRA must match base_linear EXACTLY at init
    X = np.random.randn(2, 5, d_in).astype(np.float32)
    y_base = base_linear.forward(X)
    y_dora = dora.forward(X)

    np.testing.assert_allclose(y_dora, y_base, rtol=1e-5, atol=1e-6)


def test_dora_analytical_gradient_check_finite_difference():
    """
    Finite difference numerical gradcheck verifying exact analytical backward pass
    for DoRA magnitude m, low-rank adapter A, and adapter B.
    """
    np.random.seed(1337)
    d_in, d_out, r = 4, 6, 2
    dora = DoRALinear(d_in, d_out, r=r, lora_alpha=4.0, bias=False, dtype=np.float64)

    # Initialize non-zero A and B for gradcheck
    dora.params["lora_A"] = np.random.randn(d_in, r) * 0.1
    dora.params["lora_B"] = np.random.randn(r, d_out) * 0.1
    dora.params["dora_m"] = np.random.uniform(0.5, 2.0, size=(d_out,))

    X = np.random.randn(2, 3, d_in).astype(np.float64)

    # Forward
    Y = dora.forward(X)
    # Loss: L = 0.5 * sum(Y^2)
    grad_Y = Y.copy()

    # Analytical backward
    dora.grads["dora_m"].fill(0.0)
    dora.grads["lora_A"].fill(0.0)
    dora.grads["lora_B"].fill(0.0)
    grad_X = dora.backward(grad_Y)

    eps = 1e-6

    # 1. Gradcheck for dora_m
    m_analytic = dora.grads["dora_m"].copy()
    m_num = np.zeros_like(m_analytic)
    for i in range(d_out):
        orig = dora.params["dora_m"][i]
        dora.params["dora_m"][i] = orig + eps
        y_pos = dora.forward(X)
        l_pos = 0.5 * np.sum(y_pos ** 2)

        dora.params["dora_m"][i] = orig - eps
        y_neg = dora.forward(X)
        l_neg = 0.5 * np.sum(y_neg ** 2)

        dora.params["dora_m"][i] = orig
        m_num[i] = (l_pos - l_neg) / (2 * eps)

    rel_error_m = np.max(np.abs(m_analytic - m_num) / (np.maximum(np.abs(m_analytic), np.abs(m_num)) + 1e-12))
    assert rel_error_m < 1e-5, f"DoRA magnitude gradcheck failed! Rel error: {rel_error_m}"

    # 2. Gradcheck for lora_A
    a_analytic = dora.grads["lora_A"].copy()
    a_num = np.zeros_like(a_analytic)
    for i in range(d_in):
        for j in range(r):
            orig = dora.params["lora_A"][i, j]
            dora.params["lora_A"][i, j] = orig + eps
            y_pos = dora.forward(X)
            l_pos = 0.5 * np.sum(y_pos ** 2)

            dora.params["lora_A"][i, j] = orig - eps
            y_neg = dora.forward(X)
            l_neg = 0.5 * np.sum(y_neg ** 2)

            dora.params["lora_A"][i, j] = orig
            a_num[i, j] = (l_pos - l_neg) / (2 * eps)

    rel_error_a = np.max(np.abs(a_analytic - a_num) / (np.maximum(np.abs(a_analytic), np.abs(a_num)) + 1e-12))
    assert rel_error_a < 1e-5, f"DoRA adapter A gradcheck failed! Rel error: {rel_error_a}"

    # 3. Gradcheck for lora_B
    b_analytic = dora.grads["lora_B"].copy()
    b_num = np.zeros_like(b_analytic)
    for i in range(r):
        for j in range(d_out):
            orig = dora.params["lora_B"][i, j]
            dora.params["lora_B"][i, j] = orig + eps
            y_pos = dora.forward(X)
            l_pos = 0.5 * np.sum(y_pos ** 2)

            dora.params["lora_B"][i, j] = orig - eps
            y_neg = dora.forward(X)
            l_neg = 0.5 * np.sum(y_neg ** 2)

            dora.params["lora_B"][i, j] = orig
            b_num[i, j] = (l_pos - l_neg) / (2 * eps)

    rel_error_b = np.max(np.abs(b_analytic - b_num) / (np.maximum(np.abs(b_analytic), np.abs(b_num)) + 1e-12))
    assert rel_error_b < 1e-5, f"DoRA adapter B gradcheck failed! Rel error: {rel_error_b}"


def test_dora_merge_and_unmerge():
    np.random.seed(42)
    dora = DoRALinear(6, 8, r=2, lora_alpha=4.0)
    dora.params["lora_A"] = np.random.randn(6, 2).astype(np.float32)
    dora.params["lora_B"] = np.random.randn(2, 8).astype(np.float32)

    X = np.random.randn(3, 6).astype(np.float32)
    y_unmerged = dora.forward(X)

    # Merge weights
    dora.merge_weights()
    assert dora.merged is True
    y_merged = dora.forward(X)

    np.testing.assert_allclose(y_merged, y_unmerged, rtol=1e-5, atol=1e-6)

    # Unmerge weights
    dora.unmerge_weights()
    assert dora.merged is False
    y_restored = dora.forward(X)
    np.testing.assert_allclose(y_restored, y_unmerged, rtol=1e-5, atol=1e-6)


def test_apply_dora_to_model():
    model = MiniTransformer(vocab_size=32, block_size=16, n_layer=2, n_head=2, d_model=16)
    count = apply_dora(model, r=2, lora_alpha=4.0)
    assert count > 0

    params_and_grads = get_dora_params_and_grads(model)
    assert len(params_and_grads) > 0
    param_names = [name for name, _, _ in params_and_grads]
    assert any("dora_m" in n for n in param_names)
    assert any("lora_A" in n for n in param_names)
    assert any("lora_B" in n for n in param_names)
