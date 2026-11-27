"""
Unit and Numerical Gradient Checking Tests for SwiGLU (Swish-Gated Linear Unit).
Validates:
- Architectural dimensions & default d_ff multiple-of-16 scaling.
- Exact forward pass against mathematical formula.
- Numerical stability on extreme values.
- Analytical backward gradients vs finite difference (< 1e-6) for:
  - Input X
  - W_gate, W_up, W_down
  - Biases b_gate, b_up, b_down
- TransformerBlock integration with activation="swiglu".
"""

import numpy as np
import pytest

from mini_transformer.layers import SwiGLU, _sigmoid
from mini_transformer.block import TransformerBlock


def compute_relative_error(grad_analytic: np.ndarray, grad_numeric: np.ndarray, eps: float = 1e-8) -> float:
    """Computes relative error: ||ga - gn|| / max(||ga|| + ||gn||, eps)."""
    diff = np.linalg.norm(grad_analytic - grad_numeric)
    denom = max(np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric), eps)
    return float(diff / denom)


class TestSwiGLUDimensions:
    def test_default_d_ff_multiple_of_16(self):
        """Default d_ff approx (8/3)*d_model rounded up to multiple of 16."""
        # For d_model=64: 8 * 64 / 3 = 170.666 -> rounded to 176
        swiglu64 = SwiGLU(d_model=64)
        assert swiglu64.d_ff % 16 == 0
        assert swiglu64.d_ff == 176

        # For d_model=16: 8 * 16 / 3 = 42.666 -> rounded to 48
        swiglu16 = SwiGLU(d_model=16)
        assert swiglu16.d_ff % 16 == 0
        assert swiglu16.d_ff == 48

        # For d_model=32: 8 * 32 / 3 = 85.333 -> rounded to 96
        swiglu32 = SwiGLU(d_model=32)
        assert swiglu32.d_ff % 16 == 0
        assert swiglu32.d_ff == 96

    def test_custom_d_ff(self):
        """Specifying explicit d_ff overrides the default calculation."""
        swiglu = SwiGLU(d_model=64, d_ff=128)
        assert swiglu.d_ff == 128
        assert swiglu.w_gate.params["W"].shape == (64, 128)
        assert swiglu.w_up.params["W"].shape == (64, 128)
        assert swiglu.w_down.params["W"].shape == (128, 64)

    def test_forward_output_shapes_2d_and_3d(self):
        """Forward handles both 2D (N, d_model) and 3D (B, T, d_model) inputs."""
        swiglu = SwiGLU(d_model=32, d_ff=64)

        # 3D: (B, T, d_model) -> (B, T, d_model)
        x_3d = np.random.randn(2, 5, 32)
        out_3d = swiglu.forward(x_3d)
        assert out_3d.shape == (2, 5, 32)

        # 2D: (N, d_model) -> (N, d_model)
        x_2d = np.random.randn(10, 32)
        out_2d = swiglu.forward(x_2d)
        assert out_2d.shape == (10, 32)

    def test_bias_parameter_shapes(self):
        """When bias=True, bias parameters exist and match layer dimensions."""
        swiglu_bias = SwiGLU(d_model=16, d_ff=32, bias=True)
        assert swiglu_bias.has_bias is True
        assert swiglu_bias.w_gate.params["b"].shape == (32,)
        assert swiglu_bias.w_up.params["b"].shape == (32,)
        assert swiglu_bias.w_down.params["b"].shape == (16,)


class TestSwiGLUForwardPass:
    def test_forward_matches_mathematical_formula(self):
        """Matches G = X @ W_gate, U = X @ W_up, S = G * sig(G), H = S * U, Y = H @ W_down."""
        np.random.seed(42)
        d_model, d_ff = 8, 16
        swiglu = SwiGLU(d_model=d_model, d_ff=d_ff, bias=False)
        X = np.random.randn(2, 3, d_model)

        out = swiglu.forward(X)

        # Manual computation
        W_g = swiglu.w_gate.params["W"]
        W_u = swiglu.w_up.params["W"]
        W_d = swiglu.w_down.params["W"]

        G = np.matmul(X, W_g)
        U = np.matmul(X, W_u)
        S = G * (1.0 / (1.0 + np.exp(-G)))
        H = S * U
        expected_out = np.matmul(H, W_d)

        max_diff = np.max(np.abs(out - expected_out))
        assert max_diff < 1e-12, f"SwiGLU forward mismatch: max diff = {max_diff}"

    def test_numerical_stability_extreme_values(self):
        """Verify that large positive and negative inputs do not produce NaNs or Infs."""
        swiglu = SwiGLU(d_model=8, d_ff=16)
        extreme_X = np.array([[-1000.0, 1000.0, -500.0, 500.0, 0.0, 1e-5, -1e5, 1e5]])
        out = swiglu.forward(extreme_X)

        assert not np.isnan(out).any(), "NaN detected in extreme input forward"
        assert not np.isinf(out).any(), "Inf detected in extreme input forward"

    def test_zero_input(self):
        """Zero input without bias should produce zero output."""
        swiglu = SwiGLU(d_model=8, d_ff=16, bias=False)
        X_zero = np.zeros((1, 4, 8))
        out = swiglu.forward(X_zero)
        assert np.allclose(out, 0.0)

    def test_single_token_edge_case(self):
        """Batch size 1, sequence length 1."""
        swiglu = SwiGLU(d_model=16, d_ff=32)
        X_single = np.random.randn(1, 1, 16)
        out = swiglu.forward(X_single)
        assert out.shape == (1, 1, 16)


class TestSwiGLUBackwardAnalyticalGradients:
    """Verifies analytical gradients of SwiGLU w.r.t input and parameters against finite difference (< 1e-6)."""

    def test_gradcheck_input_X(self):
        np.random.seed(101)
        B, T, d_model, d_ff = 2, 3, 4, 8
        swiglu = SwiGLU(d_model=d_model, d_ff=d_ff, bias=False)
        X = np.random.randn(B, T, d_model)
        h = 1e-5

        # Analytical gradient
        out = swiglu.forward(X)
        grad_out = np.random.randn(*out.shape)
        swiglu.zero_grad()
        grad_X_analytic = swiglu.backward(grad_out)

        # Numerical gradient for X
        grad_X_numeric = np.zeros_like(X)
        for b in range(B):
            for t in range(T):
                for d in range(d_model):
                    orig = X[b, t, d]
                    X[b, t, d] = orig + h
                    l_plus = np.sum(swiglu.forward(X) * grad_out)
                    X[b, t, d] = orig - h
                    l_minus = np.sum(swiglu.forward(X) * grad_out)
                    X[b, t, d] = orig
                    grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

        err_X = compute_relative_error(grad_X_analytic, grad_X_numeric)
        assert err_X < 1e-6, f"SwiGLU input X grad check failed: err={err_X}"

    def test_gradcheck_weights(self):
        np.random.seed(102)
        B, T, d_model, d_ff = 2, 2, 4, 8
        swiglu = SwiGLU(d_model=d_model, d_ff=d_ff, bias=False)
        X = np.random.randn(B, T, d_model)
        h = 1e-5

        out = swiglu.forward(X)
        grad_out = np.random.randn(*out.shape)
        swiglu.zero_grad()
        swiglu.backward(grad_out)

        # 1. Check W_down
        param_down = swiglu.w_down.params["W"]
        grad_down_analytic = swiglu.w_down.grads["W"].copy()
        grad_down_numeric = np.zeros_like(param_down)
        for i in range(param_down.shape[0]):
            for j in range(param_down.shape[1]):
                orig = param_down[i, j]
                param_down[i, j] = orig + h
                l_plus = np.sum(swiglu.forward(X) * grad_out)
                param_down[i, j] = orig - h
                l_minus = np.sum(swiglu.forward(X) * grad_out)
                param_down[i, j] = orig
                grad_down_numeric[i, j] = (l_plus - l_minus) / (2 * h)

        err_down = compute_relative_error(grad_down_analytic, grad_down_numeric)
        assert err_down < 1e-6, f"SwiGLU W_down grad check failed: err={err_down}"

        # 2. Check W_up
        param_up = swiglu.w_up.params["W"]
        grad_up_analytic = swiglu.w_up.grads["W"].copy()
        grad_up_numeric = np.zeros_like(param_up)
        for i in range(param_up.shape[0]):
            for j in range(param_up.shape[1]):
                orig = param_up[i, j]
                param_up[i, j] = orig + h
                l_plus = np.sum(swiglu.forward(X) * grad_out)
                param_up[i, j] = orig - h
                l_minus = np.sum(swiglu.forward(X) * grad_out)
                param_up[i, j] = orig
                grad_up_numeric[i, j] = (l_plus - l_minus) / (2 * h)

        err_up = compute_relative_error(grad_up_analytic, grad_up_numeric)
        assert err_up < 1e-6, f"SwiGLU W_up grad check failed: err={err_up}"

        # 3. Check W_gate
        param_gate = swiglu.w_gate.params["W"]
        grad_gate_analytic = swiglu.w_gate.grads["W"].copy()
        grad_gate_numeric = np.zeros_like(param_gate)
        for i in range(param_gate.shape[0]):
            for j in range(param_gate.shape[1]):
                orig = param_gate[i, j]
                param_gate[i, j] = orig + h
                l_plus = np.sum(swiglu.forward(X) * grad_out)
                param_gate[i, j] = orig - h
                l_minus = np.sum(swiglu.forward(X) * grad_out)
                param_gate[i, j] = orig
                grad_gate_numeric[i, j] = (l_plus - l_minus) / (2 * h)

        err_gate = compute_relative_error(grad_gate_analytic, grad_gate_numeric)
        assert err_gate < 1e-6, f"SwiGLU W_gate grad check failed: err={err_gate}"

    def test_gradcheck_with_biases(self):
        np.random.seed(103)
        B, T, d_model, d_ff = 2, 2, 4, 6
        swiglu = SwiGLU(d_model=d_model, d_ff=d_ff, bias=True)
        X = np.random.randn(B, T, d_model)
        h = 1e-5

        out = swiglu.forward(X)
        grad_out = np.random.randn(*out.shape)
        swiglu.zero_grad()
        swiglu.backward(grad_out)

        # Check b_down
        b_down = swiglu.w_down.params["b"]
        grad_b_down_analytic = swiglu.w_down.grads["b"].copy()
        grad_b_down_numeric = np.zeros_like(b_down)
        for j in range(b_down.shape[0]):
            orig = b_down[j]
            b_down[j] = orig + h
            l_plus = np.sum(swiglu.forward(X) * grad_out)
            b_down[j] = orig - h
            l_minus = np.sum(swiglu.forward(X) * grad_out)
            b_down[j] = orig
            grad_b_down_numeric[j] = (l_plus - l_minus) / (2 * h)

        err_b_down = compute_relative_error(grad_b_down_analytic, grad_b_down_numeric)
        assert err_b_down < 1e-6, f"SwiGLU b_down grad check failed: err={err_b_down}"

        # Check b_gate
        b_gate = swiglu.w_gate.params["b"]
        grad_b_gate_analytic = swiglu.w_gate.grads["b"].copy()
        grad_b_gate_numeric = np.zeros_like(b_gate)
        for j in range(b_gate.shape[0]):
            orig = b_gate[j]
            b_gate[j] = orig + h
            l_plus = np.sum(swiglu.forward(X) * grad_out)
            b_gate[j] = orig - h
            l_minus = np.sum(swiglu.forward(X) * grad_out)
            b_gate[j] = orig
            grad_b_gate_numeric[j] = (l_plus - l_minus) / (2 * h)

        err_b_gate = compute_relative_error(grad_b_gate_analytic, grad_b_gate_numeric)
        assert err_b_gate < 1e-6, f"SwiGLU b_gate grad check failed: err={err_b_gate}"

    def test_zero_grad_resets_all_buffers(self):
        swiglu = SwiGLU(d_model=8, d_ff=16, bias=True)
        X = np.random.randn(2, 3, 8)
        out = swiglu.forward(X)
        swiglu.backward(np.ones_like(out))

        assert np.any(swiglu.w_gate.grads["W"] != 0.0)
        assert np.any(swiglu.w_up.grads["W"] != 0.0)
        assert np.any(swiglu.w_down.grads["W"] != 0.0)

        swiglu.zero_grad()
        assert np.all(swiglu.w_gate.grads["W"] == 0.0)
        assert np.all(swiglu.w_up.grads["W"] == 0.0)
        assert np.all(swiglu.w_down.grads["W"] == 0.0)
        assert np.all(swiglu.w_gate.grads["b"] == 0.0)
        assert np.all(swiglu.w_up.grads["b"] == 0.0)
        assert np.all(swiglu.w_down.grads["b"] == 0.0)


class TestSwiGLUIntegration:
    def test_transformer_block_with_swiglu(self):
        """TransformerBlock with activation='swiglu' forward and backward executes cleanly."""
        block = TransformerBlock(d_model=16, n_heads=2, activation="swiglu", norm_type="rmsnorm")
        assert isinstance(block.ffn, SwiGLU)

        X = np.random.randn(2, 4, 16)
        out = block.forward(X)
        assert out.shape == (2, 4, 16)

        grad_out = np.random.randn(2, 4, 16)
        grad_X = block.backward(grad_out)
        assert grad_X.shape == (2, 4, 16)
        assert not np.isnan(grad_X).any()
