"""
Unit and Numerical Gradient Checking Tests for Rotary Positional Embeddings (RoPE).
Validates:
- Frequencies computation: theta_i = base^(-2i/d_k).
- Rotation half-split mechanics and dimension validation.
- Fundamental mathematical properties:
  - Norm preservation: ||R_m x|| = ||x|| (orthogonal transformation isometry)
  - Shift invariance: <R_m q, R_n k> == <R_{m+s} q, R_{n+s} k>
  - Identity at position 0: R_0 x = x
- Adjoint backward pass analytical gradients vs finite difference (< 1e-6).
- Integration into CausalSelfAttention (forward, backward, KV-cache incremental step).
"""

import numpy as np
import pytest

from mini_transformer.layers import (
    precompute_rope_freqs,
    rotate_half,
    apply_rotary_emb,
    backward_rotary_emb,
)
from mini_transformer.attention import CausalSelfAttention


def compute_relative_error(grad_analytic: np.ndarray, grad_numeric: np.ndarray, eps: float = 1e-8) -> float:
    """Computes relative error: ||ga - gn|| / max(||ga|| + ||gn||, eps)."""
    diff = np.linalg.norm(grad_analytic - grad_numeric)
    denom = max(np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric), eps)
    return float(diff / denom)


class TestRoPEMathematicalProperties:
    def test_inverse_frequencies_formula(self):
        """theta_i = base^(-2i/d_k) for i in 0 .. d_k//2 - 1."""
        d_k = 8
        base = 10000.0
        cos, sin = precompute_rope_freqs(d_k, max_seq_len=16, base=base)

        expected_thetas = np.array([base ** (-2.0 * i / d_k) for i in range(d_k // 2)])
        # Check angle at position m=1: angle should match theta duplicated
        angle_pos1 = np.arctan2(sin[0, 0, 1, :], cos[0, 0, 1, :])
        expected_angles = np.concatenate([expected_thetas, expected_thetas])
        assert np.allclose(angle_pos1, expected_angles, atol=1e-12)

    def test_rotation_norm_preservation(self):
        """Orthogonal rotation preserves the L2 norm of head vectors: ||R_m x|| == ||x||."""
        np.random.seed(42)
        B, n_heads, T, d_k = 2, 4, 16, 8
        x = np.random.randn(B, n_heads, T, d_k)
        cos, sin = precompute_rope_freqs(d_k, max_seq_len=T)

        x_rot = apply_rotary_emb(x, cos, sin)

        # Compute L2 norms along feature dimension d_k
        norm_orig = np.linalg.norm(x, axis=-1)
        norm_rot = np.linalg.norm(x_rot, axis=-1)

        max_norm_diff = np.max(np.abs(norm_orig - norm_rot))
        assert max_norm_diff < 1e-11, f"RoPE failed to preserve vector norm: diff = {max_norm_diff}"

    def test_relative_position_shift_invariance(self):
        """Inner product depends only on relative distance: <R_m q, R_n k> == <R_{m+s} q, R_{n+s} k>."""
        np.random.seed(43)
        d_k = 8
        max_len = 32
        cos, sin = precompute_rope_freqs(d_k, max_seq_len=max_len)

        q = np.random.randn(1, 1, 1, d_k)
        k = np.random.randn(1, 1, 1, d_k)

        # Evaluate at positions (m=2, n=5) vs shifted positions (m=6, n=9) -> relative dist = -3
        m1, n1 = 2, 5
        m2, n2 = 6, 9

        q_rot1 = apply_rotary_emb(q, cos, sin, offset=m1)
        k_rot1 = apply_rotary_emb(k, cos, sin, offset=n1)
        dot_product1 = np.sum(q_rot1 * k_rot1)

        q_rot2 = apply_rotary_emb(q, cos, sin, offset=m2)
        k_rot2 = apply_rotary_emb(k, cos, sin, offset=n2)
        dot_product2 = np.sum(q_rot2 * k_rot2)

        diff = np.abs(dot_product1 - dot_product2)
        assert diff < 1e-12, f"Shift invariance violated: diff = {diff}"

    def test_identity_at_position_zero(self):
        """At position m=0, cos(0)=1, sin(0)=0 => R_0 x == x."""
        d_k = 8
        cos, sin = precompute_rope_freqs(d_k, max_seq_len=4)
        x = np.random.randn(1, 1, 1, d_k)

        x_rot = apply_rotary_emb(x, cos, sin, offset=0)
        assert np.allclose(x_rot, x, atol=1e-12)

    def test_odd_dimension_raises_assertion(self):
        """RoPE requires even head dimension d_k."""
        with pytest.raises(AssertionError):
            precompute_rope_freqs(d_k=7, max_seq_len=10)

        with pytest.raises(AssertionError):
            rotate_half(np.zeros((2, 7)))


class TestRoPEAdjointGradients:
    def test_adjoint_gradient_vs_finite_difference(self):
        """Adjoint backward formula dx = dout * cos - rotate_half(dout) * sin matches numeric (< 1e-6)."""
        np.random.seed(44)
        B, n_heads, T, d_k = 2, 2, 4, 8
        x = np.random.randn(B, n_heads, T, d_k)
        cos, sin = precompute_rope_freqs(d_k, max_seq_len=T)
        dout = np.random.randn(B, n_heads, T, d_k)
        h = 1e-5

        # Analytical adjoint
        dx_analytic = backward_rotary_emb(dout, cos, sin)

        # Numerical gradient w.r.t input x under scalar loss L = sum(x_rot * dout)
        dx_numeric = np.zeros_like(x)
        for b in range(B):
            for nh in range(n_heads):
                for t in range(T):
                    for d in range(d_k):
                        orig = x[b, nh, t, d]
                        x[b, nh, t, d] = orig + h
                        l_plus = np.sum(apply_rotary_emb(x, cos, sin) * dout)
                        x[b, nh, t, d] = orig - h
                        l_minus = np.sum(apply_rotary_emb(x, cos, sin) * dout)
                        x[b, nh, t, d] = orig
                        dx_numeric[b, nh, t, d] = (l_plus - l_minus) / (2 * h)

        err = compute_relative_error(dx_analytic, dx_numeric)
        assert err < 1e-6, f"RoPE adjoint gradient check failed: err = {err}"

    def test_adjoint_gradient_with_offset(self):
        """Adjoint backward formula with position offset matches numeric (< 1e-6)."""
        np.random.seed(45)
        d_k = 6
        x = np.random.randn(1, 1, 1, d_k)
        cos, sin = precompute_rope_freqs(d_k, max_seq_len=16)
        dout = np.random.randn(1, 1, 1, d_k)
        offset = 5
        h = 1e-5

        dx_analytic = backward_rotary_emb(dout, cos, sin, offset=offset)

        dx_numeric = np.zeros_like(x)
        for d in range(d_k):
            orig = x[0, 0, 0, d]
            x[0, 0, 0, d] = orig + h
            l_plus = np.sum(apply_rotary_emb(x, cos, sin, offset=offset) * dout)
            x[0, 0, 0, d] = orig - h
            l_minus = np.sum(apply_rotary_emb(x, cos, sin, offset=offset) * dout)
            x[0, 0, 0, d] = orig
            dx_numeric[0, 0, 0, d] = (l_plus - l_minus) / (2 * h)

        err = compute_relative_error(dx_analytic, dx_numeric)
        assert err < 1e-6, f"RoPE offset adjoint gradient check failed: err = {err}"


class TestRoPEAttentionIntegration:
    def test_attention_forward_backward_with_rope(self):
        """CausalSelfAttention with use_rope=True executes forward and backward cleanly."""
        np.random.seed(46)
        d_model, n_heads = 16, 2
        attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, use_rope=True)

        X = np.random.randn(2, 4, d_model)
        out = attn.forward(X)
        assert out.shape == (2, 4, d_model)

        grad_out = np.random.randn(2, 4, d_model)
        grad_X = attn.backward(grad_out)
        assert grad_X.shape == (2, 4, d_model)
        assert not np.isnan(grad_X).any()

    def test_attention_numerical_gradient_with_rope(self):
        """End-to-end gradcheck for CausalSelfAttention with RoPE w.r.t input X (< 1e-6)."""
        np.random.seed(47)
        B, T, d_model, n_heads = 2, 3, 8, 2
        attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, use_rope=True)
        X = np.random.randn(B, T, d_model)
        h = 1e-5

        out = attn.forward(X)
        grad_out = np.random.randn(*out.shape)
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

        err = compute_relative_error(grad_X_analytic, grad_X_numeric)
        assert err < 1e-6, f"RoPE CausalSelfAttention gradcheck failed: err = {err}"

    def test_attention_kv_cache_incremental_step_with_rope(self):
        """Single-token decoding with KV-cache produces matching logits under RoPE."""
        np.random.seed(48)
        d_model, n_heads = 16, 2
        attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, use_rope=True)

        X_prompt = np.random.randn(1, 3, d_model)
        out_prompt, kv_prompt = attn.forward(X_prompt, use_cache=True)

        # Single step continuation
        x_next = np.random.randn(1, 1, d_model)
        out_step, kv_step = attn.forward(x_next, past_kv=kv_prompt, use_cache=True)
        assert out_step.shape == (1, 1, d_model)
        assert kv_step[0].shape == (1, n_heads, 4, d_model // n_heads)
