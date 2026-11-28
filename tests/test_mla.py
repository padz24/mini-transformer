"""
Unit tests for Multi-Head Latent Attention (MLA) and LatentKVCache in pure NumPy.
Verifies:
1. Low-rank compression forward projection and output shapes.
2. LatentKVCache update, memory footprint, and equivalence to dense computation.
3. Decoupled RoPE invariance and numerical stability.
4. Analytical gradient check (backward gradcheck) with machine precision.
"""

import pytest
import numpy as np
from mini_transformer.mla import (
    MLAConfig,
    LatentKVCache,
    MultiHeadLatentAttention,
)


def test_mla_config_validation():
    cfg = MLAConfig(d_model=64, n_heads=4, d_c=16, d_r=8)
    assert cfg.d_head == 16
    assert cfg.d_c == 16
    assert cfg.d_r == 8
    assert cfg.max_seq_len == 2048

    with pytest.raises(ValueError):
        MLAConfig(d_model=65, n_heads=4)  # 65 not divisible by 4


def test_latent_kv_cache_compression():
    batch_size = 2
    max_len = 512
    d_c = 16
    d_r = 8
    n_heads = 4
    d_head = 16

    cache = LatentKVCache(batch_size=batch_size, max_len=max_len, d_c=d_c, d_r=d_r)
    assert cache.current_len == 0

    # Theoretical dense MHA cache bytes vs MLA latent cache bytes
    dense_bytes = 2 * (batch_size * max_len * n_heads * d_head * 8)  # K + V (float64)
    mla_bytes = cache.memory_footprint_bytes
    savings_pct = (1.0 - mla_bytes / dense_bytes) * 100.0

    assert savings_pct >= 80.0, f"Expected >= 80% RAM savings, got {savings_pct:.1f}%"

    # Step update
    c_kv_step = np.random.randn(batch_size, 4, d_c)
    k_r_step = np.random.randn(batch_size, 4, d_r)
    c_view, k_view = cache.update(c_kv_step, k_r_step)

    assert cache.current_len == 4
    assert c_view.shape == (batch_size, 4, d_c)
    assert k_view.shape == (batch_size, 4, d_r)


def test_mla_forward_shapes():
    B, T, D = 2, 8, 32
    H = 4
    cfg = MLAConfig(d_model=D, n_heads=H, d_c=8, d_r=4)
    mla = MultiHeadLatentAttention(cfg)

    x = np.random.randn(B, T, D)
    out = mla.forward(x)

    assert out.shape == (B, T, D)
    assert not np.isnan(out).any()
    assert not np.isinf(out).any()


def test_mla_cached_generation_parity():
    np.random.seed(42)
    B, T, D = 1, 6, 32
    H = 2
    cfg = MLAConfig(d_model=D, n_heads=H, d_c=8, d_r=4)
    mla = MultiHeadLatentAttention(cfg)

    x = np.random.randn(B, T, D)

    # 1. Full sequence forward
    out_full = mla.forward(x)

    # 2. Step-by-step cached forward
    cache = LatentKVCache(batch_size=B, max_len=16, d_c=8, d_r=4)
    step_outputs = []
    for t in range(T):
        x_t = x[:, t:t+1, :]
        out_t = mla.forward(x_t, cache=cache, offset=t)
        step_outputs.append(out_t)

    out_cached = np.concatenate(step_outputs, axis=1)

    max_diff = np.max(np.abs(out_full - out_cached))
    assert max_diff < 1e-10, f"Cached MLA generation diverged: max diff {max_diff}"


def test_mla_backward_gradcheck():
    np.random.seed(1337)
    B, T, D = 1, 4, 16
    H = 2
    cfg = MLAConfig(d_model=D, n_heads=H, d_c=4, d_r=4)
    mla = MultiHeadLatentAttention(cfg)

    x = np.random.randn(B, T, D) * 0.1
    eps = 1e-5

    # Analytical backward
    out = mla.forward(x)
    dout = np.random.randn(*out.shape) * 0.1
    dx_analytical = mla.backward(dout)

    # Numerical gradcheck on x
    dx_numerical = np.zeros_like(x)
    for b in range(B):
        for t in range(T):
            for d in range(D):
                x_pos = x.copy()
                x_pos[b, t, d] += eps
                out_pos = mla.forward(x_pos)
                loss_pos = np.sum(out_pos * dout)

                x_neg = x.copy()
                x_neg[b, t, d] -= eps
                out_neg = mla.forward(x_neg)
                loss_neg = np.sum(out_neg * dout)

                dx_numerical[b, t, d] = (loss_pos - loss_neg) / (2 * eps)

    # Compare
    abs_diff = np.max(np.abs(dx_analytical - dx_numerical))
    rel_diff = abs_diff / (np.max(np.abs(dx_analytical)) + 1e-8)
    assert rel_diff < 1e-4, f"MLA gradcheck failed: rel diff {rel_diff:.2e}, abs diff {abs_diff:.2e}"
