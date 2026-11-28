"""
Unit tests for YaRN (Yet another RoPE extensioN) & Dynamic NTK in pure NumPy.
Verifies:
1. Multi-band frequency partitioning (high, mid, low).
2. Precomputed cos/sin embedding table dimensions.
3. Attention entropy temperature scale factor stability.
4. Dynamic NTK scaling when sequence length exceeds base length.
"""

import pytest
import numpy as np
from mini_transformer.yarn import (
    YaRNConfig,
    compute_yarn_frequencies,
    precompute_yarn_freqs,
    compute_dynamic_ntk_base,
)


def test_yarn_frequency_bands():
    dim = 64
    scale = 4.0
    orig_len = 2048

    yarn_freqs, attn_scale = compute_yarn_frequencies(
        dim=dim,
        scale=scale,
        original_max_len=orig_len,
        beta_fast=32.0,
        beta_slow=1.0,
    )

    assert len(yarn_freqs) == dim // 2
    assert 0.0 < attn_scale <= 1.0

    # Base frequencies without scaling
    idx = np.arange(0, dim, 2)
    base_freqs = 1.0 / (10000.0 ** (idx / dim))

    # Highest frequency (idx 0): ratio is high -> should match base freqs closely
    assert np.isclose(yarn_freqs[0], base_freqs[0], rtol=1e-3)

    # Lowest frequency: ratio is low -> should be scaled down by ~ scale factor
    assert yarn_freqs[-1] < base_freqs[-1]


def test_yarn_precompute_tables():
    dim = 32
    max_seq_len = 4096
    cos, sin, attn_scale = precompute_yarn_freqs(dim=dim, max_seq_len=max_seq_len, scale=2.0)

    assert cos.shape == (max_seq_len, dim)
    assert sin.shape == (max_seq_len, dim)
    assert np.all(cos >= -1.0 - 1e-6) and np.all(cos <= 1.0 + 1e-6)
    assert np.all(sin >= -1.0 - 1e-6) and np.all(sin <= 1.0 + 1e-6)


def test_dynamic_ntk_scaling():
    dim = 64
    orig_len = 2048
    base = 10000.0

    # Below original max len -> unmodified
    base_short = compute_dynamic_ntk_base(dim, current_seq_len=1024, original_max_len=orig_len, rope_base=base)
    assert base_short == base

    # Beyond original max len -> expanded base theta
    base_long = compute_dynamic_ntk_base(dim, current_seq_len=8192, original_max_len=orig_len, rope_base=base)
    assert base_long > base
