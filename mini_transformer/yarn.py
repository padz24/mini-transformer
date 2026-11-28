"""
YaRN (Yet another RoPE extensioN) & Dynamic NTK Long-Context Extension in Pure NumPy.
Implementation of non-linear frequency interpolation for expanding Transformer context windows:
1. Multi-band frequency partitioning: High (no-interpolation), Low (linear), Mid (ramp blending).
2. Attention entropy temperature scaling to prevent attention concentration collapse at 32k+ tokens.
3. Dynamic NTK (Neural Tangent Kernel) scale calculation.
4. Seamless integration with RoPE and attention modules.
"""

from dataclasses import dataclass
from typing import Tuple, Optional
import math
import numpy as np


@dataclass
class YaRNConfig:
    """Hyperparameters for YaRN long-context extension."""
    scale: float = 4.0               # Context extension factor (e.g. 4x expands 2k to 8k, 16x expands 2k to 32k)
    original_max_len: int = 2048     # Pre-trained base context length
    beta_fast: float = 32.0          # Upper bound parameter alpha for high-frequency preservation
    beta_slow: float = 1.0           # Lower bound parameter beta for low-frequency linear scaling
    mscale: float = 1.0              # Magnitude scale factor
    rope_base: float = 10000.0       # Base theta for RoPE
    extrapolation_factor: float = 1.0


def compute_yarn_frequencies(
    dim: int,
    scale: float = 4.0,
    original_max_len: int = 2048,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    rope_base: float = 10000.0,
) -> Tuple[np.ndarray, float]:
    """
    Computes non-linear YaRN frequencies and temperature-adjusted attention scale factor.
    Returns:
        yarn_freqs: (dim // 2,) inverted rotary frequencies.
        attn_scale: scalar multiplier for attention logits to maintain entropy stability.
    """
    half_dim = dim // 2
    idx = np.arange(0, dim, 2, dtype=np.float64)
    # Base inverse frequency: 1 / (base ^ (2i / dim))
    base_inv_freq = 1.0 / (rope_base ** (idx / dim))

    # Base wavelength: lambda = 2 * pi / freq = 2 * pi * (base ^ (2i / dim))
    wavelengths = 2.0 * math.pi / base_inv_freq

    # Wavelength ratio relative to original sequence limit: r = original_max_len / lambda
    r = original_max_len / wavelengths

    # YaRN non-linear ramp blending weights:
    # If r > beta_fast: wavelength is short (high frequency) -> preserve exact local angles (w = 0)
    # If r < beta_slow: wavelength is long (low frequency) -> full linear interpolation by scale (w = 1)
    # If in-between: linear ramp transition
    ramp = (beta_fast - r) / np.maximum(beta_fast - beta_slow, 1e-6)
    weights = np.clip(ramp, 0.0, 1.0)

    # Blend inverse frequency: (1 - w) * base + w * (base / scale)
    yarn_inv_freq = (1.0 - weights) * base_inv_freq + weights * (base_inv_freq / scale)

    # Attention entropy temperature correction:
    # At length L = scale * L_orig, attention dot-product entropy increases by ~ 0.1 * ln(scale).
    # Temperature t = 0.1 * ln(scale) + 1.0; attention scale = sqrt(1 / t).
    t = 0.1 * math.log(max(scale, 1.0)) + 1.0
    attn_scale = float(math.sqrt(1.0 / t))

    return yarn_inv_freq, attn_scale


def precompute_yarn_freqs(
    dim: int,
    max_seq_len: int,
    scale: float = 4.0,
    original_max_len: int = 2048,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    rope_base: float = 10000.0,
    dtype: np.dtype = np.float64,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Precomputes YaRN cos and sin embedding tables up to max_seq_len.
    Returns:
        cos: (max_seq_len, dim)
        sin: (max_seq_len, dim)
        attn_scale: float correction factor for attention scores
    """
    inv_freq, attn_scale = compute_yarn_frequencies(
        dim=dim,
        scale=scale,
        original_max_len=original_max_len,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        rope_base=rope_base,
    )

    t = np.arange(max_seq_len, dtype=np.float64)
    # Outer product: (max_seq_len, dim // 2)
    freqs = np.outer(t, inv_freq)
    # Duplicate for full dim: (max_seq_len, dim)
    emb = np.concatenate([freqs, freqs], axis=-1)

    cos = np.cos(emb).astype(dtype)
    sin = np.sin(emb).astype(dtype)
    return cos, sin, attn_scale


def compute_dynamic_ntk_base(
    dim: int,
    current_seq_len: int,
    original_max_len: int = 2048,
    scale: float = 4.0,
    rope_base: float = 10000.0,
) -> float:
    """
    Computes Dynamic Neural Tangent Kernel (NTK) adjusted base theta.
    Dynamically scales rope_base when current_seq_len exceeds original_max_len.
    """
    if current_seq_len <= original_max_len:
        return float(rope_base)

    # Dynamic scaling factor alpha
    alpha = (scale * current_seq_len / original_max_len) - (scale - 1.0)
    exponent = dim / (dim - 2.0)
    new_base = rope_base * (alpha ** exponent)
    return float(new_base)
