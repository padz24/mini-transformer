"""
SmoothQuant and FP8 (E4M3 / E5M2) Emulation in pure NumPy.
Fulfills v0.8.0 Roadmap Specification (Bagian 3: Runtime, Kuantisasi & Ekosistem Produksi).

Features:
- SmoothQuant: Migrates activation outlier difficulty to weights via per-channel scaling s_j.
- Pure NumPy Bit-Exact FP8 Emulation:
    - E4M3: 1 sign bit, 4 exponent bits, 3 mantissa bits (bias=7, max normal=448.0).
    - E5M2: 1 sign bit, 5 exponent bits, 2 mantissa bits (bias=15, max normal=57344.0).
- SmoothQuantLinear: Low-memory, low-latency quantized inference layer executing W8A8 operations.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from mini_transformer.layers import Linear, Module


def generate_fp8_tables(fmt: str = "e4m3") -> np.ndarray:
    """
    Generates all valid unique real numbers representable in the specified FP8 format.
    
    Args:
        fmt: "e4m3" (OCP FP8 E4M3) or "e5m2" (IEEE FP8 E5M2).
        
    Returns:
        Sorted 1D np.ndarray of unique representable float64 values.
    """
    fmt = fmt.lower()
    values = set()

    if fmt == "e4m3":
        # 1 sign bit, 4 exp bits, 3 mantissa bits
        bias = 7
        for sign in (1.0, -1.0):
            for exp in range(16):
                for mant in range(8):
                    if exp == 0:
                        # Subnormal: (-1)^s * 2^(1 - bias) * (mant / 8)
                        val = sign * (2.0 ** (1 - bias)) * (mant / 8.0)
                        values.add(val)
                    elif exp == 15 and mant == 7:
                        # NaN in E4M3 OCP standard
                        continue
                    else:
                        # Normal: (-1)^s * 2^(exp - bias) * (1 + mant / 8)
                        val = sign * (2.0 ** (exp - bias)) * (1.0 + mant / 8.0)
                        values.add(val)
    elif fmt == "e5m2":
        # 1 sign bit, 5 exp bits, 2 mantissa bits
        bias = 15
        for sign in (1.0, -1.0):
            for exp in range(32):
                for mant in range(4):
                    if exp == 0:
                        # Subnormal: (-1)^s * 2^(1 - bias) * (mant / 4)
                        val = sign * (2.0 ** (1 - bias)) * (mant / 4.0)
                        values.add(val)
                    elif exp == 31:
                        # Inf / NaN
                        continue
                    else:
                        # Normal: (-1)^s * 2^(exp - bias) * (1 + mant / 4)
                        val = sign * (2.0 ** (exp - bias)) * (1.0 + mant / 4.0)
                        values.add(val)
    else:
        raise ValueError(f"Unsupported FP8 format: {fmt}. Must be 'e4m3' or 'e5m2'.")

    arr = np.array(sorted(values), dtype=np.float64)
    return arr


_FP8_E4M3_TABLE = generate_fp8_tables("e4m3")
_FP8_E5M2_TABLE = generate_fp8_tables("e5m2")
_FP8_E4M3_BOUNDARIES = (_FP8_E4M3_TABLE[:-1] + _FP8_E4M3_TABLE[1:]) / 2.0
_FP8_E5M2_BOUNDARIES = (_FP8_E5M2_TABLE[:-1] + _FP8_E5M2_TABLE[1:]) / 2.0


def quantize_fp8(x: np.ndarray, fmt: str = "e4m3") -> np.ndarray:
    """
    Vectorized bit-exact FP8 quantization via nearest-representable-value mapping.
    
    Args:
        x: Input numpy array of arbitrary shape and floating-point dtype.
        fmt: "e4m3" or "e5m2".
        
    Returns:
        np.ndarray of same shape as x with values snapped to exact FP8 representable levels.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    orig_shape = x_arr.shape
    flat_x = x_arr.ravel()

    if fmt.lower() == "e4m3":
        table = _FP8_E4M3_TABLE
        boundaries = _FP8_E4M3_BOUNDARIES
    elif fmt.lower() == "e5m2":
        table = _FP8_E5M2_TABLE
        boundaries = _FP8_E5M2_BOUNDARIES
    else:
        raise ValueError(f"Unknown FP8 format {fmt}")

    # Binary search for nearest boundary
    indices = np.searchsorted(boundaries, flat_x)
    quantized_flat = table[indices]
    return quantized_flat.reshape(orig_shape).astype(np.float32)


def compute_smoothquant_factors(
    act_matrix: np.ndarray,
    weight_matrix: np.ndarray,
    alpha: float = 0.5,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Computes per-channel migration factors s_j for SmoothQuant:
        s_j = (max(|X_j|)^alpha) / (max(|W_j|)^(1 - alpha))
    
    Args:
        act_matrix: Calibration activations, shape (..., d_in)
        weight_matrix: Weights, shape (d_in, d_out)
        alpha: Migration strength in [0, 1]. alpha=0.5 migrates difficulty equally.
        eps: Epsilon to prevent division by zero.
        
    Returns:
        Per-channel scaling vector s of shape (d_in,).
    """
    X_2d = act_matrix.reshape(-1, weight_matrix.shape[0])
    # Max activation per input channel: (d_in,)
    max_act = np.max(np.abs(X_2d), axis=0)
    # Max weight per input channel: (d_in,)
    max_w = np.max(np.abs(weight_matrix), axis=1)

    max_act = np.maximum(max_act, eps)
    max_w = np.maximum(max_w, eps)

    # s_j = max_act^alpha / max_w^(1 - alpha)
    s = (max_act ** alpha) / (max_w ** (1.0 - alpha))
    s = np.maximum(s, eps).astype(np.float32)
    return s


class SmoothQuantLinear(Linear):
    """
    SmoothQuant Linear layer with per-channel migration and FP8 (W8A8) inference.
    Executes:
        Y = (quant_fp8(X / s) @ quant_fp8(diag(s) @ W)) + b
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        bias: bool = True,
        quant_format: str = "e4m3",
        dtype: Any = np.float32,
    ):
        super().__init__(d_in, d_out, bias=bias)
        self.quant_format = quant_format.lower()
        self.dtype = dtype
        self.scales: Optional[np.ndarray] = None  # (d_in,)
        self.smoothed_W: Optional[np.ndarray] = None  # (d_in, d_out)
        self.quantized_W: Optional[np.ndarray] = None  # (d_in, d_out)

    @classmethod
    def from_linear(
        cls,
        linear: Linear,
        calibration_X: Optional[np.ndarray] = None,
        alpha: float = 0.5,
        quant_format: str = "e4m3",
    ) -> "SmoothQuantLinear":
        """Instantiates SmoothQuantLinear from Linear and calibrates scaling factors."""
        sq_layer = cls(
            d_in=linear.d_in,
            d_out=linear.d_out,
            bias=linear.has_bias,
            quant_format=quant_format,
            dtype=linear.dtype if hasattr(linear, "dtype") else np.float32,
        )
        sq_layer.params["W"] = linear.params["W"].copy()
        if linear.has_bias:
            sq_layer.params["b"] = linear.params["b"].copy()

        if calibration_X is not None:
            sq_layer.calibrate(calibration_X, alpha=alpha)
        else:
            # Default scaling = 1.0
            sq_layer.scales = np.ones(linear.d_in, dtype=np.float32)
            sq_layer.smoothed_W = sq_layer.params["W"].copy()
            sq_layer.quantized_W = quantize_fp8(sq_layer.smoothed_W, fmt=quant_format)

        return sq_layer

    def calibrate(self, calibration_X: np.ndarray, alpha: float = 0.5) -> None:
        """Calibrates SmoothQuant per-channel scales and prepares quantized weights."""
        s = compute_smoothquant_factors(calibration_X, self.params["W"], alpha=alpha)
        self.scales = s
        # Smoothed weights: W_smooth = diag(s) @ W
        self.smoothed_W = self.params["W"] * s[:, None]
        # Quantize smoothed weights to FP8
        self.quantized_W = quantize_fp8(self.smoothed_W, fmt=self.quant_format)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass with SmoothQuant scaling and FP8 quantization.
        """
        if self.scales is None or self.quantized_W is None:
            # Fall back to standard linear forward if not calibrated
            return super().forward(X)

        orig_shape = X.shape
        X_2d = X.reshape(-1, self.d_in)

        # 1. Scale activations: X_scaled = X / s
        X_scaled = X_2d / self.scales[None, :]

        # 2. Quantize activations to FP8
        X_quant = quantize_fp8(X_scaled, fmt=self.quant_format)

        # 3. W8A8 Matrix multiplication
        out_2d = np.matmul(X_quant, self.quantized_W)

        if self.has_bias:
            out_2d = out_2d + self.params["b"]

        out_shape = list(orig_shape[:-1]) + [self.d_out]
        return out_2d.reshape(out_shape).astype(np.float32)
