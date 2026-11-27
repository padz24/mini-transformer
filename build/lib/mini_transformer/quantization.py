"""
Post-Training Weight Quantization implemented in pure NumPy.
Introduced in v0.5.0 (Milestone 2) and extended in v0.7.0 (Milestone M2):
- Per-row symmetric INT8 quantization: w_int8 = clip(round(W / s), -127, 127)
- Group-wise symmetric INT4 quantization with nibble packing into uint8
- Scaling factors: s = max |W| / Q_max (with zero protection s = 1.0)
- Fast vectorized dequantization to float32
- QuantizedLinear layer and quantize_model() utility for low-memory CPU inference
"""

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import numpy as np

from mini_transformer.layers import Linear, Module, TiedLinear


def quantize_weights(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quantizes a 2D weight matrix from floating-point to symmetric INT8 using per-row scaling.

    Args:
        w: 2D numpy array of floating-point weights, shape (rows, cols).

    Returns:
        Tuple of (w_int8, scales):
            - w_int8: np.ndarray of dtype np.int8, shape (rows, cols), clamped to [-127, 127].
            - scales: np.ndarray of dtype np.float32, shape (rows,), per-row scaling factors.

    Raises:
        ValueError: If w is not a 2D matrix.
    """
    w_arr = np.asarray(w)
    if w_arr.ndim != 2:
        raise ValueError(
            f"quantize_weights requires a 2D matrix, but got shape {w_arr.shape} (ndim={w_arr.ndim})"
        )

    # Per-row maximum absolute value: shape (rows,)
    max_vals = np.max(np.abs(w_arr), axis=1)

    # Per-row symmetric scaling factor: max / 127.0
    scales = max_vals / 127.0

    # Handle zero-scale row: set scale = 1.0 to avoid division by zero
    scales = np.where(scales == 0.0, 1.0, scales).astype(np.float32)

    # Scale, round to nearest integer, and clamp to symmetric range [-127, 127]
    w_scaled = w_arr / scales[:, None]
    w_int8 = np.clip(np.round(w_scaled), -127, 127).astype(np.int8)

    return w_int8, scales


def dequantize_weights(w_int8: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """
    Dequantizes a symmetric INT8 weight matrix back to float32 using per-row scaling factors.

    Args:
        w_int8: 2D numpy array of integer weights, shape (rows, cols).
        scales: 1D or 2D numpy array of scaling factors, shape (rows,) or (rows, 1).

    Returns:
        np.ndarray of dtype np.float32, shape (rows, cols).

    Raises:
        ValueError: If scales dimension does not match rows of w_int8 or w_int8 is not 2D.
    """
    w_arr = np.asarray(w_int8)
    if w_arr.ndim != 2:
        raise ValueError(f"dequantize_weights requires 2D weight matrix, got shape {w_arr.shape}")

    scales_arr = np.asarray(scales, dtype=np.float32)
    if scales_arr.ndim == 1:
        if scales_arr.shape[0] != w_arr.shape[0]:
            raise ValueError(
                f"scales length ({scales_arr.shape[0]}) does not match rows ({w_arr.shape[0]})"
            )
        scales_mat = scales_arr[:, None]
    elif scales_arr.ndim == 2:
        if scales_arr.shape[0] != w_arr.shape[0] or scales_arr.shape[1] != 1:
            raise ValueError(
                f"2D scales must have shape ({w_arr.shape[0]}, 1), got {scales_arr.shape}"
            )
        scales_mat = scales_arr
    else:
        raise ValueError(f"scales must be 1D or 2D, got shape {scales_arr.shape}")

    return np.multiply(w_arr, scales_mat, dtype=np.float32)


def _validate_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 1:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _shape_to_2d(shape: Tuple[int, ...]) -> Tuple[int, int]:
    if len(shape) == 0:
        return 1, 1
    if len(shape) == 1:
        return 1, shape[0]
    rows = 1
    for dim in shape[:-1]:
        rows *= dim
    return rows, shape[-1]


def quantize_weights_int4(
    w: np.ndarray,
    group_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
    """
    Quantizes an arbitrary-dimensional tensor to symmetric INT4 using group-wise
    scaling along the last axis and 2-nibbles-per-byte packing into uint8.

    Symmetric INT4 range is [-7, 7], stored with +8 offset in [1, 15] (0 -> 8).
    Even column indices occupy the low nibble (bits 0..3), odd column indices
    occupy the high nibble (bits 4..7).

    Args:
        w: Input NumPy array (1D, 2D, ND, or 0D scalar).
        group_size: Number of elements per quantization group along the last axis.

    Returns:
        Tuple of (packed_uint8, scales_f32, orig_shape):
            - packed_uint8: np.uint8 array of shape (rows, (cols + 1) // 2) (or (rows, 0) if cols == 0)
            - scales_f32: np.float32 array of shape (rows, ceil(cols / group_size)) (or (rows, 0) if cols == 0)
            - orig_shape: Original shape tuple of w.
    """
    gs = _validate_positive_int(group_size, "group_size")
    w_arr = np.asarray(w, dtype=np.float32)
    orig_shape = tuple(int(d) for d in w_arr.shape)
    rows, cols = _shape_to_2d(orig_shape)

    if cols == 0:
        return (
            np.zeros((rows, 0), dtype=np.uint8),
            np.zeros((rows, 0), dtype=np.float32),
            orig_shape,
        )

    n_groups = (cols + gs - 1) // gs
    packed_cols = (cols + 1) // 2

    if rows == 0:
        return (
            np.zeros((0, packed_cols), dtype=np.uint8),
            np.zeros((0, n_groups), dtype=np.float32),
            orig_shape,
        )

    w_2d = w_arr.reshape(rows, cols)
    padded_cols = n_groups * gs
    if padded_cols != cols:
        w_padded = np.zeros((rows, padded_cols), dtype=np.float32)
        w_padded[:, :cols] = w_2d
    else:
        w_padded = w_2d

    w_grouped = w_padded.reshape(rows, n_groups, gs)
    max_vals = np.max(np.abs(w_grouped), axis=2)
    raw_scales = (max_vals / 7.0).astype(np.float32)
    scales = np.where(raw_scales == 0.0, np.float32(1.0), raw_scales).astype(np.float32, copy=False)

    q_grouped = np.clip(np.round(w_grouped / scales[:, :, None]), -7, 7).astype(np.int8)
    q = q_grouped.reshape(rows, padded_cols)[:, :cols]

    u = (q + 8).astype(np.uint8)
    if cols % 2 == 1:
        u_padded = np.empty((rows, cols + 1), dtype=np.uint8)
        u_padded[:, :cols] = u
        u_padded[:, cols] = 8
    else:
        u_padded = u

    packed = ((u_padded[:, 0::2] & 0x0F) | ((u_padded[:, 1::2] & 0x0F) << 4)).astype(np.uint8, copy=False)
    return packed, scales, orig_shape


def dequantize_weights_int4(
    packed: np.ndarray,
    scales: np.ndarray,
    orig_shape: Sequence[int],
    group_size: int = 32,
) -> np.ndarray:
    """
    Dequantizes nibble-packed symmetric INT4 weights back to float32.

    Args:
        packed: Packed uint8 array from quantize_weights_int4.
        scales: Float32 group scales from quantize_weights_int4.
        orig_shape: Target original shape of the tensor.
        group_size: Group size used during quantization.

    Returns:
        np.ndarray of dtype np.float32 with shape orig_shape.
    """
    gs = _validate_positive_int(group_size, "group_size")
    if not isinstance(orig_shape, (tuple, list)):
        raise ValueError(f"orig_shape must be a tuple or list of ints, got {type(orig_shape).__name__}")
    shape: List[int] = []
    for d in orig_shape:
        if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or int(d) < 0:
            raise ValueError(f"Invalid dimension {d!r} in orig_shape {orig_shape!r}")
        shape.append(int(d))
    shape_tuple = tuple(shape)
    rows, cols = _shape_to_2d(shape_tuple)

    n_groups = (cols + gs - 1) // gs if cols > 0 else 0
    packed_cols = (cols + 1) // 2 if cols > 0 else 0

    packed_arr = np.asarray(packed, dtype=np.uint8)
    scales_arr = np.asarray(scales, dtype=np.float32)

    if packed_arr.shape != (rows, packed_cols):
        raise ValueError(
            f"packed shape {packed_arr.shape} does not match expected {(rows, packed_cols)} for orig_shape {shape_tuple}"
        )
    if scales_arr.shape != (rows, n_groups):
        raise ValueError(
            f"scales shape {scales_arr.shape} does not match expected {(rows, n_groups)} for orig_shape {shape_tuple} and group_size {gs}"
        )

    if rows == 0 or cols == 0:
        return np.zeros(shape_tuple, dtype=np.float32)

    q_even = (packed_arr & 0x0F).astype(np.int8) - 8
    q_odd = ((packed_arr >> 4) & 0x0F).astype(np.int8) - 8

    q = np.empty((rows, packed_cols * 2), dtype=np.float32)
    q[:, 0::2] = q_even
    q[:, 1::2] = q_odd
    if cols < packed_cols * 2:
        q = q[:, :cols]

    col_scales = np.repeat(scales_arr, gs, axis=1)
    if cols < col_scales.shape[1]:
        col_scales = col_scales[:, :cols]

    w_rec = np.multiply(q, col_scales, dtype=np.float32)
    return w_rec.reshape(shape_tuple)


class QuantizedLinear(Module):
    """
    Memory-efficient Linear layer storing only quantized weights (INT8 or packed INT4),
    scales, and optional float32 bias. Weights are dequantized on-the-fly during forward()
    and backward() without storing persistent FP32/FP64 weight matrices.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        bits: int = 8,
        group_size: int = 32,
        bias: bool = True,
        dtype: Any = np.float32,
    ):
        super().__init__()
        self.d_in = _validate_positive_int(d_in, "d_in")
        self.d_out = _validate_positive_int(d_out, "d_out")
        if isinstance(bits, bool) or not isinstance(bits, (int, np.integer)) or int(bits) not in (4, 8):
            raise ValueError(f"bits must be 4 or 8, got {bits!r}")
        self.bits = int(bits)
        self.group_size = _validate_positive_int(group_size, "group_size")
        self.has_bias = bool(bias)
        self.dtype = np.dtype(dtype)

        if self.bits == 8:
            self.params["W_q"] = np.zeros((self.d_in, self.d_out), dtype=np.int8)
            self.params["scales"] = np.ones((self.d_in,), dtype=np.float32)
        else:
            packed_cols = (self.d_out + 1) // 2
            n_groups = (self.d_out + self.group_size - 1) // self.group_size
            self.params["W_q"] = np.full((self.d_in, packed_cols), 0x88, dtype=np.uint8)
            self.params["scales"] = np.ones((self.d_in, n_groups), dtype=np.float32)

        if self.has_bias:
            self.params["b"] = np.zeros((self.d_out,), dtype=np.float32)

        self.grads = {}

    @property
    def W_q(self) -> np.ndarray:
        return self.params["W_q"]

    @property
    def scales(self) -> np.ndarray:
        return self.params["scales"]

    @property
    def b(self) -> Optional[np.ndarray]:
        return self.params.get("b")

    @classmethod
    def from_linear(
        cls,
        linear: Linear,
        bits: int = 8,
        group_size: int = 32,
    ) -> "QuantizedLinear":
        if isinstance(linear, TiedLinear):
            raise ValueError("Cannot convert TiedLinear to QuantizedLinear; skip tied weights.")
        if not isinstance(linear, Linear):
            raise TypeError(f"from_linear expects a Linear instance, got {type(linear).__name__}")
        if "W" not in linear.params:
            raise ValueError("Linear layer is missing 'W' parameter.")

        w = linear.params["W"]
        if w.shape != (linear.d_in, linear.d_out):
            raise ValueError(
                f"Expected Linear weight shape {(linear.d_in, linear.d_out)}, got {w.shape}"
            )

        has_bias = bool(getattr(linear, "has_bias", False) and "b" in linear.params)
        ql = cls(
            d_in=linear.d_in,
            d_out=linear.d_out,
            bits=bits,
            group_size=group_size,
            bias=has_bias,
        )
        if ql.bits == 8:
            w_q, scales = quantize_weights(w)
        else:
            w_q, scales, _ = quantize_weights_int4(w, group_size=ql.group_size)

        ql.params["W_q"] = w_q
        ql.params["scales"] = scales
        if has_bias:
            ql.params["b"] = np.asarray(linear.params["b"], dtype=np.float32).copy()
        return ql

    def dequantize(self) -> np.ndarray:
        if self.bits == 8:
            return dequantize_weights(self.params["W_q"], self.params["scales"])
        return dequantize_weights_int4(
            self.params["W_q"],
            self.params["scales"],
            (self.d_in, self.d_out),
            group_size=self.group_size,
        )

    def forward(self, X: np.ndarray) -> np.ndarray:
        W_f32 = self.dequantize()
        X_f32 = np.asarray(X, dtype=np.float32)
        out = np.matmul(X_f32, W_f32)
        if self.has_bias:
            out = out + self.params["b"]
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        W_f32 = self.dequantize()
        grad_f32 = np.asarray(grad_out, dtype=np.float32)
        return np.matmul(grad_f32, W_f32.T)

    def memory_bytes(self) -> int:
        total = int(self.params["W_q"].nbytes) + int(self.params["scales"].nbytes)
        if self.has_bias and "b" in self.params:
            total += int(self.params["b"].nbytes)
        return total


def _clear_stale_parent_aliases(parent: Any, old_linear: Linear) -> None:
    """Removes cached alias references (e.g. SwiGLU.params/grads) to replaced Linear buffers."""
    old_refs: List[Any] = []
    if hasattr(old_linear, "params") and isinstance(old_linear.params, dict):
        for v in old_linear.params.values():
            old_refs.append(v)
    if hasattr(old_linear, "grads") and isinstance(old_linear.grads, dict):
        for v in old_linear.grads.values():
            old_refs.append(v)
    if not old_refs:
        return

    old_ids = {id(ref) for ref in old_refs}
    for container_name in ("params", "grads"):
        container = getattr(parent, container_name, None)
        if type(container) is dict:
            stale_keys = [k for k, v in container.items() if id(v) in old_ids]
            for k in stale_keys:
                del container[k]


def _linear_memory_bytes(linear: Linear) -> int:
    total = int(linear.params["W"].nbytes)
    if getattr(linear, "has_bias", False) and "b" in linear.params:
        total += int(linear.params["b"].nbytes)
    return total


def quantize_model(
    model: Any,
    bits: int = 8,
    group_size: int = 32,
    target_modules: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Replaces eligible Linear layers in a model in-place with QuantizedLinear layers.
    Skips TiedLinear (e.g. when tie_weights=True) and already-quantized layers.

    Args:
        model: MiniTransformer or Module hierarchy.
        bits: Quantization bit-width (4 or 8).
        group_size: Group size for 4-bit quantization.
        target_modules: Optional list/set of module names (e.g. ['q_proj', 'v_proj'])
                        or dotted paths (e.g. 'blocks.0.attn.q_proj') to quantize.
                        If None, quantizes all non-tied Linear layers.

    Returns:
        Summary dictionary containing quantization statistics.
    """
    if isinstance(bits, bool) or not isinstance(bits, (int, np.integer)) or int(bits) not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits!r}")
    bits_int = int(bits)
    gs = _validate_positive_int(group_size, "group_size")
    target_set: Optional[Set[str]] = set(target_modules) if target_modules is not None else None

    layer_names: List[str] = []
    skipped_layers: List[str] = []
    original_bytes = 0
    quantized_bytes = 0
    visited_containers: Set[int] = set()

    def _matches(leaf_name: str, full_name: str) -> bool:
        if target_set is None:
            return True
        return leaf_name in target_set or full_name in target_set

    def _visit_module(container: Any, prefix: str) -> None:
        nonlocal original_bytes, quantized_bytes
        cid = id(container)
        if cid in visited_containers:
            return
        visited_containers.add(cid)

        attrs = getattr(container, "__dict__", None)
        if not isinstance(attrs, dict):
            return

        for attr_name, child in list(attrs.items()):
            if attr_name.startswith("_") or attr_name in ("params", "grads", "cache"):
                continue

            full_name = f"{prefix}.{attr_name}" if prefix else attr_name

            if isinstance(child, TiedLinear) or (
                attr_name == "lm_head" and getattr(model, "tie_weights", False)
            ):
                skipped_layers.append(full_name)
                continue

            if isinstance(child, QuantizedLinear):
                skipped_layers.append(full_name)
                continue

            if isinstance(child, Linear):
                if _matches(attr_name, full_name):
                    orig_b = _linear_memory_bytes(child)
                    ql = QuantizedLinear.from_linear(child, bits=bits_int, group_size=gs)
                    setattr(container, attr_name, ql)
                    _clear_stale_parent_aliases(container, child)
                    layer_names.append(full_name)
                    original_bytes += orig_b
                    quantized_bytes += ql.memory_bytes()
                else:
                    skipped_layers.append(full_name)
                continue

            if isinstance(child, Module):
                _visit_module(child, full_name)
            elif isinstance(child, (list, tuple)):
                for idx, item in enumerate(child):
                    if isinstance(item, Module):
                        _visit_module(item, f"{full_name}.{idx}")
            elif isinstance(child, dict):
                for k, item in child.items():
                    if isinstance(item, Module):
                        _visit_module(item, f"{full_name}.{k}")

    _visit_module(model, "")

    compression_ratio = float(original_bytes) / float(quantized_bytes) if quantized_bytes > 0 else 1.0
    summary: Dict[str, Any] = {
        "bits": bits_int,
        "group_size": gs,
        "quantized_layers": len(layer_names),
        "layer_names": layer_names,
        "skipped_layers": skipped_layers,
        "original_bytes": int(original_bytes),
        "quantized_bytes": int(quantized_bytes),
        "compression_ratio": compression_ratio,
    }
    model.quantization_summary = summary
    model.is_quantized = True
    return summary
