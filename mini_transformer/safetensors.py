"""
Pure-Python / NumPy SafeTensors Reader, Writer, and Weight Importer.
Implemented from scratch for mini-transformer v0.6.0 and upgraded in v0.7.0 without external safetensors or torch.

Binary Format:
  [8 bytes: uint64 little-endian header length N]
  [N bytes: UTF-8 JSON header metadata]
  [Remaining bytes: raw contiguous little-endian tensor buffers]
"""

import argparse
from contextlib import contextmanager
import json
import mmap
import os
import re
import struct
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple, Union
import numpy as np


_NUMPY_TO_SAFETENSORS = {
    np.dtype(np.float64): "F64",
    np.dtype(np.float32): "F32",
    np.dtype(np.float16): "F16",
    np.dtype(np.int64): "I64",
    np.dtype(np.uint64): "U64",
    np.dtype(np.int32): "I32",
    np.dtype(np.uint32): "U32",
    np.dtype(np.int16): "I16",
    np.dtype(np.uint16): "U16",
    np.dtype(np.int8): "I8",
    np.dtype(np.uint8): "U8",
    np.dtype(bool): "BOOL",
}

_SAFETENSORS_TO_NUMPY = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "U64": np.uint64,
    "I32": np.int32,
    "U32": np.uint32,
    "I16": np.int16,
    "U16": np.uint16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": bool,
}

_LLAMA_BLOCK_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")


def float32_to_bfloat16(arr: np.ndarray) -> np.ndarray:
    """
    Converts a float32 (or float-convertible) NumPy array to raw BF16 representation
    stored as uint16 via bit-shift truncation: (arr.view(np.uint32) >> 16).astype(np.uint16).
    """
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    return (f32.view("<u4") >> 16).astype("<u2")


def bfloat16_to_float32(u16: np.ndarray) -> np.ndarray:
    """
    Converts raw BF16 uint16 values to float32 via bit-shift expansion:
    (u16.astype(np.uint32) << 16).view(np.float32).
    """
    u16_le = np.ascontiguousarray(u16, dtype="<u2")
    return (u16_le.astype(np.uint32) << 16).view(np.float32)


def save_safetensors(
    filepath: Union[str, Path],
    tensors: Dict[str, np.ndarray],
    metadata: Optional[Dict[str, str]] = None,
    dtypes: Optional[Dict[str, str]] = None,
) -> None:
    """
    Serializes a dictionary of NumPy arrays into the binary SafeTensors format
    using a single pre-allocated contiguous buffer and unbuffered write.

    Args:
        filepath: Destination file path.
        tensors: Mapping from tensor name to NumPy array.
        metadata: Optional string-to-string dictionary stored under '__metadata__'.
        dtypes: Optional mapping overriding target SafeTensors dtype strings (e.g. {'w': 'BF16'}).
    """
    if not isinstance(tensors, dict):
        raise TypeError(f"tensors must be a dict, got {type(tensors).__name__}")

    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError(f"metadata must be a dict or None, got {type(metadata).__name__}")

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    header: Dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    prepared_tensors = []
    offset = 0

    for name, tensor in tensors.items():
        if not isinstance(name, str) or name == "__metadata__":
            raise ValueError(f"Invalid tensor name: {name!r}")

        arr = np.asarray(tensor)
        override_dtype = dtypes.get(name) if dtypes else None

        if override_dtype == "BF16" or arr.dtype.name == "bfloat16":
            dtype_str = "BF16"
            if arr.dtype.name == "bfloat16":
                u16 = arr.view(np.uint16)
                c_arr = np.ascontiguousarray(u16, dtype="<u2")
            elif arr.dtype == np.uint16:
                c_arr = (
                    arr
                    if (arr.flags.c_contiguous and arr.dtype == np.dtype("<u2"))
                    else np.ascontiguousarray(arr, dtype="<u2")
                )
            else:
                c_arr = float32_to_bfloat16(arr)
        else:
            if override_dtype is not None:
                if override_dtype not in _SAFETENSORS_TO_NUMPY:
                    raise ValueError(f"Unsupported SafeTensors dtype override: {override_dtype!r}")
                target_np_dtype = np.dtype(_SAFETENSORS_TO_NUMPY[override_dtype])
                dtype_str = override_dtype
                le_dtype = target_np_dtype.newbyteorder("<")
                arr_cast = arr.astype(le_dtype, copy=False)
                c_arr = (
                    arr_cast
                    if (arr_cast.flags.c_contiguous and arr_cast.dtype == le_dtype)
                    else np.ascontiguousarray(arr_cast, dtype=le_dtype)
                )
            else:
                np_dt = np.dtype(arr.dtype.type) if arr.dtype.isnative else np.dtype(arr.dtype.newbyteorder("="))
                if np_dt not in _NUMPY_TO_SAFETENSORS:
                    raise ValueError(f"Unsupported NumPy dtype '{arr.dtype}' for tensor '{name}'")
                dtype_str = _NUMPY_TO_SAFETENSORS[np_dt]
                le_dtype = np_dt.newbyteorder("<")
                c_arr = (
                    arr
                    if (arr.flags.c_contiguous and arr.dtype == le_dtype)
                    else np.ascontiguousarray(arr, dtype=le_dtype)
                )

        nbytes = int(c_arr.nbytes)
        begin = offset
        end = begin + nbytes
        offset = end

        header[name] = {
            "dtype": dtype_str,
            "shape": [int(dim) for dim in arr.shape],
            "data_offsets": [begin, end],
        }
        prepared_tensors.append((c_arr, begin, end))

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header_len = len(header_bytes)
    data_base = 8 + header_len
    total_bytes = data_base + offset

    out_buf = np.empty(total_bytes, dtype=np.uint8)
    out_buf[:8] = np.frombuffer(struct.pack("<Q", header_len), dtype=np.uint8)
    if header_len > 0:
        out_buf[8:data_base] = np.frombuffer(header_bytes, dtype=np.uint8)

    for c_arr, begin, end in prepared_tensors:
        if end > begin:
            out_buf[data_base + begin : data_base + end] = c_arr.ravel().view(np.uint8)

    mv = memoryview(out_buf)
    with open(path, "wb", buffering=0) as f:
        written = 0
        while written < total_bytes:
            n = f.write(mv[written:])
            if n is None or n <= 0:
                raise OSError(f"Short write while writing SafeTensors file {path}")
            written += n


def _parse_and_validate_safetensors_header(
    header_bytes: bytes,
    file_size: int,
    header_len: int,
) -> Tuple[list, Dict[str, str]]:
    """Parses and strictly validates a SafeTensors JSON header."""
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupted SafeTensors JSON header: {exc}") from exc

    if not isinstance(header, dict):
        raise ValueError("SafeTensors header must be a JSON object")

    data_start = 8 + header_len
    data_size = file_size - data_start

    metadata: Dict[str, str] = {}
    tensor_specs = []
    intervals = []

    for name, info in header.items():
        if name == "__metadata__":
            if not isinstance(info, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in info.items()
            ):
                raise ValueError("SafeTensors '__metadata__' must be a dict with string keys and string values")
            metadata = dict(info)
            continue

        if not isinstance(info, dict):
            raise ValueError(f"Invalid metadata entry for tensor '{name}'")

        for req_field in ("dtype", "shape", "data_offsets"):
            if req_field not in info:
                raise ValueError(f"Tensor '{name}' missing required field '{req_field}'")

        dtype_str = info["dtype"]
        if dtype_str != "BF16" and dtype_str not in _SAFETENSORS_TO_NUMPY:
            raise ValueError(f"Unsupported or unknown SafeTensors dtype '{dtype_str}' for tensor '{name}'")

        shape = info["shape"]
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid shape {shape!r} for tensor '{name}'")

        offsets = info["data_offsets"]
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != 2
            or type(offsets[0]) is not int
            or type(offsets[1]) is not int
        ):
            raise ValueError(f"Invalid data_offsets {offsets!r} for tensor '{name}'")

        begin, end = offsets
        if begin < 0 or end < begin or end > data_size:
            raise ValueError(
                f"Out-of-bounds data_offsets [{begin}, {end}] for tensor '{name}' "
                f"(data section size: {data_size})"
            )

        numel = 1
        for dim in shape:
            numel *= dim

        if dtype_str == "BF16":
            itemsize = 2
        else:
            np_dtype = np.dtype(_SAFETENSORS_TO_NUMPY[dtype_str])
            itemsize = np_dtype.itemsize

        expected_bytes = numel * itemsize
        actual_bytes = end - begin
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Data byte length mismatch for tensor '{name}': "
                f"offsets span {actual_bytes} bytes, expected {expected_bytes} bytes "
                f"for shape {shape} and dtype {dtype_str}"
            )

        if begin < end:
            intervals.append((begin, end))

        tensor_specs.append((name, dtype_str, shape, begin, actual_bytes))

    intervals.sort(key=lambda iv: (iv[0], iv[1]))
    prev_end = 0
    for begin, end in intervals:
        if begin < prev_end:
            raise ValueError("Overlapping or aliased data_offsets detected in safetensors file")
        prev_end = end

    return tensor_specs, metadata


def _load_safetensors_mmap(
    path: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str], Optional[mmap.mmap]]:
    if not path.is_file():
        raise FileNotFoundError(f"SafeTensors file not found: {path}")

    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Truncated or empty SafeTensors file ({file_size} bytes < 8 bytes): {path}")

    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    try:
        header_len = struct.unpack("<Q", mm[:8])[0]
        if header_len == 0 or header_len > file_size - 8:
            raise ValueError(
                f"Invalid SafeTensors header length {header_len} exceeds available file size {file_size - 8}"
            )

        header_bytes = bytes(mm[8 : 8 + header_len])
        if len(header_bytes) != header_len:
            raise ValueError(
                f"Truncated SafeTensors header: expected {header_len} bytes, got {len(header_bytes)}"
            )

        tensor_specs, metadata = _parse_and_validate_safetensors_header(
            header_bytes, file_size, header_len
        )
        data_start = 8 + header_len

        tensors: Dict[str, np.ndarray] = {}
        has_mmap_views = False

        for name, dtype_str, shape, begin, actual_bytes in tensor_specs:
            if actual_bytes == 0:
                dt = np.float32 if dtype_str == "BF16" else np.dtype(_SAFETENSORS_TO_NUMPY[dtype_str])
                arr = np.zeros(tuple(shape), dtype=dt)
                arr.setflags(write=False)
            elif dtype_str == "BF16":
                u16_view = np.frombuffer(
                    mm,
                    dtype="<u2",
                    count=actual_bytes // 2,
                    offset=data_start + begin,
                )
                arr = bfloat16_to_float32(u16_view).reshape(tuple(shape))
                arr.setflags(write=False)
            else:
                np_dtype = np.dtype(_SAFETENSORS_TO_NUMPY[dtype_str])
                le_dtype = np_dtype.newbyteorder("<")
                arr = np.frombuffer(
                    mm,
                    dtype=le_dtype,
                    count=actual_bytes // np_dtype.itemsize,
                    offset=data_start + begin,
                ).reshape(tuple(shape))
                has_mmap_views = True

            tensors[name] = arr

        if not has_mmap_views:
            mm.close()
            return tensors, metadata, None
        return tensors, metadata, mm
    except Exception:
        mm.close()
        raise


def load_safetensors(
    filepath: Union[str, Path],
    return_metadata: bool = False,
    mmap: bool = False,
) -> Union[Dict[str, np.ndarray], Tuple[Dict[str, np.ndarray], Dict[str, str]]]:
    """
    Loads tensors from a binary SafeTensors file using pure Python and NumPy.

    Args:
        filepath: Source .safetensors file path.
        return_metadata: If True, returns (tensors, metadata) tuple.
        mmap: If True, maps the file read-only via mmap and returns zero-copy
              read-only NumPy views for standard dtypes. When False (default),
              returns writeable NumPy array copies.

    Returns:
        Dictionary mapping tensor names to NumPy arrays (or tuple with metadata).

    Raises:
        FileNotFoundError: If filepath does not exist.
        ValueError: If file is empty, truncated, corrupted, has out-of-bounds offsets,
                    or specifies an unknown/unsupported dtype.
    """
    path = Path(filepath)
    if mmap:
        tensors, metadata, _mm = _load_safetensors_mmap(path)
        if return_metadata:
            return tensors, metadata
        return tensors

    if not path.is_file():
        raise FileNotFoundError(f"SafeTensors file not found: {path}")

    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Truncated or empty SafeTensors file ({file_size} bytes < 8 bytes): {path}")

    with open(path, "rb") as f:
        len_bytes = f.read(8)
        if len(len_bytes) < 8:
            raise ValueError(f"Failed to read 8-byte SafeTensors header length from {path}")
        header_len = struct.unpack("<Q", len_bytes)[0]

        if header_len == 0 or header_len > file_size - 8:
            raise ValueError(
                f"Invalid SafeTensors header length {header_len} exceeds available file size {file_size - 8}"
            )

        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated SafeTensors header: expected {header_len} bytes, got {len(header_bytes)}")

        tensor_specs, metadata = _parse_and_validate_safetensors_header(
            header_bytes, file_size, header_len
        )
        data_start = 8 + header_len
        tensors: Dict[str, np.ndarray] = {}

        for name, dtype_str, shape, begin, actual_bytes in tensor_specs:
            if actual_bytes == 0:
                if dtype_str == "BF16":
                    arr = np.zeros(tuple(shape), dtype=np.float32)
                else:
                    arr = np.zeros(tuple(shape), dtype=np.dtype(_SAFETENSORS_TO_NUMPY[dtype_str]))
            else:
                f.seek(data_start + begin)
                raw = f.read(actual_bytes)
                if len(raw) != actual_bytes:
                    raise ValueError(
                        f"Unexpected EOF while reading tensor '{name}': expected {actual_bytes} bytes, got {len(raw)}"
                    )
                if dtype_str == "BF16":
                    u16 = np.frombuffer(raw, dtype="<u2")
                    arr = bfloat16_to_float32(u16).reshape(tuple(shape))
                else:
                    np_dtype = np.dtype(_SAFETENSORS_TO_NUMPY[dtype_str])
                    le_dtype = np_dtype.newbyteorder("<")
                    arr = np.frombuffer(raw, dtype=le_dtype).reshape(tuple(shape)).astype(np_dtype, copy=True)

            tensors[name] = arr

    if return_metadata:
        return tensors, metadata
    return tensors


class _MmapSafeTensors(dict):
    """Dictionary of zero-copy memory-mapped SafeTensors views with explicit close()."""

    def __init__(
        self,
        tensors: Dict[str, np.ndarray],
        metadata: Dict[str, str],
        mm: Optional[mmap.mmap],
    ):
        super().__init__(tensors)
        self.metadata = metadata
        self._mm = mm
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        self.clear()
        mm = self._mm
        if mm is None or getattr(mm, "closed", True):
            self._closed = True
            return
        try:
            mm.close()
            self._closed = True
        except BufferError:
            # An external view pointer outlived the context block; mm.__del__ will
            # unmap and close the descriptor once those views are released.
            self._closed = False


@contextmanager
def open_safetensors(
    filepath: Union[str, Path],
    return_metadata: bool = False,
) -> Iterator[Union[_MmapSafeTensors, Tuple[_MmapSafeTensors, Dict[str, str]]]]:
    """
    Context manager opening a SafeTensors file with zero-copy mmap read-only views
    and deterministic cleanup on exit.
    """
    tensors, metadata, mm = _load_safetensors_mmap(Path(filepath))
    st = _MmapSafeTensors(tensors, metadata, mm)
    tensors.clear()
    del tensors
    try:
        if return_metadata:
            yield st, metadata
        else:
            yield st
    finally:
        st.close()


def save_quantized_safetensors(
    filepath: Union[str, Path],
    tensors: Dict[str, np.ndarray],
    bits: int = 4,
    group_size: int = 32,
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """
    Quantizes 2D non-empty weight tensors (INT8 or packed INT4) and saves them
    alongside non-2D tensors in standard SafeTensors format with quantization metadata.
    """
    if not isinstance(tensors, dict):
        raise TypeError(f"tensors must be a dict, got {type(tensors).__name__}")
    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError(f"metadata must be a dict or None, got {type(metadata).__name__}")
    if isinstance(bits, bool) or not isinstance(bits, (int, np.integer)) or int(bits) not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits!r}")
    if isinstance(group_size, bool) or not isinstance(group_size, (int, np.integer)) or int(group_size) < 1:
        raise ValueError(f"group_size must be a positive integer, got {group_size!r}")

    bits_int = int(bits)
    gs_int = int(group_size)

    from mini_transformer.quantization import quantize_weights, quantize_weights_int4

    reserved_keys = set()
    for name, tensor in tensors.items():
        if not isinstance(name, str) or name == "__metadata__":
            raise ValueError(f"Invalid tensor name: {name!r}")
        arr = np.asarray(tensor)
        if arr.ndim == 2 and arr.size > 0:
            reserved_keys.add(f"{name}.qweight")
            reserved_keys.add(f"{name}.scales")

    for name in tensors:
        if name in reserved_keys:
            raise ValueError(f"Tensor name '{name}' collides with reserved quantized key")

    out_tensors: Dict[str, np.ndarray] = {}
    quant_specs: Dict[str, Dict[str, Any]] = {}

    for name, tensor in tensors.items():
        arr = np.asarray(tensor)
        if arr.ndim == 2 and arr.size > 0:
            w_f32 = arr.astype(np.float32, copy=False)
            if bits_int == 8:
                q_arr, scales = quantize_weights(w_f32)
            else:
                q_arr, scales, _ = quantize_weights_int4(w_f32, group_size=gs_int)

            q_key = f"{name}.qweight"
            s_key = f"{name}.scales"
            out_tensors[q_key] = q_arr
            out_tensors[s_key] = scales
            quant_specs[name] = {
                "bits": bits_int,
                "group_size": gs_int,
                "shape": [int(d) for d in arr.shape],
                "q_key": q_key,
                "s_key": s_key,
            }
        else:
            out_tensors[name] = arr

    merged_meta: Dict[str, str] = {}
    if metadata is not None:
        merged_meta.update({str(k): str(v) for k, v in metadata.items()})
    merged_meta["__quant_format__"] = "mini_transformer_quantized_v1"
    merged_meta["__quant_bits__"] = str(bits_int)
    merged_meta["__quant_group_size__"] = str(gs_int)
    merged_meta["__quant_tensors__"] = json.dumps(quant_specs, separators=(",", ":"))

    save_safetensors(filepath, out_tensors, metadata=merged_meta)


def load_quantized_safetensors(
    filepath: Union[str, Path],
    dequantize: bool = True,
    mmap: bool = False,
    return_metadata: bool = False,
) -> Union[Dict[str, np.ndarray], Tuple[Dict[str, np.ndarray], Dict[str, str]]]:
    """
    Loads a quantized SafeTensors file, optionally dequantizing packed INT4/INT8 weights
    back to float32 or returning raw quantized tensors (with optional zero-copy mmap).
    """
    raw_tensors, meta = load_safetensors(filepath, return_metadata=True, mmap=mmap)
    if not dequantize:
        if return_metadata:
            return raw_tensors, meta
        return raw_tensors

    from mini_transformer.quantization import dequantize_weights, dequantize_weights_int4

    out: Dict[str, np.ndarray] = {}
    consumed = set()

    if "__quant_tensors__" in meta:
        try:
            quant_specs = json.loads(meta["__quant_tensors__"])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted '__quant_tensors__' metadata: {exc}") from exc
        if not isinstance(quant_specs, dict):
            raise ValueError("SafeTensors '__quant_tensors__' metadata must decode to a JSON object")

        default_gs = int(meta.get("__quant_group_size__", 32))
        for orig_name, spec in quant_specs.items():
            if not isinstance(spec, dict):
                raise ValueError(f"Invalid quantization spec for '{orig_name}'")
            q_key = spec.get("q_key", f"{orig_name}.qweight")
            s_key = spec.get("s_key", f"{orig_name}.scales")
            if q_key not in raw_tensors or s_key not in raw_tensors:
                raise ValueError(f"Missing quantized tensor pair ({q_key!r}, {s_key!r}) for '{orig_name}'")
            bits_val = int(spec.get("bits", meta.get("__quant_bits__", 8)))
            if bits_val == 8:
                out[orig_name] = dequantize_weights(raw_tensors[q_key], raw_tensors[s_key])
            elif bits_val == 4:
                if "shape" not in spec:
                    raise ValueError(f"Missing original 'shape' for INT4 quantized tensor '{orig_name}'")
                gs_val = int(spec.get("group_size", default_gs))
                out[orig_name] = dequantize_weights_int4(
                    raw_tensors[q_key],
                    raw_tensors[s_key],
                    tuple(spec["shape"]),
                    group_size=gs_val,
                )
            else:
                raise ValueError(f"Unsupported quantized bit-width {bits_val} for '{orig_name}'")
            consumed.add(q_key)
            consumed.add(s_key)

        for k, v in raw_tensors.items():
            if k not in consumed:
                out[k] = v
    else:
        default_gs = int(meta.get("__quant_group_size__", 32))
        for k in list(raw_tensors.keys()):
            if k.endswith(".qweight"):
                prefix = k[: -len(".qweight")]
                s_key = f"{prefix}.scales"
                if s_key not in raw_tensors:
                    raise ValueError(f"Missing scales tensor '{s_key}' for '{k}'")
                q_arr = raw_tensors[k]
                s_arr = raw_tensors[s_key]
                if q_arr.dtype == np.int8:
                    out[prefix] = dequantize_weights(q_arr, s_arr)
                elif q_arr.dtype == np.uint8:
                    rows, packed_cols = q_arr.shape
                    inferred_shape = (rows, packed_cols * 2)
                    out[prefix] = dequantize_weights_int4(q_arr, s_arr, inferred_shape, group_size=default_gs)
                else:
                    raise ValueError(f"Unsupported qweight dtype {q_arr.dtype} for '{k}'")
                consumed.add(k)
                consumed.add(s_key)

        for k, v in raw_tensors.items():
            if k not in consumed:
                out[k] = v

    if return_metadata:
        return out, meta
    return out


def _map_open_model_key(key: str) -> Tuple[str, bool]:
    """
    Maps a SafeTensors parameter key to mini-transformer's parameter naming convention
    and indicates whether the tensor is a PyTorch-style (d_out, d_in) linear weight
    requiring transposition to (d_in, d_out).

    Returns:
        (mapped_name, is_pytorch_linear_candidate)
    """
    # Native mini-transformer keys (already in (d_in, d_out) orientation)
    clean_key = key[6:] if key.startswith("param_") else key
    if clean_key.endswith((".W", ".w", ".b", ".gamma", ".beta", "_W", "_w", "_b")):
        return clean_key, False

    # HuggingFace Llama / SmolLM style mapping
    if clean_key == "model.embed_tokens.weight" or clean_key == "transformer.wte.weight":
        return "tok_emb.W", False
    if clean_key == "transformer.wpe.weight":
        return "pos_emb.W", False
    if clean_key == "model.norm.weight" or clean_key == "transformer.ln_f.weight":
        return "ln_f.gamma", False
    if clean_key == "model.norm.bias" or clean_key == "transformer.ln_f.bias":
        return "ln_f.beta", False
    if clean_key == "lm_head.weight":
        return "lm_head.W", True

    m = _LLAMA_BLOCK_RE.match(clean_key)
    if m:
        layer_idx, sub = m.group(1), m.group(2)
        llama_block_map = {
            "input_layernorm.weight": (f"blocks.{layer_idx}.ln1.gamma", False),
            "input_layernorm.bias": (f"blocks.{layer_idx}.ln1.beta", False),
            "post_attention_layernorm.weight": (f"blocks.{layer_idx}.ln2.gamma", False),
            "post_attention_layernorm.bias": (f"blocks.{layer_idx}.ln2.beta", False),
            "self_attn.q_proj.weight": (f"blocks.{layer_idx}.attn.q_proj.W", True),
            "self_attn.k_proj.weight": (f"blocks.{layer_idx}.attn.k_proj.W", True),
            "self_attn.v_proj.weight": (f"blocks.{layer_idx}.attn.v_proj.W", True),
            "self_attn.o_proj.weight": (f"blocks.{layer_idx}.attn.out_proj.W", True),
            "self_attn.q_proj.bias": (f"blocks.{layer_idx}.attn.q_proj.b", False),
            "self_attn.k_proj.bias": (f"blocks.{layer_idx}.attn.k_proj.b", False),
            "self_attn.v_proj.bias": (f"blocks.{layer_idx}.attn.v_proj.b", False),
            "self_attn.o_proj.bias": (f"blocks.{layer_idx}.attn.out_proj.b", False),
            "mlp.gate_proj.weight": (f"blocks.{layer_idx}.ffn.w_gate.W", True),
            "mlp.up_proj.weight": (f"blocks.{layer_idx}.ffn.w_up.W", True),
            "mlp.down_proj.weight": (f"blocks.{layer_idx}.ffn.w_down.W", True),
            "mlp.fc1.weight": (f"blocks.{layer_idx}.ffn.fc1_W", True),
            "mlp.fc2.weight": (f"blocks.{layer_idx}.ffn.fc2_W", True),
            "mlp.fc1.bias": (f"blocks.{layer_idx}.ffn.fc1_b", False),
            "mlp.fc2.bias": (f"blocks.{layer_idx}.ffn.fc2_b", False),
        }
        if sub in llama_block_map:
            return llama_block_map[sub]

    # Generic PyTorch / SafeTensors key
    lower_k = clean_key.lower()
    is_emb_or_norm = any(
        tok in lower_k
        for tok in ("embed", "emb", "wte", "wpe", "norm", "ln1", "ln2", "ln_f", "layernorm", "rmsnorm")
    )
    is_bias = lower_k.endswith(".bias") or lower_k == "bias"
    is_linear_weight = (not is_emb_or_norm) and (not is_bias) and (
        "weight" in lower_k or "linear" in lower_k or "proj" in lower_k
    )
    return clean_key, is_linear_weight


def _infer_model_config(mapped_tensors: Dict[str, np.ndarray], user_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Infers MiniTransformer configuration metadata from mapped tensors and user overrides."""
    cfg: Dict[str, Any] = {}
    if user_config:
        cfg.update(user_config)

    if "tok_emb.W" in mapped_tensors:
        vocab_size, d_model = mapped_tensors["tok_emb.W"].shape
        cfg.setdefault("vocab_size", int(vocab_size))
        cfg.setdefault("d_model", int(d_model))
    elif "lm_head.W" in mapped_tensors:
        d_model, vocab_size = mapped_tensors["lm_head.W"].shape
        cfg.setdefault("vocab_size", int(vocab_size))
        cfg.setdefault("d_model", int(d_model))

    if "pos_emb.W" in mapped_tensors:
        cfg.setdefault("block_size", int(mapped_tensors["pos_emb.W"].shape[0]))
        cfg.setdefault("use_rope", False)
    elif "tok_emb.W" in mapped_tensors:
        cfg.setdefault("use_rope", True)

    block_indices = set()
    for k in mapped_tensors:
        if k.startswith("blocks."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                block_indices.add(int(parts[1]))
    if block_indices:
        cfg.setdefault("n_layer", max(block_indices) + 1)

    if "blocks.0.ffn.w_gate.W" in mapped_tensors:
        cfg.setdefault("activation", "swiglu")
        cfg.setdefault("d_ff", int(mapped_tensors["blocks.0.ffn.w_gate.W"].shape[1]))
    elif "blocks.0.ffn.fc1_W" in mapped_tensors:
        cfg.setdefault("activation", "relu")
        cfg.setdefault("d_ff", int(mapped_tensors["blocks.0.ffn.fc1_W"].shape[1]))
    elif "blocks.0.ffn.fc1.W" in mapped_tensors:
        cfg.setdefault("activation", "relu")
        cfg.setdefault("d_ff", int(mapped_tensors["blocks.0.ffn.fc1.W"].shape[1]))

    if "blocks.0.ln1.gamma" in mapped_tensors and "blocks.0.ln1.beta" not in mapped_tensors:
        cfg.setdefault("norm_type", "rmsnorm")
    elif "blocks.0.ln1.beta" in mapped_tensors:
        cfg.setdefault("norm_type", "layernorm")

    if "tok_emb.W" in mapped_tensors and "lm_head.W" not in mapped_tensors:
        cfg.setdefault("tie_weights", True)

    # Ensure required defaults exist
    d_model = int(cfg.get("d_model", 64))
    cfg.setdefault("vocab_size", 32)
    cfg.setdefault("d_model", d_model)
    cfg.setdefault("block_size", 256)
    cfg.setdefault("n_layer", 1)
    if "n_head" not in cfg:
        use_rope_flag = bool(cfg.get("use_rope", False))
        for cand in (8, 4, 2, 1):
            if d_model % cand == 0 and (not use_rope_flag or (d_model // cand) % 2 == 0):
                cfg["n_head"] = cand
                break
        else:
            cfg["n_head"] = 1
    if "n_kv_heads" not in cfg and "n_kv_head" not in cfg:
        if "blocks.0.attn.k_proj.W" in mapped_tensors:
            k_w = mapped_tensors["blocks.0.attn.k_proj.W"]
            if k_w.ndim == 2:
                n_head = int(cfg["n_head"])
                head_dim = d_model // n_head
                k_out_dim = int(k_w.shape[1])
                if head_dim > 0 and k_out_dim % head_dim == 0:
                    n_kv_heads = k_out_dim // head_dim
                    if n_kv_heads >= 1 and n_head % n_kv_heads == 0:
                        cfg["n_kv_heads"] = int(n_kv_heads)
    cfg.setdefault("n_kv_heads", cfg["n_head"])
    cfg.setdefault("activation", "relu")
    cfg.setdefault("norm_type", "layernorm")
    cfg.setdefault("use_rope", False)
    cfg.setdefault("tie_weights", False)
    cfg.setdefault("dropout", 0.0)
    cfg.setdefault("window_size", None)
    cfg.setdefault("version", "0.6.0")
    return cfg


def convert_safetensors_to_npz(
    safetensors_path: Union[str, Path],
    npz_path: Union[str, Path],
    config: Optional[Dict[str, Any]] = None,
    tokenizer_meta: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Converts open-model SafeTensors weights into native mini-transformer .npz format.

    PyTorch/HuggingFace 2D linear weights stored as (d_out, d_in) are automatically
    transposed to mini-transformer's (d_in, d_out) layout, while embedding, norm,
    1D bias, and already-native '.W' weights are preserved without transposition.
    """
    tensors, _st_meta = load_safetensors(safetensors_path, return_metadata=True)

    mapped_tensors: Dict[str, np.ndarray] = {}
    npz_dict: Dict[str, Any] = {}

    for orig_key, arr in tensors.items():
        mapped_name, should_transpose_2d = _map_open_model_key(orig_key)
        out_arr = np.asarray(arr)
        if should_transpose_2d and out_arr.ndim == 2:
            out_arr = out_arr.T.copy()

        mapped_tensors[mapped_name] = out_arr
        npz_dict[f"param_{mapped_name}"] = out_arr

    final_config = _infer_model_config(mapped_tensors, config)
    npz_dict["__config__"] = np.array(json.dumps(final_config))

    tok_meta = tokenizer_meta
    if tok_meta is None and config and "__tokenizer_meta__" in config:
        tok_meta = config["__tokenizer_meta__"]
    if tok_meta is not None:
        npz_dict["__tokenizer_meta__"] = np.array(json.dumps(tok_meta))

    out_path = Path(npz_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        np.savez(f, **npz_dict)


def _parse_cli_config(config_arg: Optional[str]) -> Optional[Dict[str, Any]]:
    """Parses --config from a JSON file path or inline JSON object string."""
    if config_arg is None:
        return None
    candidate = Path(config_arg)
    if candidate.is_file():
        raw = candidate.read_text(encoding="utf-8")
    else:
        raw = config_arg
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--config must decode to a JSON object")
    return parsed


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for converting a .safetensors checkpoint to mini-transformer .npz."""
    parser = argparse.ArgumentParser(
        description="Convert open-model SafeTensors weights into native mini-transformer .npz format."
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Path to input .safetensors file.",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Path to output .npz file.",
    )
    parser.add_argument(
        "--config",
        "-c",
        default=None,
        help="Optional JSON file path or JSON string overriding inferred model config.",
    )
    args = parser.parse_args(argv)

    config_override = _parse_cli_config(args.config)
    convert_safetensors_to_npz(args.input, args.output, config=config_override)
    print(f"Converted '{args.input}' -> '{args.output}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
