"""
Pure-NumPy GGUF v3 Binary Reader, Writer, and MiniTransformer Converter.
Implemented from scratch using only Python stdlib and NumPy (zero external gguf/torch).

GGUF v3 Binary Layout:
  Header:
    - magic:             4 bytes (b"GGUF")
    - version:           uint32 LE (3)
    - tensor_count:      uint64 LE
    - metadata_kv_count: uint64 LE
  Metadata KV pairs:
    - key:               string (uint64 len + UTF-8 bytes)
    - value_type:        uint32 LE (GGUFValueType)
    - value:             typed payload (arrays: uint32 elem_type + uint64 count + items)
  Tensor Info descriptors:
    - name:              string (uint64 len + UTF-8 bytes)
    - n_dims:            uint32 LE
    - dimensions:        n_dims * uint64 LE (reversed NumPy shape: [dim_{-1}, ..., dim_0])
    - type:              uint32 LE (GGMLType)
    - offset:            uint64 LE (relative to aligned data_start)
  Padding to alignment boundary (default 32 bytes, or metadata["general.alignment"])
  Tensor Data section (each tensor aligned to `alignment` bytes)
"""

from enum import IntEnum
import inspect
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np


GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
GGML_BLOCK_SIZE = 32


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q8_0 = 8


_SCALAR_STRUCT = {
    GGUFValueType.UINT8: struct.Struct("<B"),
    GGUFValueType.INT8: struct.Struct("<b"),
    GGUFValueType.UINT16: struct.Struct("<H"),
    GGUFValueType.INT16: struct.Struct("<h"),
    GGUFValueType.UINT32: struct.Struct("<I"),
    GGUFValueType.INT32: struct.Struct("<i"),
    GGUFValueType.FLOAT32: struct.Struct("<f"),
    GGUFValueType.BOOL: struct.Struct("<?"),
    GGUFValueType.UINT64: struct.Struct("<Q"),
    GGUFValueType.INT64: struct.Struct("<q"),
    GGUFValueType.FLOAT64: struct.Struct("<d"),
}

_Q8_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
_Q4_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])

_STR_TO_GGML_TYPE = {
    "F32": GGMLType.F32,
    "F16": GGMLType.F16,
    "Q4_0": GGMLType.Q4_0,
    "Q8_0": GGMLType.Q8_0,
}


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _validate_alignment(alignment: Any) -> int:
    if isinstance(alignment, bool) or not isinstance(alignment, (int, np.integer)):
        raise ValueError(f"Invalid GGUF alignment (must be int): {alignment!r}")
    align = int(alignment)
    if align < 1 or (align & (align - 1)) != 0:
        raise ValueError(f"GGUF alignment must be a positive power of 2, got {align}")
    return align


def _parse_ggml_type(qtype: Union[str, GGMLType, int]) -> GGMLType:
    if isinstance(qtype, GGMLType):
        return qtype
    if isinstance(qtype, str):
        key = qtype.strip().upper()
        if key not in _STR_TO_GGML_TYPE:
            raise ValueError(f"Unsupported GGUF quant_type: {qtype!r}")
        return _STR_TO_GGML_TYPE[key]
    if isinstance(qtype, (int, np.integer)) and not isinstance(qtype, bool):
        try:
            gt = GGMLType(int(qtype))
        except ValueError as exc:
            raise ValueError(f"Unsupported GGUF GGMLType id: {qtype!r}") from exc
        return gt
    raise ValueError(f"Invalid GGUF quant_type: {qtype!r}")


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    numel = flat.size
    if numel == 0:
        return b""
    n_blocks = (numel + GGML_BLOCK_SIZE - 1) // GGML_BLOCK_SIZE
    padded_len = n_blocks * GGML_BLOCK_SIZE
    if padded_len != numel:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[:numel] = flat
    else:
        padded = flat

    blocks = padded.reshape(n_blocks, GGML_BLOCK_SIZE)
    amax = np.max(np.abs(blocks), axis=1)
    d_f16 = (amax / 127.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    safe_d = np.where(d_f32 == 0.0, np.float32(1.0), d_f32)[:, None]
    qs = np.where(
        d_f32[:, None] == 0.0,
        0,
        np.clip(np.round(blocks / safe_d), -127, 127),
    ).astype(np.int8)

    out = np.empty(n_blocks, dtype=_Q8_0_DTYPE)
    out["d"] = d_f16
    out["qs"] = qs
    return out.tobytes()


def _dequantize_q8_0(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    numel = 1
    for dim in shape:
        numel *= dim
    if numel == 0:
        return np.zeros(shape, dtype=np.float32)

    n_blocks = (numel + GGML_BLOCK_SIZE - 1) // GGML_BLOCK_SIZE
    expected = n_blocks * _Q8_0_DTYPE.itemsize
    if len(raw) != expected:
        raise ValueError(f"Q8_0 byte length mismatch: expected {expected}, got {len(raw)}")

    blocks = np.frombuffer(raw, dtype=_Q8_0_DTYPE, count=n_blocks)
    d_f32 = blocks["d"].astype(np.float32)
    qs_f32 = blocks["qs"].astype(np.float32)
    vals = (qs_f32 * d_f32[:, None]).reshape(-1)[:numel]
    return vals.reshape(shape).copy()


def _quantize_q4_0(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    numel = flat.size
    if numel == 0:
        return b""
    n_blocks = (numel + GGML_BLOCK_SIZE - 1) // GGML_BLOCK_SIZE
    padded_len = n_blocks * GGML_BLOCK_SIZE
    if padded_len != numel:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[:numel] = flat
    else:
        padded = flat

    blocks = padded.reshape(n_blocks, GGML_BLOCK_SIZE)
    amax = np.max(np.abs(blocks), axis=1)
    d_f16 = (amax / 7.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    safe_d = np.where(d_f32 == 0.0, np.float32(1.0), d_f32)[:, None]
    q = np.where(
        d_f32[:, None] == 0.0,
        0,
        np.clip(np.round(blocks / safe_d), -7, 7),
    ).astype(np.int8)
    u = (q + 8).astype(np.uint8)
    qs = ((u[:, :16] & 0x0F) | ((u[:, 16:] & 0x0F) << 4)).astype(np.uint8)

    out = np.empty(n_blocks, dtype=_Q4_0_DTYPE)
    out["d"] = d_f16
    out["qs"] = qs
    return out.tobytes()


def _dequantize_q4_0(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    numel = 1
    for dim in shape:
        numel *= dim
    if numel == 0:
        return np.zeros(shape, dtype=np.float32)

    n_blocks = (numel + GGML_BLOCK_SIZE - 1) // GGML_BLOCK_SIZE
    expected = n_blocks * _Q4_0_DTYPE.itemsize
    if len(raw) != expected:
        raise ValueError(f"Q4_0 byte length mismatch: expected {expected}, got {len(raw)}")

    blocks = np.frombuffer(raw, dtype=_Q4_0_DTYPE, count=n_blocks)
    d_f32 = blocks["d"].astype(np.float32)
    qs = blocks["qs"]
    q_lo = (qs & 0x0F).astype(np.int8) - 8
    q_hi = ((qs >> 4) & 0x0F).astype(np.int8) - 8
    q = np.concatenate([q_lo, q_hi], axis=1).astype(np.float32)
    vals = (q * d_f32[:, None]).reshape(-1)[:numel]
    return vals.reshape(shape).copy()


def _expected_tensor_bytes(shape: Tuple[int, ...], ggml_type: GGMLType) -> int:
    numel = 1
    for dim in shape:
        numel *= dim
    if ggml_type == GGMLType.F32:
        return numel * 4
    if ggml_type == GGMLType.F16:
        return numel * 2
    if ggml_type == GGMLType.Q8_0:
        if numel == 0:
            return 0
        return ((numel + GGML_BLOCK_SIZE - 1) // GGML_BLOCK_SIZE) * _Q8_0_DTYPE.itemsize
    if ggml_type == GGMLType.Q4_0:
        if numel == 0:
            return 0
        return ((numel + GGML_BLOCK_SIZE - 1) // GGML_BLOCK_SIZE) * _Q4_0_DTYPE.itemsize
    raise ValueError(f"Unsupported GGMLType: {ggml_type!r}")


def _encode_gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _infer_kv_value_type(val: Any, key: Optional[str] = None) -> GGUFValueType:
    if isinstance(val, (bool, np.bool_)):
        return GGUFValueType.BOOL
    if isinstance(val, np.uint8):
        return GGUFValueType.UINT8
    if isinstance(val, np.int8):
        return GGUFValueType.INT8
    if isinstance(val, np.uint16):
        return GGUFValueType.UINT16
    if isinstance(val, np.int16):
        return GGUFValueType.INT16
    if isinstance(val, np.uint32):
        return GGUFValueType.UINT32
    if isinstance(val, np.int32):
        return GGUFValueType.INT32
    if isinstance(val, np.uint64):
        return GGUFValueType.UINT64
    if isinstance(val, np.int64):
        return GGUFValueType.INT64
    if isinstance(val, np.float32):
        return GGUFValueType.FLOAT32
    if isinstance(val, np.float64):
        return GGUFValueType.FLOAT64
    if isinstance(val, int):
        if key == "general.alignment" and 0 <= val <= 0xFFFFFFFF:
            return GGUFValueType.UINT32
        if -(2**31) <= val < 2**31:
            return GGUFValueType.INT32
        if 0 <= val <= 0xFFFFFFFF:
            return GGUFValueType.UINT32
        if -(2**63) <= val < 2**63:
            return GGUFValueType.INT64
        if 0 <= val <= 0xFFFFFFFFFFFFFFFF:
            return GGUFValueType.UINT64
        raise ValueError(f"Integer metadata value out of 64-bit range: {val}")
    if isinstance(val, float):
        return GGUFValueType.FLOAT64
    if isinstance(val, str):
        return GGUFValueType.STRING
    if isinstance(val, (list, tuple, np.ndarray)):
        return GGUFValueType.ARRAY
    raise ValueError(f"Unsupported GGUF metadata value type: {type(val).__name__}")


def _infer_array_elem_type(items: Sequence[Any]) -> GGUFValueType:
    if len(items) == 0:
        return GGUFValueType.INT32
    types = [_infer_kv_value_type(item) for item in items]
    first = types[0]
    if all(t == first for t in types):
        return first
    if all(t in (GGUFValueType.UINT8, GGUFValueType.INT8, GGUFValueType.UINT16, GGUFValueType.INT16,
                 GGUFValueType.UINT32, GGUFValueType.INT32, GGUFValueType.UINT64, GGUFValueType.INT64)
           for t in types):
        if any(int(x) < 0 for x in items):
            return GGUFValueType.INT64
        if any(int(x) > 0x7FFFFFFFFFFFFFFF for x in items):
            return GGUFValueType.UINT64
        return GGUFValueType.INT64
    if all(t in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64, GGUFValueType.INT32, GGUFValueType.INT64)
           for t in types):
        return GGUFValueType.FLOAT64
    raise ValueError(f"Homogeneous element types required for GGUF array, got {types}")


def _encode_kv_payload(val: Any, vtype: GGUFValueType, buf: bytearray) -> None:
    if vtype == GGUFValueType.STRING:
        buf.extend(_encode_gguf_string(str(val)))
        return
    if vtype == GGUFValueType.BOOL:
        buf.extend(_SCALAR_STRUCT[vtype].pack(bool(val)))
        return
    if vtype in _SCALAR_STRUCT:
        if vtype in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64):
            buf.extend(_SCALAR_STRUCT[vtype].pack(float(val)))
        else:
            buf.extend(_SCALAR_STRUCT[vtype].pack(int(val)))
        return
    if vtype == GGUFValueType.ARRAY:
        seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
        elem_type = _infer_array_elem_type(seq)
        buf.extend(struct.pack("<IQ", int(elem_type), len(seq)))
        for item in seq:
            _encode_kv_payload(item, elem_type, buf)
        return
    raise ValueError(f"Unsupported GGUFValueType: {vtype!r}")


class _GGUFStreamReader:
    def __init__(self, f: Any, file_size: int):
        self.f = f
        self.file_size = file_size
        self.pos = 0

    @property
    def remaining(self) -> int:
        return self.file_size - self.pos

    def read_exact(self, n: int, context: str = "data") -> bytes:
        if n < 0 or n > self.remaining:
            raise ValueError(
                f"Truncated GGUF {context}: requested {n} bytes at offset {self.pos}, "
                f"only {self.remaining} bytes remaining"
            )
        if n == 0:
            return b""
        data = self.f.read(n)
        if len(data) != n:
            raise ValueError(
                f"Unexpected EOF reading GGUF {context}: expected {n} bytes, got {len(data)}"
            )
        self.pos += n
        return data

    def read_struct(self, st: struct.Struct, context: str) -> Tuple[Any, ...]:
        return st.unpack(self.read_exact(st.size, context))

    def read_str(self, context: str = "string") -> str:
        (length,) = self.read_struct(_SCALAR_STRUCT[GGUFValueType.UINT64], f"{context} length")
        if length > self.remaining:
            raise ValueError(
                f"Invalid GGUF {context} length {length} exceeds remaining {self.remaining} bytes"
            )
        raw = self.read_exact(length, context)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid UTF-8 in GGUF {context}: {exc}") from exc

    def read_kv_value(self, vtype_id: int) -> Any:
        try:
            vtype = GGUFValueType(vtype_id)
        except ValueError as exc:
            raise ValueError(f"Unknown GGUF metadata value type id: {vtype_id}") from exc

        if vtype == GGUFValueType.STRING:
            return self.read_str("metadata string")
        if vtype == GGUFValueType.BOOL:
            (val,) = self.read_struct(_SCALAR_STRUCT[vtype], "metadata bool")
            return bool(val)
        if vtype in _SCALAR_STRUCT:
            (val,) = self.read_struct(_SCALAR_STRUCT[vtype], f"metadata {vtype.name}")
            return val
        if vtype == GGUFValueType.ARRAY:
            elem_type_id, count = self.read_struct(struct.Struct("<IQ"), "metadata array header")
            if elem_type_id == GGUFValueType.ARRAY:
                min_item_bytes = 12
            elif elem_type_id == GGUFValueType.STRING:
                min_item_bytes = 8
            elif elem_type_id in _SCALAR_STRUCT:
                min_item_bytes = _SCALAR_STRUCT[GGUFValueType(elem_type_id)].size
            else:
                raise ValueError(f"Unknown GGUF array element type id: {elem_type_id}")
            if count * min_item_bytes > self.remaining:
                raise ValueError(
                    f"Corrupt GGUF array count {count} exceeds remaining {self.remaining} bytes"
                )
            return [self.read_kv_value(elem_type_id) for _ in range(count)]
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype!r}")


def save_gguf(
    filepath: Union[str, Path],
    tensors: Dict[str, np.ndarray],
    metadata: Optional[Dict[str, Any]] = None,
    quant_type: Optional[Union[str, GGMLType, Dict[str, Union[str, GGMLType]]]] = None,
) -> str:
    """
    Serializes a dictionary of NumPy tensors and typed metadata into GGUF v3 format.

    Args:
        filepath: Destination .gguf file path.
        tensors: Mapping from tensor name to NumPy array.
        metadata: Optional typed metadata dict (supports uint/int/float/bool/str/list).
        quant_type: None (preserve F16/F32), string ('F32', 'F16', 'Q8_0', 'Q4_0'),
                    or per-tensor mapping dict.

    Returns:
        String path of the written GGUF file.
    """
    if not isinstance(tensors, dict):
        raise TypeError(f"tensors must be a dict, got {type(tensors).__name__}")
    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError(f"metadata must be a dict or None, got {type(metadata).__name__}")

    meta_dict: Dict[str, Any] = dict(metadata) if metadata is not None else {}
    alignment = _validate_alignment(meta_dict.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
    meta_dict.setdefault("general.alignment", alignment)

    for k in meta_dict:
        if not isinstance(k, str):
            raise ValueError(f"Metadata keys must be strings, got {k!r}")

    encoded_tensors: List[Tuple[str, Tuple[int, ...], GGMLType, bytes, int]] = []
    data_offset = 0

    for name, tensor in tensors.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"Tensor name must be a non-empty string, got {name!r}")
        arr = np.asarray(tensor)

        if isinstance(quant_type, dict):
            default_qt = "F16" if arr.dtype == np.float16 else "F32"
            qt = _parse_ggml_type(quant_type.get(name, default_qt))
        elif quant_type is not None:
            qt = _parse_ggml_type(quant_type)
        else:
            qt = GGMLType.F16 if arr.dtype == np.float16 else GGMLType.F32

        if qt == GGMLType.F32:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif qt == GGMLType.F16:
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif qt == GGMLType.Q8_0:
            raw = _quantize_q8_0(arr)
        elif qt == GGMLType.Q4_0:
            raw = _quantize_q4_0(arr)
        else:
            raise ValueError(f"Unsupported GGMLType: {qt!r}")

        aligned_off = _align_up(data_offset, alignment)
        encoded_tensors.append((name, tuple(int(d) for d in arr.shape), qt, raw, aligned_off))
        data_offset = aligned_off + len(raw)

    total_data_bytes = _align_up(data_offset, alignment) if encoded_tensors else 0

    header_buf = bytearray()
    header_buf.extend(GGUF_MAGIC)
    header_buf.extend(struct.pack("<IQQ", GGUF_VERSION, len(encoded_tensors), len(meta_dict)))

    for key, val in meta_dict.items():
        header_buf.extend(_encode_gguf_string(key))
        vtype = _infer_kv_value_type(val, key=key)
        header_buf.extend(struct.pack("<I", int(vtype)))
        _encode_kv_payload(val, vtype, header_buf)

    for name, shape, qt, _raw, aligned_off in encoded_tensors:
        header_buf.extend(_encode_gguf_string(name))
        dims = list(reversed(shape))
        header_buf.extend(struct.pack("<I", len(dims)))
        if dims:
            header_buf.extend(struct.pack(f"<{len(dims)}Q", *dims))
        header_buf.extend(struct.pack("<IQ", int(qt), aligned_off))

    data_start = _align_up(len(header_buf), alignment)
    total_file_bytes = data_start + total_data_bytes

    out_buf = np.zeros(total_file_bytes, dtype=np.uint8)
    out_buf[: len(header_buf)] = np.frombuffer(header_buf, dtype=np.uint8)

    for _name, _shape, _qt, raw, aligned_off in encoded_tensors:
        if raw:
            start = data_start + aligned_off
            end = start + len(raw)
            out_buf[start:end] = np.frombuffer(raw, dtype=np.uint8)

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    mv = memoryview(out_buf)
    with open(path, "wb", buffering=0) as f:
        written = 0
        while written < total_file_bytes:
            n = f.write(mv[written:])
            if n is None or n <= 0:
                raise OSError(f"Short write while writing GGUF file {path}")
            written += n

    return str(path)


def load_gguf(
    filepath: Union[str, Path],
    return_metadata: bool = False,
    dequantize: bool = True,
) -> Union[Dict[str, np.ndarray], Tuple[Dict[str, np.ndarray], Dict[str, Any]]]:
    """
    Loads and strictly validates a GGUF v3 binary file.

    Args:
        filepath: Path to .gguf file.
        return_metadata: If True, returns (tensors, metadata).
        dequantize: If True, dequantizes Q8_0/Q4_0 tensors to float32.
                    If False, returns raw uint8 block bytes for quantized tensors.

    Returns:
        tensors dict (or (tensors, metadata) tuple).
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")

    file_size = path.stat().st_size
    if file_size < 24:
        raise ValueError(f"Truncated GGUF file ({file_size} bytes < 24-byte header): {path}")

    with open(path, "rb") as f:
        reader = _GGUFStreamReader(f, file_size)
        magic = reader.read_exact(4, "magic")
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r}, expected {GGUF_MAGIC!r}")

        version, tensor_count, metadata_kv_count = reader.read_struct(
            struct.Struct("<IQQ"), "header"
        )
        if version != GGUF_VERSION:
            raise ValueError(f"Unsupported GGUF version {version}, only version {GGUF_VERSION} is supported")

        if metadata_kv_count * 12 > reader.remaining:
            raise ValueError(
                f"Corrupt GGUF metadata_kv_count {metadata_kv_count} exceeds file bounds ({reader.remaining} bytes)"
            )
        if tensor_count * 16 > reader.remaining:
            raise ValueError(
                f"Corrupt GGUF tensor_count {tensor_count} exceeds file bounds ({reader.remaining} bytes)"
            )

        metadata: Dict[str, Any] = {}
        for _ in range(metadata_kv_count):
            key = reader.read_str("metadata key")
            (vtype_id,) = reader.read_struct(_SCALAR_STRUCT[GGUFValueType.UINT32], "metadata value type")
            metadata[key] = reader.read_kv_value(vtype_id)

        alignment = _validate_alignment(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))

        tensor_specs: List[Tuple[str, Tuple[int, ...], GGMLType, int, int]] = []
        seen_names = set()
        for _ in range(tensor_count):
            name = reader.read_str("tensor name")
            if name in seen_names:
                raise ValueError(f"Duplicate tensor name in GGUF: {name!r}")
            seen_names.add(name)

            (n_dims,) = reader.read_struct(_SCALAR_STRUCT[GGUFValueType.UINT32], f"tensor '{name}' n_dims")
            if n_dims > 16 or n_dims * 8 > reader.remaining:
                raise ValueError(f"Invalid n_dims={n_dims} for tensor '{name}'")

            if n_dims > 0:
                dims = reader.read_struct(struct.Struct(f"<{n_dims}Q"), f"tensor '{name}' dimensions")
                shape = tuple(int(d) for d in reversed(dims))
            else:
                shape = ()

            ggml_type_id, offset = reader.read_struct(
                struct.Struct("<IQ"), f"tensor '{name}' type and offset"
            )
            try:
                ggml_type = GGMLType(ggml_type_id)
            except ValueError as exc:
                raise ValueError(f"Unknown GGML type id {ggml_type_id} for tensor '{name}'") from exc

            if offset % alignment != 0:
                raise ValueError(
                    f"Misaligned offset {offset} for tensor '{name}' (alignment={alignment})"
                )

            expected_bytes = _expected_tensor_bytes(shape, ggml_type)
            tensor_specs.append((name, shape, ggml_type, offset, expected_bytes))

        data_start = _align_up(reader.pos, alignment)
        if data_start > file_size:
            raise ValueError(
                f"Truncated GGUF file: aligned data_start {data_start} exceeds file_size {file_size}"
            )
        data_size = file_size - data_start

        intervals: List[Tuple[int, int, str]] = []
        for name, _shape, _qt, offset, expected_bytes in tensor_specs:
            end = offset + expected_bytes
            if end > data_size:
                raise ValueError(
                    f"Out-of-bounds tensor '{name}' data range [{offset}, {end}] exceeds data section size {data_size}"
                )
            if expected_bytes > 0:
                intervals.append((offset, end, name))

        intervals.sort(key=lambda iv: (iv[0], iv[1]))
        prev_end = 0
        prev_name = ""
        for begin, end, name in intervals:
            if begin < prev_end:
                raise ValueError(
                    f"Overlapping tensor data offsets between '{prev_name}' and '{name}'"
                )
            prev_end = end
            prev_name = name

        tensors: Dict[str, np.ndarray] = {}
        for name, shape, ggml_type, offset, expected_bytes in tensor_specs:
            if expected_bytes == 0:
                if not dequantize and ggml_type in (GGMLType.Q8_0, GGMLType.Q4_0):
                    tensors[name] = np.zeros((0,), dtype=np.uint8)
                elif ggml_type == GGMLType.F16:
                    tensors[name] = np.zeros(shape, dtype=np.float16)
                else:
                    tensors[name] = np.zeros(shape, dtype=np.float32)
                continue

            f.seek(data_start + offset)
            raw = f.read(expected_bytes)
            if len(raw) != expected_bytes:
                raise ValueError(
                    f"Truncated tensor '{name}': expected {expected_bytes} bytes, got {len(raw)}"
                )

            if ggml_type == GGMLType.F32:
                tensors[name] = np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32, copy=True)
            elif ggml_type == GGMLType.F16:
                tensors[name] = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float16, copy=True)
            elif ggml_type == GGMLType.Q8_0:
                if dequantize:
                    tensors[name] = _dequantize_q8_0(raw, shape)
                else:
                    tensors[name] = np.frombuffer(raw, dtype=np.uint8).copy()
            elif ggml_type == GGMLType.Q4_0:
                if dequantize:
                    tensors[name] = _dequantize_q4_0(raw, shape)
                else:
                    tensors[name] = np.frombuffer(raw, dtype=np.uint8).copy()

    if return_metadata:
        return tensors, metadata
    return tensors


def convert_gguf_to_npz(
    gguf_path: Union[str, Path],
    npz_path: Union[str, Path],
) -> str:
    """
    Converts a GGUF v3 file into a compressed NumPy .npz archive.
    If MiniTransformer metadata is present, emits MiniTransformer-compatible
    'param_*' and '__config__' keys so MiniTransformer.load_pretrained() works directly.
    """
    tensors, meta = load_gguf(gguf_path, return_metadata=True, dequantize=True)
    npz_dict: Dict[str, Any] = {}

    is_mini_transformer = "mini_transformer.config_json" in meta
    if is_mini_transformer:
        npz_dict["__config__"] = np.array(meta["mini_transformer.config_json"])
        if "mini_transformer.tokenizer_json" in meta:
            npz_dict["__tokenizer_meta__"] = np.array(meta["mini_transformer.tokenizer_json"])
        for k, v in meta.items():
            if k.startswith("mini_transformer.npz_meta."):
                orig_meta_key = k[len("mini_transformer.npz_meta."):]
                npz_dict[orig_meta_key] = np.array(v)
        for name, arr in tensors.items():
            key = name if name.startswith("param_") else f"param_{name}"
            npz_dict[key] = arr
    else:
        for name, arr in tensors.items():
            npz_dict[name] = arr

    out_path = Path(npz_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **npz_dict)
    return str(out_path)


def convert_npz_to_gguf(
    npz_path: Union[str, Path],
    gguf_path: Union[str, Path],
    quant_type: str = "F32",
) -> str:
    """
    Converts a .npz archive (generic or MiniTransformer checkpoint) to GGUF v3.
    Automatically dequantizes INT8 'param_*_qint8' + 'param_*_scale' pairs before
    serializing with the requested GGUF quant_type.
    """
    from mini_transformer.quantization import dequantize_weights

    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"NPZ file not found: {path}")

    tensors: Dict[str, np.ndarray] = {}
    metadata: Dict[str, Any] = {}

    with np.load(path, allow_pickle=True) as data:
        files = list(data.files)
        consumed = set()

        for k in files:
            if k in consumed:
                continue
            if k.startswith("param_") and k.endswith("_qint8"):
                base = k[len("param_") : -len("_qint8")]
                scale_key = f"param_{base}_scale"
                if scale_key not in data.files:
                    raise ValueError(f"Corrupt checkpoint: missing scale array {scale_key} for {k}")
                tensors[base] = dequantize_weights(data[k], data[scale_key])
                consumed.add(k)
                consumed.add(scale_key)

        for k in files:
            if k in consumed:
                continue
            val = data[k]
            if k == "__config__":
                metadata["general.architecture"] = "mini_transformer"
                metadata["mini_transformer.config_json"] = str(val)
            elif k == "__tokenizer_meta__":
                metadata["mini_transformer.tokenizer_json"] = str(val)
            elif k.startswith("__") and k.endswith("__"):
                if val.ndim == 0:
                    scalar = val.item()
                    if isinstance(scalar, (str, int, float, bool, np.number, np.bool_)):
                        metadata[f"mini_transformer.npz_meta.{k}"] = scalar
                elif val.dtype.kind in ("U", "S", "O"):
                    metadata[f"mini_transformer.npz_meta.{k}"] = [str(x) for x in val.tolist()]
            elif k.startswith("param_"):
                tensors[k[len("param_"):]] = np.asarray(val)
            else:
                tensors[k] = np.asarray(val)

    qt_parsed = _parse_ggml_type(quant_type)
    if qt_parsed in (GGMLType.Q8_0, GGMLType.Q4_0):
        qmap: Union[str, Dict[str, str]] = {
            name: (qt_parsed.name if arr.ndim == 2 else "F32")
            for name, arr in tensors.items()
        }
    else:
        qmap = qt_parsed.name

    return save_gguf(gguf_path, tensors, metadata=metadata, quant_type=qmap)


def _extract_model_tensors_and_config(model: Any) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    from mini_transformer.layers import TiedLinear
    from mini_transformer.quantization import QuantizedLinear

    tensors: Dict[str, np.ndarray] = {}
    quantized_prefixes: Dict[str, QuantizedLinear] = {}

    def _scan(obj: Any, prefix: str) -> None:
        if isinstance(obj, QuantizedLinear):
            quantized_prefixes[prefix] = obj
            return
        if isinstance(obj, TiedLinear):
            return
        attrs = getattr(obj, "__dict__", None)
        if not isinstance(attrs, dict):
            return
        for attr_name, child in attrs.items():
            if attr_name.startswith("_") or attr_name in ("params", "grads", "cache"):
                continue
            full = f"{prefix}.{attr_name}" if prefix else attr_name
            if isinstance(child, QuantizedLinear):
                quantized_prefixes[full] = child
            elif isinstance(child, (list, tuple)):
                for i, item in enumerate(child):
                    _scan(item, f"{full}.{i}")
            elif hasattr(child, "get_params"):
                _scan(child, full)

    _scan(model, "")

    handled_q_keys = set()
    for q_prefix, ql in quantized_prefixes.items():
        tensors[f"{q_prefix}.W"] = ql.dequantize()
        if ql.has_bias and "b" in ql.params:
            tensors[f"{q_prefix}.b"] = np.asarray(ql.params["b"], dtype=np.float32).copy()
            handled_q_keys.add(f"{q_prefix}.b")
            handled_q_keys.add(f"{q_prefix}_b")
        handled_q_keys.add(f"{q_prefix}.W_q")
        handled_q_keys.add(f"{q_prefix}.scales")
        handled_q_keys.add(f"{q_prefix}_W_q")
        handled_q_keys.add(f"{q_prefix}_scales")

    for name, param, _ in model.get_all_params_and_grads():
        if name in handled_q_keys:
            continue
        tensors[name] = np.asarray(param)

    config: Dict[str, Any] = {
        "vocab_size": int(model.vocab_size),
        "block_size": int(model.block_size),
        "n_layer": int(model.n_layer),
        "n_head": int(model.n_head),
        "n_kv_heads": int(getattr(model, "n_kv_heads", model.n_head)),
        "d_model": int(model.d_model),
        "d_ff": int(model.d_ff),
        "activation": str(model.activation),
        "norm_type": str(model.norm_type),
        "init_scale": float(getattr(model, "init_scale", 0.02)),
        "use_rope": bool(getattr(model, "use_rope", False)),
        "tie_weights": bool(getattr(model, "tie_weights", False)),
        "dropout": float(getattr(model, "dropout", 0.0)),
        "window_size": getattr(model, "window_size", None),
    }

    for opt_key in ("global_attn_every", "global_layers", "sink_tokens"):
        if hasattr(model, opt_key):
            val = getattr(model, opt_key)
            if isinstance(val, (set, tuple)):
                val = sorted(val)
            config[opt_key] = val
    if hasattr(model, "rope_base") and getattr(model, "rope_base") is not None:
        config["rope_base"] = float(model.rope_base)

    return tensors, config


def save_model_gguf(
    model: Any,
    filepath: Union[str, Path],
    quant_type: str = "Q8_0",
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Saves a MiniTransformer (float or quantized) to GGUF v3 format with architecture metadata.
    2D weight matrices are quantized with `quant_type`, while 1D biases/norms stay F32
    when `quant_type` is Q8_0 or Q4_0.
    """
    tensors, config = _extract_model_tensors_and_config(model)
    qt_parsed = _parse_ggml_type(quant_type)

    merged_meta: Dict[str, Any] = {
        "general.architecture": "mini_transformer",
        "general.name": "mini-transformer",
        "mini_transformer.vocab_size": config["vocab_size"],
        "mini_transformer.block_size": config["block_size"],
        "mini_transformer.n_layer": config["n_layer"],
        "mini_transformer.n_head": config["n_head"],
        "mini_transformer.n_kv_heads": config["n_kv_heads"],
        "mini_transformer.d_model": config["d_model"],
        "mini_transformer.d_ff": config["d_ff"],
        "mini_transformer.activation": config["activation"],
        "mini_transformer.norm_type": config["norm_type"],
        "mini_transformer.use_rope": config["use_rope"],
        "mini_transformer.tie_weights": config["tie_weights"],
        "mini_transformer.config_json": json.dumps(config, separators=(",", ":")),
    }
    if config.get("window_size") is not None:
        merged_meta["mini_transformer.window_size"] = int(config["window_size"])
    if config.get("rope_base") is not None:
        merged_meta["mini_transformer.rope_base"] = float(config["rope_base"])
    if config.get("sink_tokens") is not None:
        merged_meta["mini_transformer.sink_tokens"] = int(config["sink_tokens"])
    if config.get("global_attn_every") is not None:
        merged_meta["mini_transformer.global_attn_every"] = int(config["global_attn_every"])
    if config.get("global_layers") is not None:
        merged_meta["mini_transformer.global_layers"] = [int(x) for x in config["global_layers"]]
    if metadata is not None:
        merged_meta.update(metadata)

    if qt_parsed in (GGMLType.Q8_0, GGMLType.Q4_0):
        qtypes: Union[str, Dict[str, str]] = {
            name: (qt_parsed.name if arr.ndim == 2 else "F32")
            for name, arr in tensors.items()
        }
    else:
        qtypes = qt_parsed.name

    return save_gguf(filepath, tensors, metadata=merged_meta, quant_type=qtypes)


def load_model_gguf(filepath: Union[str, Path]) -> Any:
    """
    Loads a MiniTransformer model from a GGUF v3 file.
    Reconstructs architecture config, restores weights (preserving tie_weights),
    and sets model to eval() mode.
    """
    from mini_transformer.model import MiniTransformer

    tensors, meta = load_gguf(filepath, return_metadata=True, dequantize=True)

    config: Dict[str, Any] = {}
    if "mini_transformer.config_json" in meta:
        try:
            config = json.loads(str(meta["mini_transformer.config_json"]))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupt mini_transformer.config_json in GGUF metadata: {exc}") from exc
    else:
        for field in (
            "vocab_size",
            "block_size",
            "n_layer",
            "n_head",
            "n_kv_heads",
            "d_model",
            "d_ff",
            "activation",
            "norm_type",
            "init_scale",
            "use_rope",
            "tie_weights",
            "dropout",
            "window_size",
            "global_attn_every",
            "global_layers",
            "sink_tokens",
            "rope_base",
        ):
            mkey = f"mini_transformer.{field}"
            if mkey in meta:
                config[field] = meta[mkey]

    if "vocab_size" not in config and "tok_emb.W" in tensors:
        config["vocab_size"] = int(tensors["tok_emb.W"].shape[0])
        config["d_model"] = int(tensors["tok_emb.W"].shape[1])

    required_fields = ("vocab_size", "d_model")
    for rf in required_fields:
        if rf not in config:
            raise ValueError(f"GGUF file is missing required MiniTransformer config field '{rf}'")

    init_kwargs: Dict[str, Any] = {
        "vocab_size": int(config["vocab_size"]),
        "block_size": int(config.get("block_size", 64)),
        "n_layer": int(config.get("n_layer", 2)),
        "n_head": int(config.get("n_head", 2)),
        "n_kv_heads": int(config["n_kv_heads"]) if config.get("n_kv_heads") is not None else None,
        "d_model": int(config["d_model"]),
        "d_ff": int(config["d_ff"]) if config.get("d_ff") is not None else None,
        "activation": str(config.get("activation", "relu")),
        "norm_type": str(config.get("norm_type", "layernorm")),
        "init_scale": float(config.get("init_scale", 0.02)),
        "use_rope": bool(config.get("use_rope", False)),
        "tie_weights": bool(config.get("tie_weights", False)),
        "dropout": float(config.get("dropout", 0.0)),
        "window_size": config.get("window_size"),
    }

    sig_params = inspect.signature(MiniTransformer.__init__).parameters
    for opt_key in ("global_attn_every", "global_layers", "sink_tokens", "rope_base"):
        if opt_key in config and config[opt_key] is not None and (opt_key in sig_params or "kwargs" in sig_params):
            init_kwargs[opt_key] = float(config[opt_key]) if opt_key == "rope_base" else config[opt_key]

    model = MiniTransformer(**init_kwargs)

    param_map = {name: p for name, p, _ in model.get_all_params_and_grads()}
    for name, p in param_map.items():
        candidates = [name]
        if name.endswith(".W"):
            candidates.append(name[:-2] + ".w")
        elif name.endswith(".w"):
            candidates.append(name[:-2] + ".W")
        if ".ffn.fc1_" in name:
            candidates.append(name.replace(".ffn.fc1_", ".ffn.fc1."))
        if ".ffn.fc2_" in name:
            candidates.append(name.replace(".ffn.fc2_", ".ffn.fc2."))

        for cand in candidates:
            if cand in tensors:
                src = tensors[cand]
                if src.shape != p.shape:
                    raise ValueError(
                        f"Shape mismatch loading GGUF tensor '{cand}' into '{name}': "
                        f"expected {p.shape}, got {src.shape}"
                    )
                p[...] = src.astype(p.dtype, copy=False)
                break

    model.eval()
    return model
