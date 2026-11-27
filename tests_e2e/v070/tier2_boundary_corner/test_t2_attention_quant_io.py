"""
tests_e2e/v070/tier2_boundary_corner/test_t2_attention_quant_io.py
Tier 2: Boundary, Corner & Error-Rejection E2E Tests for mini-transformer v0.7.0.

Covers (26 opaque-box tests):
- F2: SafeTensors Single-Buffer Write Boundaries (6 tests)
- F5: Hybrid Attention & Attention Sinks Boundaries (7 tests)
- F6: INT8/INT4 Quantization & GGUF v3 Boundaries (7 tests)
- F9: Zero-Copy `mmap` SafeTensors Boundaries (6 tests)

All v0.7.0-only module and symbol imports are kept lazy inside test functions.
"""

import gc
import json
import struct
import tracemalloc
from pathlib import Path

import numpy as np
import pytest


# =====================================================================
# Feature F2: SafeTensors Single-Buffer Write Boundaries (6 tests)
# =====================================================================


def test_t2_f2_safetensors_reserved_metadata_name_rejected(temp_safetensors_file):
    """Reserved '__metadata__' tensor name or non-string tensor keys must raise ValueError."""
    from mini_transformer.safetensors import save_safetensors

    with pytest.raises(ValueError):
        save_safetensors(
            temp_safetensors_file,
            {"__metadata__": np.array([1.0, 2.0], dtype=np.float32)},
        )

    with pytest.raises(ValueError):
        save_safetensors(
            temp_safetensors_file,
            {123: np.array([1.0], dtype=np.float32)},  # type: ignore[dict-item]
        )


def test_t2_f2_safetensors_non_dict_inputs_raise_typeerror(temp_safetensors_file):
    """Non-dict tensors or non-dict metadata inputs must raise TypeError."""
    from mini_transformer.safetensors import save_safetensors

    with pytest.raises(TypeError):
        save_safetensors(
            temp_safetensors_file,
            [("w", np.zeros((2, 2), dtype=np.float32))],  # type: ignore[arg-type]
        )

    with pytest.raises(TypeError):
        save_safetensors(temp_safetensors_file, None)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        save_safetensors(
            temp_safetensors_file,
            {"w": np.zeros((2, 2), dtype=np.float32)},
            metadata=["not", "a", "dict"],  # type: ignore[arg-type]
        )


def test_t2_f2_safetensors_unsupported_dtype_raises_valueerror(temp_safetensors_file):
    """Unsupported NumPy dtypes or invalid SafeTensors dtype overrides must raise ValueError."""
    from mini_transformer.safetensors import save_safetensors

    with pytest.raises(ValueError):
        save_safetensors(
            temp_safetensors_file,
            {"complex_tensor": np.array([1.0 + 2.0j], dtype=np.complex64)},
        )

    with pytest.raises(ValueError):
        save_safetensors(
            temp_safetensors_file,
            {"obj_tensor": np.array(["a", "b"], dtype=object)},
        )

    with pytest.raises(ValueError):
        save_safetensors(
            temp_safetensors_file,
            {"w": np.ones((2, 2), dtype=np.float32)},
            dtypes={"w": "FP128_UNKNOWN"},
        )


def test_t2_f2_safetensors_zero_element_tensor_roundtrip(temp_safetensors_file):
    """Empty (0, 16) tensor round-trips cleanly via single-buffer writer alongside normal tensors."""
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    tensors = {
        "empty_mat": np.zeros((0, 16), dtype=np.float32),
        "empty_vec": np.zeros((0,), dtype=np.int64),
        "non_empty": np.arange(6, dtype=np.float32).reshape(2, 3),
    }
    save_safetensors(temp_safetensors_file, tensors)
    loaded = load_safetensors(temp_safetensors_file)

    assert set(loaded.keys()) == {"empty_mat", "empty_vec", "non_empty"}
    assert loaded["empty_mat"].shape == (0, 16)
    assert loaded["empty_mat"].dtype == np.float32
    assert loaded["empty_vec"].shape == (0,)
    assert loaded["empty_vec"].dtype == np.int64
    assert np.array_equal(loaded["non_empty"], tensors["non_empty"])


def test_t2_f2_safetensors_scalar_0d_4d_and_noncontiguous_slice_roundtrip(temp_safetensors_file):
    """Scalar 0D, high-dim 4D, strided non-contiguous slice, and Fortran-order tensors round-trip bit-exactly."""
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    rng = np.random.RandomState(42)
    base_4d = rng.randn(2, 6, 4, 3).astype(np.float32)
    strided_4d = base_4d[:, ::2, ::-1, :]
    assert not strided_4d.flags["C_CONTIGUOUS"]

    fortran_2d = np.asfortranarray(rng.randn(5, 7).astype(np.float64))
    scalar_0d = np.array(3.1415925, dtype=np.float32)

    tensors = {
        "scalar_0d": scalar_0d,
        "strided_4d": strided_4d,
        "fortran_2d": fortran_2d,
    }
    save_safetensors(temp_safetensors_file, tensors)
    loaded = load_safetensors(temp_safetensors_file)

    assert loaded["scalar_0d"].shape == ()
    assert float(loaded["scalar_0d"]) == float(scalar_0d)
    assert loaded["strided_4d"].shape == strided_4d.shape
    assert np.array_equal(loaded["strided_4d"], strided_4d)
    assert loaded["fortran_2d"].shape == fortran_2d.shape
    assert np.array_equal(loaded["fortran_2d"], fortran_2d)


def test_t2_f2_safetensors_empty_tensor_dict_metadata_only(temp_safetensors_file):
    """Saving empty tensor dict {} with metadata produces a valid metadata-only SafeTensors file."""
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    meta = {"author": "mini-transformer", "version": "0.7.0"}
    save_safetensors(temp_safetensors_file, {}, metadata=meta)
    loaded, loaded_meta = load_safetensors(temp_safetensors_file, return_metadata=True)

    assert loaded == {}
    assert loaded_meta == meta


# =====================================================================
# Feature F5: Hybrid Attention & Attention Sinks Boundaries (7 tests)
# =====================================================================


def test_t2_f5_sink_tokens_zero_matches_pure_swa():
    """sink_tokens=0 behaves identically to v0.6.0 pure SWA in both RingBufferKVCache and CausalSelfAttention."""
    from mini_transformer.attention import CausalSelfAttention, RingBufferKVCache

    np.random.seed(42)
    cache_default = RingBufferKVCache(batch_size=1, n_kv_heads=2, window_size=4, d_k=6)
    cache_zero = RingBufferKVCache(batch_size=1, n_kv_heads=2, window_size=4, d_k=6, sink_tokens=0)

    for step in range(10):
        k = np.full((1, 2, 1, 6), float(step), dtype=np.float32)
        v = np.full((1, 2, 1, 6), float(step + 100), dtype=np.float32)
        kv_d = cache_default.update(k, v)
        kv_z = cache_zero.update(k, v)
        assert np.array_equal(kv_d[0], kv_z[0])
        assert np.array_equal(kv_d[1], kv_z[1])

    # Evicted earliest tokens [0..5], keeping strictly last 4 tokens [6, 7, 8, 9]
    k_view, _ = cache_zero.get_view()
    assert k_view.shape == (1, 2, 4, 6)
    assert list(k_view[0, 0, :, 0]) == [6.0, 7.0, 8.0, 9.0]

    np.random.seed(42)
    attn_base = CausalSelfAttention(d_model=16, n_heads=2, window_size=4, use_rope=True)
    np.random.seed(42)
    attn_zero = CausalSelfAttention(d_model=16, n_heads=2, window_size=4, sink_tokens=0, use_rope=True)
    attn_base.eval()
    attn_zero.eval()
    x = np.random.RandomState(42).randn(1, 10, 16)
    assert np.allclose(attn_base.forward(x), attn_zero.forward(x), atol=1e-12)


def test_t2_f5_invalid_sink_tokens_and_window_size_raise_valueerror():
    """Negative sink_tokens, non-positive window_size, or bool args must raise ValueError."""
    from mini_transformer.attention import CausalSelfAttention, RingBufferKVCache
    from mini_transformer.model import MiniTransformer

    for bad_ws in (0, -1, -16, True):
        with pytest.raises(ValueError):
            RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=bad_ws, d_k=4)
        with pytest.raises(ValueError):
            CausalSelfAttention(d_model=16, n_heads=2, window_size=bad_ws)
        with pytest.raises(ValueError):
            MiniTransformer(vocab_size=32, d_model=16, n_head=2, n_layer=2, window_size=bad_ws)

    for bad_sink in (-1, -5, True):
        with pytest.raises(ValueError):
            RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=8, d_k=4, sink_tokens=bad_sink)
        with pytest.raises(ValueError):
            CausalSelfAttention(d_model=16, n_heads=2, window_size=8, sink_tokens=bad_sink)
        with pytest.raises(ValueError):
            MiniTransformer(
                vocab_size=32, d_model=16, n_head=2, n_layer=2, window_size=8, sink_tokens=bad_sink
            )


def test_t2_f5_sink_tokens_short_sequence_and_ge_window_size(tiny_transformer_factory):
    """T < sink_tokens prefills cleanly; sink_tokens >= window_size either raises ValueError or preserves sinks."""
    from mini_transformer.attention import RingBufferKVCache

    # 1) T < sink_tokens (T=3, sink_tokens=6, window_size=8) prefills cleanly
    cache_short = RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=8, d_k=4, sink_tokens=6)
    k_short = np.arange(12, dtype=np.float32).reshape(1, 1, 3, 4)
    v_short = k_short + 10.0
    k_out, v_out = cache_short.update(k_short, v_short)
    assert k_out.shape == (1, 1, 3, 4)
    assert np.array_equal(k_out, k_short)
    assert np.array_equal(v_out, v_short)

    model = tiny_transformer_factory(
        vocab_size=32,
        d_model=16,
        n_head=2,
        n_kv_heads=1,
        n_layer=2,
        block_size=32,
        window_size=8,
        global_attn_every=2,
        sink_tokens=6,
    )
    model.eval()
    idx_short = np.array([[1, 4, 7]], dtype=np.int64)
    logits, kvs = model.forward(idx_short, use_cache=True)
    assert logits.shape == (1, 3, 32)
    assert np.all(np.isfinite(logits))
    assert len(kvs) == 2

    # 2) sink_tokens >= window_size: must either raise ValueError or never overwrite sink entries
    try:
        cache_ge = RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=4, d_k=4, sink_tokens=4)
    except ValueError:
        return

    for step in range(10):
        k = np.full((1, 1, 1, 4), float(step), dtype=np.float32)
        v = np.full((1, 1, 1, 4), float(step), dtype=np.float32)
        cache_ge.update(k, v)
    kv_ge, _ = cache_ge.get_view()
    pinned = list(kv_ge[0, 0, :4, 0])
    assert pinned == [0.0, 1.0, 2.0, 3.0], f"Sink tokens were overwritten: {pinned}"


def test_t2_f5_global_attn_every_one_and_invalid_global_configs(tiny_transformer_factory):
    """global_attn_every=1 makes every layer global; global_attn_every<=0 or OOB global_layers raise ValueError."""
    from mini_transformer.attention import KVCache

    model_all_global = tiny_transformer_factory(
        n_layer=3,
        window_size=8,
        global_attn_every=1,
        sink_tokens=2,
    )
    assert list(model_all_global.layer_attention_types) == ["global", "global", "global"]
    caches = model_all_global.init_kv_cache(batch_size=1)
    assert len(caches) == 3
    assert all(isinstance(c, KVCache) for c in caches)

    for bad_every in (0, -1, -2):
        with pytest.raises(ValueError):
            tiny_transformer_factory(n_layer=2, window_size=8, global_attn_every=bad_every)

    for bad_layers in ([-1], [2], [0, 99]):
        with pytest.raises(ValueError):
            tiny_transformer_factory(n_layer=2, window_size=8, global_layers=bad_layers)


def test_t2_f5_global_attn_every_none_and_empty_global_layers_all_swa(tiny_transformer_factory):
    """global_attn_every=None and global_layers=[] marks all layers SWA with RingBufferKVCache."""
    from mini_transformer.attention import RingBufferKVCache

    model_all_swa = tiny_transformer_factory(
        n_layer=3,
        window_size=8,
        global_attn_every=None,
        global_layers=[],
        sink_tokens=2,
    )
    assert len(model_all_swa.layer_attention_types) == 3
    assert all(t != "global" for t in model_all_swa.layer_attention_types)
    caches = model_all_swa.init_kv_cache(batch_size=1)
    assert len(caches) == 3
    assert all(isinstance(c, RingBufferKVCache) for c in caches)


def test_t2_f5_window_size_one_minimal_attention(tiny_transformer_factory, dummy_tokenizer):
    """Minimal window_size=1 supports forward, finite backward gradients, and long cached generation."""
    from mini_transformer.attention import RingBufferKVCache

    model = tiny_transformer_factory(
        vocab_size=32,
        d_model=16,
        n_head=2,
        n_kv_heads=1,
        n_layer=2,
        block_size=32,
        window_size=1,
        global_attn_every=None,
        sink_tokens=0,
    )
    caches = model.init_kv_cache(batch_size=1)
    assert all(isinstance(c, RingBufferKVCache) for c in caches)

    # Train forward + backward at window_size=1
    model.train()
    x = np.array([[1, 5, 8, 12, 15]], dtype=np.int64)
    logits = model.forward(x)
    assert logits.shape == (1, 5, 32)
    assert np.all(np.isfinite(logits))
    model.zero_grad()
    model.backward(np.ones_like(logits) * 0.01)
    for _, _, g in model.get_all_params_and_grads():
        assert np.all(np.isfinite(g))

    # Cached generation beyond window_size=1
    model.eval()
    out = model.generate_with_cache(
        dummy_tokenizer,
        "<|user|>\nhi",
        max_new_tokens=8,
        temperature=0.0,
        seed=42,
    )
    assert isinstance(out, str) and len(out) > 0


def test_t2_f5_long_context_4096_within_ram_budget(long_context_hybrid_factory, dummy_tokenizer):
    """T=4096 forward/prefill on Hybrid model avoids O(T^2) float64 OOM and stays < 150 MiB delta RAM."""
    model = long_context_hybrid_factory(
        seed=42,
        vocab_size=32,
        d_model=16,
        n_head=2,
        n_kv_heads=1,
        n_layer=2,
        d_ff=32,
        block_size=8192,
        window_size=128,
        global_attn_every=2,
        sink_tokens=4,
        use_rope=True,
    )
    model.eval()

    rng = np.random.RandomState(42)
    idx_4096 = rng.randint(4, 32, size=(1, 4096), dtype=np.int64)

    gc.collect()
    tracemalloc.start()
    try:
        logits = model.forward(idx_4096)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    peak_mib = peak_bytes / (1024.0 * 1024.0)
    assert logits.shape == (1, 4096, 32)
    assert np.all(np.isfinite(logits))
    assert peak_mib < 150.0, f"T=4096 forward peak delta RAM {peak_mib:.2f} MiB exceeded 150 MiB"

    # Also check chunked cached prefill + decode at T=4096
    prompt_4096 = dummy_tokenizer.decode(idx_4096[0].tolist())
    out_text = model.generate_with_cache(
        dummy_tokenizer,
        prompt_4096,
        max_new_tokens=4,
        temperature=0.0,
        seed=42,
        include_prompt=False,
    )
    assert isinstance(out_text, str)


# =====================================================================
# Feature F6: Quantization & GGUF v3 Boundaries (7 tests)
# =====================================================================


def test_t2_f6_int4_odd_cols_and_unaligned_group_sizes():
    """INT4 nibble packing/unpacking handles odd cols (5, 13) and (4, 33) with group_size 16 & 32."""
    from mini_transformer.quantization import dequantize_weights_int4, quantize_weights_int4

    rng = np.random.RandomState(42)
    for shape, gs in [((5, 13), 32), ((4, 33), 32), ((4, 33), 16), ((1, 1), 32)]:
        w = rng.randn(*shape).astype(np.float32)
        packed, scales, orig_shape = quantize_weights_int4(w, group_size=gs)
        assert packed.dtype == np.uint8
        assert scales.dtype == np.float32
        assert orig_shape == shape

        rec = dequantize_weights_int4(packed, scales, orig_shape, group_size=gs)
        assert rec.shape == shape
        assert rec.dtype == np.float32
        assert np.all(np.isfinite(rec))
        max_err = float(np.max(np.abs(w - rec)))
        # Symmetric 4-bit step is max|w| / 7 -> worst rounding error <= max|w| / 14 + fp32 eps
        bound = float(np.max(np.abs(w))) / 6.5 + 1e-4
        assert max_err <= bound, f"Shape {shape} gs={gs} error {max_err} > {bound}"


def test_t2_f6_quantization_all_zero_rows_and_zero_dim_no_nan():
    """All-zero rows and zero-sized dimensions quantize/dequantize cleanly without NaN or ZeroDivisionError."""
    from mini_transformer.quantization import (
        dequantize_weights,
        dequantize_weights_int4,
        quantize_weights,
        quantize_weights_int4,
    )

    w = np.zeros((4, 17), dtype=np.float32)
    w[1, :] = np.linspace(-1.0, 1.0, 17, dtype=np.float32)
    w[3, 5] = 0.25

    # INT8
    w8, s8 = quantize_weights(w)
    assert np.all(np.isfinite(s8)) and np.all(s8 > 0.0)
    rec8 = dequantize_weights(w8, s8)
    assert np.all(np.isfinite(rec8))
    assert np.array_equal(rec8[0], np.zeros(17, dtype=np.float32))
    assert np.array_equal(rec8[2], np.zeros(17, dtype=np.float32))

    # INT4
    p4, s4, shape4 = quantize_weights_int4(w, group_size=8)
    assert np.all(np.isfinite(s4)) and np.all(s4 > 0.0)
    rec4 = dequantize_weights_int4(p4, s4, shape4, group_size=8)
    assert np.all(np.isfinite(rec4))
    assert np.array_equal(rec4[0], np.zeros(17, dtype=np.float32))
    assert np.array_equal(rec4[2], np.zeros(17, dtype=np.float32))

    # Zero-row / zero-col shapes in INT4
    for empty_shape in ((0, 16), (4, 0)):
        w_empty = np.zeros(empty_shape, dtype=np.float32)
        pe, se, oe = quantize_weights_int4(w_empty, group_size=32)
        re = dequantize_weights_int4(pe, se, oe, group_size=32)
        assert re.shape == empty_shape


def test_t2_f6_quantization_invalid_inputs_raise_valueerror(tiny_transformer_factory):
    """Non-2D INT8 weights, invalid bits (3, 16, True), and group_size <= 0 raise ValueError."""
    from mini_transformer.quantization import (
        QuantizedLinear,
        quantize_model,
        quantize_weights,
        quantize_weights_int4,
    )

    with pytest.raises(ValueError):
        quantize_weights(np.ones((8,), dtype=np.float32))
    with pytest.raises(ValueError):
        quantize_weights(np.ones((2, 4, 4), dtype=np.float32))

    for bad_bits in (3, 16, 0, -4, True):
        with pytest.raises(ValueError):
            QuantizedLinear(16, 8, bits=bad_bits)
        model = tiny_transformer_factory()
        with pytest.raises(ValueError):
            quantize_model(model, bits=bad_bits)

    for bad_gs in (0, -1, -32, True):
        with pytest.raises(ValueError):
            QuantizedLinear(16, 8, bits=4, group_size=bad_gs)
        with pytest.raises(ValueError):
            quantize_weights_int4(np.ones((4, 8), dtype=np.float32), group_size=bad_gs)


def test_t2_f6_gguf_corrupt_files_raise_valueerror(tmp_path):
    """Empty, <24B header, wrong magic, wrong version, truncated payload, and OOB/unaligned offset raise ValueError."""
    from mini_transformer.gguf import load_gguf, save_gguf

    # 1) 0-byte empty file
    p_empty = tmp_path / "empty.gguf"
    p_empty.write_bytes(b"")
    with pytest.raises(ValueError):
        load_gguf(p_empty)

    # 2) <24 byte header
    p_short = tmp_path / "short.gguf"
    p_short.write_bytes(b"GGUF\x03\x00\x00\x00\x01\x00")
    with pytest.raises(ValueError):
        load_gguf(p_short)

    # 3) Wrong magic (24+ bytes)
    p_magic = tmp_path / "bad_magic.gguf"
    p_magic.write_bytes(b"NOPE" + struct.pack("<IQQ", 3, 0, 0))
    with pytest.raises(ValueError):
        load_gguf(p_magic)

    # 4) Wrong version (version=2 and version=99)
    for bad_ver in (2, 99):
        p_ver = tmp_path / f"bad_ver_{bad_ver}.gguf"
        p_ver.write_bytes(b"GGUF" + struct.pack("<IQQ", bad_ver, 0, 0))
        with pytest.raises(ValueError):
            load_gguf(p_ver)

    # 5) Truncated tensor payload on valid GGUF file
    p_trunc = tmp_path / "trunc_payload.gguf"
    save_gguf(p_trunc, {"w": np.ones((8, 16), dtype=np.float32)}, quant_type="F32")
    raw = p_trunc.read_bytes()
    p_trunc.write_bytes(raw[:-16])
    with pytest.raises(ValueError):
        load_gguf(p_trunc)

    # 6) Craft valid header claiming 1 tensor with unaligned/OOB offset
    p_oob = tmp_path / "oob_offset.gguf"
    name_bytes = b"bad"
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 1, 0)  # version=3, n_tensors=1, n_kv=0
    buf += struct.pack("<Q", len(name_bytes)) + name_bytes
    buf += struct.pack("<I", 1)  # n_dims=1
    buf += struct.pack("<Q", 4)  # dim=4
    buf += struct.pack("<I", 0)  # type F32 (0)
    buf += struct.pack("<Q", 999999)  # OOB + unaligned offset
    # Pad header to 32 bytes
    while len(buf) % 32 != 0:
        buf.append(0)
    buf += np.zeros((4,), dtype=np.float32).tobytes()
    p_oob.write_bytes(bytes(buf))
    with pytest.raises(ValueError):
        load_gguf(p_oob)


def test_t2_f6_gguf_missing_file_raises_filenotfounderror(tmp_path):
    """GGUF loaders/converters raise FileNotFoundError for missing paths."""
    from mini_transformer.gguf import convert_gguf_to_npz, load_gguf, load_model_gguf

    missing = tmp_path / "missing.gguf"
    with pytest.raises(FileNotFoundError):
        load_gguf(missing)
    with pytest.raises(FileNotFoundError):
        load_model_gguf(missing)
    with pytest.raises(FileNotFoundError):
        convert_gguf_to_npz(missing, tmp_path / "out.npz")


def test_t2_f6_gguf_odd_byte_f16_multi_tensor_alignment_roundtrip(temp_gguf_file):
    """Multi-tensor F16 GGUF with odd byte sizes (e.g., (3, 5) = 30B) preserves 32B alignment & values."""
    from mini_transformer.gguf import load_gguf, save_gguf

    rng = np.random.RandomState(42)
    tensors = {
        "odd_3x5": rng.randn(3, 5).astype(np.float32),
        "scalar_1": np.array([2.5], dtype=np.float32),
        "odd_7x9": rng.randn(7, 9).astype(np.float32),
    }
    meta = {"general.architecture": "mini-transformer", "quant_test": "f16"}
    save_gguf(temp_gguf_file, tensors, metadata=meta, quant_type="F16")

    loaded, loaded_meta = load_gguf(temp_gguf_file, return_metadata=True, dequantize=True)
    assert set(loaded.keys()) == set(tensors.keys())
    assert loaded_meta.get("general.architecture") == "mini-transformer"
    for k, orig in tensors.items():
        assert loaded[k].shape == orig.shape
        assert np.allclose(loaded[k], orig.astype(np.float16).astype(np.float32), atol=1e-3)


def test_t2_f6_gguf_unsupported_quant_and_nonmultiple_block_sizes(temp_gguf_file):
    """Unsupported quant_type raises ValueError; Q8_0/Q4_0 handle shapes not divisible by 32."""
    from mini_transformer.gguf import load_gguf, save_gguf

    with pytest.raises(ValueError):
        save_gguf(
            temp_gguf_file,
            {"w": np.ones((4, 8), dtype=np.float32)},
            quant_type="Q2_UNSUPPORTED",
        )

    rng = np.random.RandomState(42)
    tensors = {
        "a": rng.randn(3, 17).astype(np.float32),
        "b": rng.randn(2, 35).astype(np.float32),
    }
    for qt in ("Q8_0", "Q4_0"):
        save_gguf(temp_gguf_file, tensors, quant_type=qt)
        loaded = load_gguf(temp_gguf_file, dequantize=True)
        for k, orig in tensors.items():
            assert loaded[k].shape == orig.shape
            assert np.all(np.isfinite(loaded[k]))


# =====================================================================
# Feature F9: Zero-Copy `mmap` SafeTensors Boundaries (6 tests)
# =====================================================================


def test_t2_f9_mmap_zero_element_tensor_and_empty_data_section(temp_safetensors_file):
    """mmap=True and open_safetensors() succeed cleanly on 0-element tensors & metadata-only empty data."""
    from mini_transformer.safetensors import load_safetensors, open_safetensors, save_safetensors

    # 1) Metadata-only file (0-byte data section)
    save_safetensors(temp_safetensors_file, {}, metadata={"empty": "true"})
    loaded_meta_only, meta = load_safetensors(temp_safetensors_file, return_metadata=True, mmap=True)
    assert loaded_meta_only == {}
    assert meta == {"empty": "true"}

    with open_safetensors(temp_safetensors_file) as st:
        assert dict(st) == {}

    # 2) Zero-element tensor (0, 16)
    save_safetensors(temp_safetensors_file, {"empty": np.zeros((0, 16), dtype=np.float32)})
    loaded_zero = load_safetensors(temp_safetensors_file, mmap=True)
    assert loaded_zero["empty"].shape == (0, 16)
    with open_safetensors(temp_safetensors_file) as st:
        assert st["empty"].shape == (0, 16)


def test_t2_f9_mmap_returned_arrays_are_readonly_vs_standard_writeable(temp_safetensors_file):
    """mmap=True and open_safetensors return read-only views (mutation fails); mmap=False returns writeable arrays."""
    from mini_transformer.safetensors import load_safetensors, open_safetensors, save_safetensors

    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    save_safetensors(temp_safetensors_file, {"w": arr})

    std_loaded = load_safetensors(temp_safetensors_file, mmap=False)
    assert std_loaded["w"].flags.writeable is True
    std_loaded["w"][0, 0] = -99.0
    assert std_loaded["w"][0, 0] == -99.0

    mmap_loaded = load_safetensors(temp_safetensors_file, mmap=True)
    assert mmap_loaded["w"].flags.writeable is False
    with pytest.raises((ValueError, TypeError)):
        mmap_loaded["w"][0, 0] = -99.0

    with open_safetensors(temp_safetensors_file) as st:
        view = st["w"]
        assert view.flags.writeable is False
        with pytest.raises((ValueError, TypeError)):
            view[0, 0] = -99.0


def test_t2_f9_mmap_corrupt_files_raise_valueerror(tmp_path):
    """Truncated <8B, header_len==0, header_len>file, bad UTF-8, overlapping/OOB offsets raise ValueError under mmap=True."""
    from mini_transformer.safetensors import load_safetensors, open_safetensors

    cases = []

    p1 = tmp_path / "trunc4.safetensors"
    p1.write_bytes(b"\x01\x02\x03\x04")
    cases.append(p1)

    p2 = tmp_path / "zero_hdr.safetensors"
    p2.write_bytes(struct.pack("<Q", 0) + b"{}")
    cases.append(p2)

    p3 = tmp_path / "huge_hdr.safetensors"
    p3.write_bytes(struct.pack("<Q", 999999) + b"{}")
    cases.append(p3)

    p4 = tmp_path / "bad_utf8.safetensors"
    bad_json = b"\xff\xfe\xfd\xfc"
    p4.write_bytes(struct.pack("<Q", len(bad_json)) + bad_json)
    cases.append(p4)

    p5 = tmp_path / "oob.safetensors"
    hdr_oob = json.dumps({"t": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 64]}}).encode("utf-8")
    p5.write_bytes(struct.pack("<Q", len(hdr_oob)) + hdr_oob + b"\x00" * 16)
    cases.append(p5)

    p6 = tmp_path / "overlap.safetensors"
    hdr_ov = json.dumps({
        "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
    }).encode("utf-8")
    p6.write_bytes(struct.pack("<Q", len(hdr_ov)) + hdr_ov + b"\x00" * 16)
    cases.append(p6)

    for bad_path in cases:
        with pytest.raises(ValueError):
            load_safetensors(bad_path, mmap=True)
        with pytest.raises(ValueError):
            with open_safetensors(bad_path):
                pass


def test_t2_f9_open_safetensors_missing_file_raises_filenotfounderror(tmp_path):
    """open_safetensors and load_safetensors(..., mmap=True) raise FileNotFoundError on missing paths."""
    from mini_transformer.safetensors import load_safetensors, open_safetensors

    missing = tmp_path / "nonexistent.safetensors"
    with pytest.raises(FileNotFoundError):
        load_safetensors(missing, mmap=True)
    with pytest.raises(FileNotFoundError):
        with open_safetensors(missing):
            pass


def test_t2_f9_mmap_true_vs_false_bf16_and_unaligned_multi_tensor_parity(temp_safetensors_file):
    """mmap=True and open_safetensors match mmap=False bit-for-bit across BF16 & odd-byte multi-tensor bundles."""
    from mini_transformer.safetensors import load_safetensors, open_safetensors, save_safetensors

    rng = np.random.RandomState(42)
    tensors = {
        "u8_odd": np.array([1, 3, 5, 7, 9, 11, 13], dtype=np.uint8),
        "f16_3x5": rng.randn(3, 5).astype(np.float16),
        "bf16_4x7": rng.randn(4, 7).astype(np.float32),
        "bool_5": np.array([True, False, True, True, False], dtype=bool),
        "f32_2x11": rng.randn(2, 11).astype(np.float32),
        "i16_3": np.array([-3, 0, 7], dtype=np.int16),
    }
    save_safetensors(temp_safetensors_file, tensors, dtypes={"bf16_4x7": "BF16"})

    std = load_safetensors(temp_safetensors_file, mmap=False)
    mm = load_safetensors(temp_safetensors_file, mmap=True)
    with open_safetensors(temp_safetensors_file) as st:
        assert set(mm.keys()) == set(std.keys()) == set(st.keys())
        for name in std:
            assert np.array_equal(mm[name], std[name]), f"mmap=True mismatch for {name}"
            assert np.array_equal(st[name], std[name]), f"open_safetensors mismatch for {name}"


def test_t2_f9_quantized_safetensors_mmap_and_invalid_bits(temp_safetensors_file):
    """save/load_quantized_safetensors rejects invalid bits and maintains mmap=True vs False parity."""
    from mini_transformer.safetensors import load_quantized_safetensors, save_quantized_safetensors

    rng = np.random.RandomState(42)
    tensors = {
        "w_odd": rng.randn(5, 13).astype(np.float32),
        "bias": rng.randn(13).astype(np.float32),
    }

    with pytest.raises(ValueError):
        save_quantized_safetensors(temp_safetensors_file, tensors, bits=3)

    save_quantized_safetensors(temp_safetensors_file, tensors, bits=4, group_size=16)

    deq_std = load_quantized_safetensors(temp_safetensors_file, dequantize=True, mmap=False)
    deq_mmap = load_quantized_safetensors(temp_safetensors_file, dequantize=True, mmap=True)
    assert set(deq_std.keys()) == set(deq_mmap.keys()) == set(tensors.keys())
    for k in tensors:
        assert np.array_equal(deq_std[k], deq_mmap[k])
        assert deq_std[k].shape == tensors[k].shape

    raw_mmap = load_quantized_safetensors(temp_safetensors_file, dequantize=False, mmap=True)
    for arr in raw_mmap.values():
        assert arr.flags.writeable is False
