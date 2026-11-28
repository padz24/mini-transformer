"""
Comprehensive Tests for v0.7.0 SafeTensors I/O (Milestone M2):
1. R1.2 Single-buffer contiguous save (Suite 5 4 MB profile parity, non-contiguous,
   broadcast, 0-D scalar, empty (0, 16), BF16, BOOL, big-endian >f4, 2 MB vs 4 MB throughput).
2. R3.1 Zero-copy mmap loading (`load_safetensors(..., mmap=True)` vs `mmap=False`,
   flags.writeable separation, shares_memory / mmap backing, no FD leaks on cleanup
   or malformed files, `open_safetensors` context manager deterministic close & BufferError safety).
3. R2.2 Quantized SafeTensors (`save_quantized_safetensors` / `load_quantized_safetensors`
   INT8 & INT4, mmap=True, dequantize=False, odd cols, zero rows, 1D biases, error handling).
"""

import gc
import mmap
import os
import struct
import time
import numpy as np
import pytest

from mini_transformer.safetensors import (
    bfloat16_to_float32,
    float32_to_bfloat16,
    load_quantized_safetensors,
    load_safetensors,
    open_safetensors,
    save_quantized_safetensors,
    save_safetensors,
)


def _count_open_fds() -> int:
    if os.path.exists("/proc/self/fd"):
        return len(os.listdir("/proc/self/fd"))
    return 0


def _has_mmap_base(arr: np.ndarray) -> bool:
    cur = arr
    seen = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, mmap.mmap):
            return True
        obj = getattr(cur, "obj", None)
        if isinstance(obj, mmap.mmap):
            return True
        cur = getattr(cur, "base", None)
    return False


class TestSafeTensorsSingleBufferSave:
    def test_suite5_4mb_16_tensors_roundtrip_bit_exact(self, tmp_path):
        rng = np.random.default_rng(42)
        tensors = {
            f"blocks.{i}.attn.q_proj.W": rng.standard_normal((256, 256)).astype(np.float32)
            for i in range(16)
        }
        path = tmp_path / "suite5_4mb.safetensors"
        save_safetensors(path, tensors, metadata={"format": "pt", "profile": "large_4mb"})
        loaded, meta = load_safetensors(path, return_metadata=True)
        assert meta == {"format": "pt", "profile": "large_4mb"}
        for k, v in tensors.items():
            assert np.max(np.abs(loaded[k] - v)) == 0.0
            assert loaded[k].flags.writeable is True

    def test_non_contiguous_broadcast_big_endian_bf16_scalar_empty_bool(self, tmp_path):
        base = np.arange(24, dtype=np.float32).reshape(4, 6)
        transposed = base.T  # non-contiguous F-order view
        broadcasted = np.broadcast_to(np.array([1.0, 2.0, 3.0], dtype=np.float32), (4, 3))
        big_endian = np.array([[1.5, -2.5], [3.25, 0.0]], dtype=">f4")
        bf16_src = np.array([[1.0, -3.5], [0.25, 8.0]], dtype=np.float32)
        bool_non_contig = np.array([[True, False, True], [False, True, False]], dtype=bool).T

        tensors = {
            "transposed": transposed,
            "broadcasted": broadcasted,
            "big_endian": big_endian,
            "bf16": bf16_src,
            "bool_t": bool_non_contig,
            "scalar": np.array(7.25, dtype=np.float32),
            "empty": np.zeros((0, 16), dtype=np.float32),
        }
        path = tmp_path / "edge_views.safetensors"
        save_safetensors(path, tensors, dtypes={"bf16": "BF16"})

        loaded = load_safetensors(path)
        assert np.array_equal(loaded["transposed"], transposed)
        assert np.array_equal(loaded["broadcasted"], broadcasted)
        assert np.array_equal(loaded["big_endian"], big_endian.astype(np.float32))
        assert np.array_equal(loaded["bf16"], bfloat16_to_float32(float32_to_bfloat16(bf16_src)))
        assert np.array_equal(loaded["bool_t"], bool_non_contig)
        assert loaded["scalar"].shape == () and float(loaded["scalar"]) == 7.25
        assert loaded["empty"].shape == (0, 16)

    def test_4mb_save_throughput_no_31_percent_drop(self, tmp_path):
        rng = np.random.default_rng(0)
        t_2mb = {f"blocks.{i}.attn.q_proj.W": rng.standard_normal((256, 256)).astype(np.float32) for i in range(8)}
        t_4mb = {f"blocks.{i}.attn.q_proj.W": rng.standard_normal((256, 256)).astype(np.float32) for i in range(16)}

        p_2mb = tmp_path / "m2.safetensors"
        p_4mb = tmp_path / "m4.safetensors"

        # Warmup
        save_safetensors(p_2mb, t_2mb)
        save_safetensors(p_4mb, t_4mb)

        def measure(path, data, reps=5):
            times = []
            for _ in range(reps):
                t0 = time.perf_counter()
                save_safetensors(path, data)
                times.append(time.perf_counter() - t0)
            mb = path.stat().st_size / (1024.0 * 1024.0)
            return mb / min(times)

        tp_2mb = measure(p_2mb, t_2mb)
        tp_4mb = measure(p_4mb, t_4mb)
        # Ensure 4 MB does not regress severely vs 2 MB (v0.6.0 had -31.2% drop to 110.94 MB/s, target >150 MB/s)
        assert tp_4mb >= 150.0 or tp_4mb >= tp_2mb * 0.65, f"4MB throughput dropped sharply: 2MB={tp_2mb:.2f} vs 4MB={tp_4mb:.2f} MB/s"


class TestSafeTensorsZeroCopyMmap:
    def test_mmap_true_vs_false_parity_and_writeable_flags(self, tmp_path):
        tensors = {
            "f32": np.array([[1.5, -2.25], [3.0, 0.0]], dtype=np.float32),
            "f16": np.array([1.0, -0.5, 4.25], dtype=np.float16),
            "f64": np.array([3.141592653589793, -1e-8], dtype=np.float64),
            "i8": np.array([-128, 0, 127], dtype=np.int8),
            "u8": np.array([0, 42, 255], dtype=np.uint8),
            "i32": np.array([-100000, 0, 100000], dtype=np.int32),
            "bool": np.array([True, False, True], dtype=bool),
            "bf16": np.array([[1.0, -2.5], [0.125, 16.0]], dtype=np.float32),
            "scalar": np.array(42.5, dtype=np.float32),
            "empty": np.zeros((0, 4), dtype=np.float32),
        }
        path = tmp_path / "mmap_dtypes.safetensors"
        save_safetensors(path, tensors, metadata={"src": "unit"}, dtypes={"bf16": "BF16"})

        std, meta_std = load_safetensors(path, return_metadata=True, mmap=False)
        mm, meta_mm = load_safetensors(path, return_metadata=True, mmap=True)
        assert meta_mm == meta_std == {"src": "unit"}

        for k in tensors:
            assert mm[k].dtype == std[k].dtype
            assert mm[k].shape == std[k].shape
            assert np.array_equal(mm[k], std[k])
            assert mm[k].flags.writeable is False
            if k not in ("bf16", "empty"):
                assert std[k].flags.writeable is True
                with pytest.raises(ValueError):
                    mm[k].flat[0] = 0

    def test_mmap_view_survives_dict_deletion_and_no_fd_leak(self, tmp_path):
        path = tmp_path / "large.safetensors"
        arr = np.arange(1024 * 64, dtype=np.float32).reshape(256, 256)
        save_safetensors(path, {"w": arr, "v": arr * 2.0})

        gc.collect()
        fd_baseline = _count_open_fds()

        for _ in range(25):
            loaded = load_safetensors(path, mmap=True)
            w_view = loaded["w"]
            assert _has_mmap_base(w_view)
            del loaded
            # View remains valid even after dict is deleted
            assert float(w_view[0, 1]) == 1.0
            del w_view

        std_loaded = load_safetensors(path, mmap=False)
        assert not _has_mmap_base(std_loaded["w"])

        gc.collect()
        fd_after = _count_open_fds()
        assert fd_after <= fd_baseline + 1, f"FD leak detected: baseline={fd_baseline}, after={fd_after}"

    def test_open_safetensors_context_manager_and_external_view_safety(self, tmp_path):
        path = tmp_path / "ctx.safetensors"
        w = np.arange(16, dtype=np.float32).reshape(4, 4)
        save_safetensors(path, {"w": w}, metadata={"k": "v"})

        # Case 1: No external views outlive context -> deterministic close
        with open_safetensors(path, return_metadata=True) as (st, meta):
            assert meta == {"k": "v"}
            assert st.closed is False
            assert st["w"].flags.writeable is False
            assert np.array_equal(st["w"], w)
        assert st.closed is True
        assert len(st) == 0

        # Case 2: External view retained across exit -> no BufferError raised
        with open_safetensors(path) as st2:
            ext_view = st2["w"]
        assert float(ext_view[2, 3]) == 11.0
        del ext_view
        gc.collect()

    def test_mmap_only_zero_byte_tensors_and_error_handling_no_fd_leak(self, tmp_path):
        empty_only = tmp_path / "empty_only.safetensors"
        save_safetensors(empty_only, {"e": np.zeros((0, 8), dtype=np.float32)})
        loaded = load_safetensors(empty_only, mmap=True)
        assert loaded["e"].shape == (0, 8)
        assert loaded["e"].flags.writeable is False

        with pytest.raises(FileNotFoundError):
            load_safetensors(tmp_path / "missing.safetensors", mmap=True)

        gc.collect()
        fd_before = _count_open_fds()

        bad_len = tmp_path / "bad_len.safetensors"
        bad_len.write_bytes(struct.pack("<Q", 999999) + b"{}")
        bad_json = tmp_path / "bad_json.safetensors"
        bad_json.write_bytes(struct.pack("<Q", 4) + b"{bad")
        overlap = tmp_path / "overlap.safetensors"
        hb = b'{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}}'
        overlap.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 24)

        for p in (bad_len, bad_json, overlap):
            with pytest.raises(ValueError):
                load_safetensors(p, mmap=True)

        gc.collect()
        fd_after = _count_open_fds()
        assert fd_after <= fd_before, f"FD leak on malformed mmap load: {fd_before} -> {fd_after}"


class TestQuantizedSafeTensors:
    @pytest.mark.parametrize("bits", [8, 4])
    @pytest.mark.parametrize("mmap", [False, True])
    def test_save_and_load_quantized_safetensors_roundtrip(self, tmp_path, bits, mmap):
        rng = np.random.default_rng(42)
        w1 = (rng.standard_normal((64, 37)) * 0.1).astype(np.float32)  # odd cols
        w_zero = np.zeros((4, 33), dtype=np.float32)
        w_zero[1, 5] = 0.5
        bias = (rng.standard_normal((37,)) * 0.05).astype(np.float32)
        empty = np.zeros((0, 16), dtype=np.float32)

        tensors = {"w1": w1, "w_zero": w_zero, "bias": bias, "empty": empty}
        q_path = tmp_path / f"quant_b{bits}.safetensors"
        f32_path = tmp_path / f"f32_b{bits}.safetensors"

        save_safetensors(f32_path, tensors)
        save_quantized_safetensors(q_path, tensors, bits=bits, group_size=16, metadata={"author": "m2"})
        assert q_path.stat().st_size < f32_path.stat().st_size

        loaded, meta = load_quantized_safetensors(q_path, dequantize=True, mmap=mmap, return_metadata=True)
        assert meta["author"] == "m2"
        assert meta["__quant_bits__"] == str(bits)
        assert loaded["w1"].shape == (64, 37)
        assert np.allclose(loaded["bias"], bias)
        assert loaded["empty"].shape == (0, 16)
        assert np.allclose(loaded["w_zero"][0], 0.0)

        cos = float(np.dot(w1.ravel(), loaded["w1"].ravel()) / (np.linalg.norm(w1) * np.linalg.norm(loaded["w1"])))
        assert cos > (0.999 if bits == 8 else 0.96)

        # Also check mmap=True vs mmap=False parity
        loaded_std = load_quantized_safetensors(q_path, dequantize=True, mmap=False)
        assert np.max(np.abs(loaded["w1"] - loaded_std["w1"])) == 0.0

        # dequantize=False returns raw packed/int8 weights & scales (read-only under mmap=True)
        raw = load_quantized_safetensors(q_path, dequantize=False, mmap=mmap)
        assert "w1.qweight" in raw and "w1.scales" in raw
        assert raw["w1.qweight"].dtype == (np.int8 if bits == 8 else np.uint8)
        if mmap:
            assert raw["w1.qweight"].flags.writeable is False
            assert raw["w1.scales"].flags.writeable is False

    def test_quantized_safetensors_invalid_inputs_raise(self, tmp_path):
        w = {"w": np.ones((4, 8), dtype=np.float32)}
        with pytest.raises(ValueError):
            save_quantized_safetensors(tmp_path / "bad_bits.safetensors", w, bits=3)
        with pytest.raises(ValueError):
            save_quantized_safetensors(tmp_path / "bad_gs.safetensors", w, bits=4, group_size=0)
        with pytest.raises(ValueError):
            save_quantized_safetensors(
                tmp_path / "collision.safetensors",
                {"w": np.ones((4, 8), dtype=np.float32), "w.qweight": np.ones((4, 4), dtype=np.uint8)},
                bits=4,
            )

        # Corrupt __quant_tensors__ metadata
        p_corrupt = tmp_path / "corrupt_meta.safetensors"
        save_safetensors(p_corrupt, {"w.qweight": np.ones((4, 4), dtype=np.uint8)}, metadata={"__quant_tensors__": "{bad"})
        with pytest.raises(ValueError):
            load_quantized_safetensors(p_corrupt, dequantize=True)

        # Missing scales in fallback path
        p_missing_scales = tmp_path / "missing_scales.safetensors"
        save_safetensors(p_missing_scales, {"w.qweight": np.ones((4, 8), dtype=np.int8)})
        with pytest.raises(ValueError, match="scales"):
            load_quantized_safetensors(p_missing_scales, dequantize=True)

    @pytest.mark.parametrize("bits", [8, 4])
    def test_load_quantized_safetensors_fallback_without_quant_tensors_metadata(self, tmp_path, bits):
        from mini_transformer.quantization import quantize_weights, quantize_weights_int4

        rng = np.random.default_rng(17)
        w = (rng.standard_normal((16, 32)) * 0.2).astype(np.float32)
        bias = (rng.standard_normal((32,)) * 0.05).astype(np.float32)

        if bits == 8:
            wq, scales = quantize_weights(w)
            meta = {"custom": "fallback-int8"}
        else:
            wq, scales, _ = quantize_weights_int4(w, group_size=16)
            meta = {"__quant_group_size__": "16", "custom": "fallback-int4"}

        path = tmp_path / f"fallback_b{bits}.safetensors"
        save_safetensors(path, {"layer.qweight": wq, "layer.scales": scales, "layer.bias": bias}, metadata=meta)

        raw, raw_meta = load_quantized_safetensors(path, dequantize=False, mmap=True, return_metadata=True)
        assert raw_meta["custom"] == f"fallback-int{bits}"
        assert raw["layer.qweight"].flags.writeable is False

        loaded, loaded_meta = load_quantized_safetensors(path, dequantize=True, mmap=True, return_metadata=True)
        assert loaded_meta["custom"] == f"fallback-int{bits}"
        assert "layer" in loaded
        assert loaded["layer"].shape == (16, 32)
        assert np.allclose(loaded["layer.bias"], bias)
        cos = float(np.dot(w.ravel(), loaded["layer"].ravel()) / (np.linalg.norm(w) * np.linalg.norm(loaded["layer"])))
        assert cos > (0.999 if bits == 8 else 0.96)

    def test_save_safetensors_f16_dtype_override_mmap_roundtrip(self, tmp_path):
        rng = np.random.default_rng(21)
        x = rng.standard_normal((8, 16)).astype(np.float32)
        path = tmp_path / "f16_override.safetensors"
        save_safetensors(path, {"x": x}, dtypes={"x": "F16"})

        mm = load_safetensors(path, mmap=True)
        std = load_safetensors(path, mmap=False)
        assert mm["x"].dtype == np.float16
        assert std["x"].dtype == np.float16
        assert mm["x"].flags.writeable is False
        assert std["x"].flags.writeable is True
        assert _has_mmap_base(mm["x"])
        assert not _has_mmap_base(std["x"])
        assert np.array_equal(mm["x"], x.astype(np.float16))
        assert np.array_equal(std["x"], mm["x"])
