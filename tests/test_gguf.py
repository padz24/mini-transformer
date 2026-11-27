"""
Comprehensive Tests for Pure-NumPy GGUF v3 Reader, Writer, and Converters (Milestone M2):
1. Header magic/version, 32-byte alignment, reversed GGUF tensor dimensions.
2. All 13 GGUF KV metadata types roundtrip.
3. F32, F16, Q8_0, Q4_0 serialization/deserialization (including non-multiples of 32,
   zero blocks, empty tensors, and dequantize=False raw block verification).
4. Strict corruption validation raising ValueError.
5. convert_gguf_to_npz and convert_npz_to_gguf roundtrips.
6. save_model_gguf and load_model_gguf (float and quantized MiniTransformer,
   tie_weights=True, GQA, RoPE, SwiGLU, logit cosine similarity, file compression).
"""

import struct
import numpy as np
import pytest

from mini_transformer.attention import KVCache, RingBufferKVCache
from mini_transformer.gguf import (
    GGMLType,
    GGUFValueType,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    convert_gguf_to_npz,
    convert_npz_to_gguf,
    load_gguf,
    load_model_gguf,
    save_gguf,
    save_model_gguf,
)
from mini_transformer.model import MiniTransformer
from mini_transformer.quantization import quantize_model
from mini_transformer.tokenizer import CharacterTokenizer


class TestGGUFBinaryAndMetadata:
    def test_header_alignment_and_reversed_dimensions(self, tmp_path):
        path = tmp_path / "layout.gguf"
        tensors = {
            "a": np.arange(24, dtype=np.float32).reshape(2, 3, 4),
            "b": np.ones((7,), dtype=np.float16),
        }
        save_gguf(path, tensors, metadata={"general.name": "test-model"})

        raw = path.read_bytes()
        assert raw[:4] == GGUF_MAGIC
        version, t_count, kv_count = struct.unpack("<IQQ", raw[4:24])
        assert version == GGUF_VERSION == 3
        assert t_count == 2
        assert kv_count == 2  # general.name + default general.alignment

        loaded, meta = load_gguf(path, return_metadata=True)
        assert meta["general.name"] == "test-model"
        assert meta["general.alignment"] == GGUF_DEFAULT_ALIGNMENT
        assert loaded["a"].shape == (2, 3, 4)
        assert loaded["a"].dtype == np.float32
        assert np.array_equal(loaded["a"], tensors["a"])
        assert loaded["b"].shape == (7,)
        assert loaded["b"].dtype == np.float16
        assert np.array_equal(loaded["b"], tensors["b"])

    def test_all_13_kv_metadata_types_roundtrip(self, tmp_path):
        path = tmp_path / "all_kv.gguf"
        metadata = {
            "t_u8": np.uint8(250),
            "t_i8": np.int8(-120),
            "t_u16": np.uint16(60000),
            "t_i16": np.int16(-30000),
            "t_u32": np.uint32(3_000_000_000),
            "t_i32": np.int32(-1_500_000_000),
            "t_f32": np.float32(1.25),
            "t_bool_t": True,
            "t_bool_f": False,
            "t_str": "halo-gguf-utf8-\u03bb",
            "t_arr_int": [1, 2, -3, 4],
            "t_arr_str": ["alpha", "beta", "gamma"],
            "t_u64": np.uint64(10**15),
            "t_i64": np.int64(-(10**15)),
            "t_f64": np.float64(3.141592653589793),
            "general.alignment": 64,
        }
        tensors = {"w": np.arange(12, dtype=np.float32).reshape(3, 4)}
        save_gguf(path, tensors, metadata=metadata)

        loaded, meta_out = load_gguf(path, return_metadata=True)
        assert np.array_equal(loaded["w"], tensors["w"])
        for k, v in metadata.items():
            if isinstance(v, (np.floating, float)):
                assert meta_out[k] == pytest.approx(float(v))
            elif isinstance(v, bool):
                assert meta_out[k] is v
            elif isinstance(v, np.integer):
                assert meta_out[k] == int(v)
            else:
                assert meta_out[k] == v


class TestGGUFQuantizationTypes:
    @pytest.mark.parametrize("qtype,min_cos", [("F32", 0.999999), ("F16", 0.9999), ("Q8_0", 0.999), ("Q4_0", 0.95)])
    def test_gguf_types_roundtrip_non_multiple_32_and_zero_blocks(self, tmp_path, qtype, min_cos):
        rng = np.random.default_rng(42)
        w = (rng.standard_normal((5, 37)) * 0.2).astype(np.float32)
        w[2, :] = 0.0  # all-zero block region
        empty = np.zeros((0, 16), dtype=np.float32)

        path = tmp_path / f"test_{qtype}.gguf"
        save_gguf(path, {"w": w, "empty": empty}, quant_type=qtype)

        loaded = load_gguf(path, dequantize=True)
        assert loaded["w"].shape == (5, 37)
        assert loaded["empty"].shape == (0, 16)
        assert np.all(np.isfinite(loaded["w"]))
        assert np.allclose(loaded["w"][2], 0.0)

        cos = float(np.dot(w.ravel(), loaded["w"].ravel()) / (np.linalg.norm(w) * np.linalg.norm(loaded["w"])))
        assert cos >= min_cos

        if qtype in ("Q8_0", "Q4_0"):
            raw = load_gguf(path, dequantize=False)
            assert raw["w"].dtype == np.uint8
            n_blocks = (w.size + 31) // 32
            block_bytes = 34 if qtype == "Q8_0" else 18
            assert raw["w"].nbytes == n_blocks * block_bytes
            assert raw["empty"].nbytes == 0


class TestGGUFValidationAndCorruption:
    def _write_valid(self, path):
        save_gguf(
            path,
            {"a": np.ones((4, 8), dtype=np.float32), "b": np.zeros((4, 8), dtype=np.float32)},
            metadata={"k": "v"},
            quant_type="F32",
        )
        return bytearray(path.read_bytes())

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_gguf(tmp_path / "missing.gguf")

    def test_bad_magic_and_version_raise(self, tmp_path):
        p = tmp_path / "valid.gguf"
        base = self._write_valid(p)

        bad_magic = bytearray(base)
        bad_magic[:4] = b"NOPE"
        p_magic = tmp_path / "bad_magic.gguf"
        p_magic.write_bytes(bad_magic)
        with pytest.raises(ValueError, match="magic"):
            load_gguf(p_magic)

        for ver in (1, 2, 4, 99):
            bad_ver = bytearray(base)
            bad_ver[4:8] = struct.pack("<I", ver)
            p_ver = tmp_path / f"bad_ver_{ver}.gguf"
            p_ver.write_bytes(bad_ver)
            with pytest.raises(ValueError, match="version"):
                load_gguf(p_ver)

    def test_truncated_header_and_data_raise(self, tmp_path):
        p = tmp_path / "valid.gguf"
        base = self._write_valid(p)

        p_short = tmp_path / "short.gguf"
        p_short.write_bytes(base[:10])
        with pytest.raises(ValueError):
            load_gguf(p_short)

        p_trunc = tmp_path / "trunc.gguf"
        p_trunc.write_bytes(base[:-8])
        with pytest.raises(ValueError):
            load_gguf(p_trunc)

    def test_corrupt_counts_types_and_alignment_raise(self, tmp_path):
        p = tmp_path / "valid.gguf"
        base = self._write_valid(p)

        # Corrupt tensor_count
        bad_tc = bytearray(base)
        bad_tc[8:16] = struct.pack("<Q", 10_000_000)
        p_tc = tmp_path / "bad_tc.gguf"
        p_tc.write_bytes(bad_tc)
        with pytest.raises(ValueError):
            load_gguf(p_tc)

        # Invalid alignment metadata (not power of 2)
        p_align = tmp_path / "bad_align.gguf"
        with pytest.raises(ValueError):
            save_gguf(p_align, {"w": np.ones(4, dtype=np.float32)}, metadata={"general.alignment": 24})

        # Craft misaligned offset / overlapping offsets / duplicate names / unknown types
        def build_raw(kv_list, t_list, data_bytes):
            buf = bytearray()
            buf.extend(GGUF_MAGIC)
            buf.extend(struct.pack("<IQQ", 3, len(t_list), len(kv_list)))
            for k, vt, val_bytes in kv_list:
                kb = k.encode("utf-8")
                buf.extend(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt) + val_bytes)
            for name, dims, gt, off in t_list:
                nb = name.encode("utf-8")
                buf.extend(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)))
                if dims:
                    buf.extend(struct.pack(f"<{len(dims)}Q", *dims))
                buf.extend(struct.pack("<IQ", gt, off))
            while len(buf) % 32 != 0:
                buf.append(0)
            buf.extend(data_bytes)
            return bytes(buf)

        # Misaligned offset (offset=4 instead of multiple of 32)
        p_mis = tmp_path / "misaligned.gguf"
        p_mis.write_bytes(build_raw([], [("a", [4], GGMLType.F32, 4)], b"\x00" * 64))
        with pytest.raises(ValueError, match="Misaligned"):
            load_gguf(p_mis)

        # Overlapping offsets (both at 0 with 64 bytes each)
        p_ov = tmp_path / "overlap.gguf"
        p_ov.write_bytes(build_raw([], [("a", [16], GGMLType.F32, 0), ("b", [16], GGMLType.F32, 0)], b"\x00" * 64))
        with pytest.raises(ValueError, match="Overlapping"):
            load_gguf(p_ov)

        # Duplicate tensor name
        p_dup = tmp_path / "dup.gguf"
        p_dup.write_bytes(build_raw([], [("a", [4], GGMLType.F32, 0), ("a", [4], GGMLType.F32, 32)], b"\x00" * 64))
        with pytest.raises(ValueError, match="Duplicate"):
            load_gguf(p_dup)

        # Unknown GGML type
        p_gt = tmp_path / "bad_gt.gguf"
        p_gt.write_bytes(build_raw([], [("a", [4], 999, 0)], b"\x00" * 32))
        with pytest.raises(ValueError, match="Unknown GGML type"):
            load_gguf(p_gt)

        # Unknown KV value type
        p_kv = tmp_path / "bad_kv.gguf"
        p_kv.write_bytes(build_raw([("k", 999, b"\x00\x00\x00\x00")], [], b""))
        with pytest.raises(ValueError, match="Unknown GGUF metadata value type"):
            load_gguf(p_kv)


class TestGGUFConvertersAndModel:
    def test_convert_npz_and_gguf_generic_and_model_checkpoint(self, tmp_path):
        # 1. Generic tensors npz <-> gguf
        npz1 = tmp_path / "gen1.npz"
        gguf1 = tmp_path / "gen1.gguf"
        npz2 = tmp_path / "gen2.npz"
        w1 = np.random.randn(8, 16).astype(np.float32)
        b1 = np.random.randn(16).astype(np.float32)
        np.savez(npz1, weight=w1, bias=b1)

        convert_npz_to_gguf(npz1, gguf1, quant_type="F32")
        convert_gguf_to_npz(gguf1, npz2)
        with np.load(npz2) as d:
            assert np.allclose(d["weight"], w1)
            assert np.allclose(d["bias"], b1)

        # 2. MiniTransformer INT8 .npz -> GGUF -> .npz -> load_pretrained
        np.random.seed(42)
        tok = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz ")
        model = MiniTransformer(
            vocab_size=tok.vocab_size,
            block_size=16,
            n_layer=2,
            n_head=2,
            d_model=16,
            tie_weights=True,
        )
        m_npz = tmp_path / "model_q8.npz"
        m_gguf = tmp_path / "model.gguf"
        m_npz2 = tmp_path / "model_rt.npz"
        model.save(str(m_npz), tokenizer=tok, quantize_int8=True)
        convert_npz_to_gguf(m_npz, m_gguf, quant_type="Q8_0")
        convert_gguf_to_npz(m_gguf, m_npz2)

        reloaded_model, reloaded_tok = MiniTransformer.load_pretrained(str(m_npz2))
        assert reloaded_tok.chars == tok.chars
        x = np.array([[0, 1, 2, 3]], dtype=np.int64)
        cos = float(
            np.dot(model.forward(x).ravel(), reloaded_model.forward(x).ravel())
            / (np.linalg.norm(model.forward(x)) * np.linalg.norm(reloaded_model.forward(x)))
        )
        assert cos > 0.99

    @pytest.mark.parametrize("qtype,min_cos", [("F32", 0.999999), ("F16", 0.9999), ("Q8_0", 0.99), ("Q4_0", 0.92)])
    def test_save_and_load_model_gguf_all_types(self, tmp_path, qtype, min_cos):
        np.random.seed(42)
        tok = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz ")
        model = MiniTransformer(
            vocab_size=tok.vocab_size,
            block_size=32,
            n_layer=2,
            n_head=4,
            n_kv_heads=2,
            d_model=64,
            d_ff=128,
            activation="swiglu",
            norm_type="rmsnorm",
            use_rope=True,
            tie_weights=True,
        )
        x = np.random.randint(0, tok.vocab_size, size=(1, 10))
        orig_logits = model.forward(x)

        out_path = tmp_path / f"mini_{qtype}.gguf"
        save_model_gguf(model, out_path, quant_type=qtype)

        reloaded = load_model_gguf(out_path)
        assert reloaded.tie_weights is True
        assert reloaded.lm_head.params["W"] is reloaded.tok_emb.params["W"]
        assert reloaded.training is False

        new_logits = reloaded.forward(x)
        cos = float(
            np.dot(orig_logits.ravel(), new_logits.ravel())
            / (np.linalg.norm(orig_logits) * np.linalg.norm(new_logits))
        )
        assert cos >= min_cos, f"Logit cosine similarity {cos:.4f} < {min_cos} for {qtype}"

        gen = reloaded.generate_with_cache(tok, prompt="hello", max_new_tokens=6, seed=42)
        assert gen.startswith("hello")

    def test_save_model_gguf_from_already_quantized_model_and_compression(self, tmp_path):
        np.random.seed(7)
        model = MiniTransformer(
            vocab_size=64,
            block_size=32,
            n_layer=2,
            n_head=4,
            d_model=64,
            d_ff=128,
            activation="swiglu",
            norm_type="rmsnorm",
            use_rope=True,
            tie_weights=False,
        )
        f32_path = tmp_path / "m_f32.gguf"
        q8_path = tmp_path / "m_q8.gguf"
        q4_path = tmp_path / "m_q4.gguf"
        save_model_gguf(model, f32_path, quant_type="F32")
        save_model_gguf(model, q8_path, quant_type="Q8_0")
        save_model_gguf(model, q4_path, quant_type="Q4_0")

        assert q8_path.stat().st_size < f32_path.stat().st_size * 0.35
        assert q4_path.stat().st_size < q8_path.stat().st_size * 0.65

        # Also test saving an already QuantizedLinear-wrapped model
        quantize_model(model, bits=8)
        from_q_path = tmp_path / "m_from_q.gguf"
        save_model_gguf(model, from_q_path, quant_type="Q8_0")
        reloaded = load_model_gguf(from_q_path)
        x = np.random.randint(0, 64, size=(1, 8))
        cos = float(
            np.dot(model.forward(x).ravel(), reloaded.forward(x).ravel())
            / (np.linalg.norm(model.forward(x)) * np.linalg.norm(reloaded.forward(x)))
        )
        assert cos > 0.99

    @pytest.mark.parametrize("qtype,min_cos", [("F32", 0.999999), ("Q8_0", 0.99), ("Q4_0", 0.90)])
    @pytest.mark.parametrize("hybrid_mode", ["every", "explicit"])
    def test_save_and_load_model_gguf_hybrid_attention_and_rope_base_roundtrip(
        self, tmp_path, qtype, min_cos, hybrid_mode
    ):
        np.random.seed(123)
        tok = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz ")
        hybrid_kwargs = (
            {"global_attn_every": 2}
            if hybrid_mode == "every"
            else {"global_layers": [0, 3]}
        )
        model = MiniTransformer(
            vocab_size=tok.vocab_size,
            block_size=64,
            n_layer=4,
            n_head=4,
            n_kv_heads=2,
            d_model=32,
            d_ff=64,
            activation="swiglu",
            norm_type="rmsnorm",
            use_rope=True,
            rope_base=50000.0,
            tie_weights=True,
            window_size=16,
            sink_tokens=4,
            **hybrid_kwargs,
        )
        model.eval()
        # T > 2 * window_size (40 > 32)
        x = np.random.randint(0, tok.vocab_size, size=(1, 40))
        orig_logits = model.forward(x)

        out_path = tmp_path / f"hybrid_{hybrid_mode}_{qtype}.gguf"
        save_model_gguf(model, out_path, quant_type=qtype)

        _, meta = load_gguf(out_path, return_metadata=True)
        assert meta["mini_transformer.window_size"] == 16
        assert meta["mini_transformer.sink_tokens"] == 4
        assert meta["mini_transformer.rope_base"] == pytest.approx(50000.0)
        if hybrid_mode == "every":
            assert meta["mini_transformer.global_attn_every"] == 2
        else:
            assert meta["mini_transformer.global_layers"] == [0, 3]

        reloaded = load_model_gguf(out_path)
        assert reloaded.window_size == 16
        assert reloaded.sink_tokens == 4
        assert reloaded.rope_base == pytest.approx(50000.0)
        assert reloaded.tie_weights is True
        assert reloaded.lm_head.params["W"] is reloaded.tok_emb.params["W"]
        assert reloaded.layer_attention_types == model.layer_attention_types
        if hybrid_mode == "every":
            assert reloaded.global_attn_every == 2
            assert reloaded.layer_attention_types == ["swa+sink", "global", "swa+sink", "global"]
        else:
            assert reloaded.global_layers == [0, 3]
            assert reloaded.layer_attention_types == ["global", "swa+sink", "swa+sink", "global"]

        caches = reloaded.init_kv_cache(batch_size=1, max_seq_len=64)
        for l_type, cache in zip(reloaded.layer_attention_types, caches):
            if l_type == "global":
                assert isinstance(cache, KVCache)
            else:
                assert isinstance(cache, RingBufferKVCache)
                assert cache.window_size == 16
                assert cache.sink_tokens == 4

        new_logits = reloaded.forward(x)
        cos = float(
            np.dot(orig_logits.ravel(), new_logits.ravel())
            / (np.linalg.norm(orig_logits) * np.linalg.norm(new_logits))
        )
        assert cos >= min_cos, f"Hybrid GGUF logit cosine {cos:.4f} < {min_cos} for {qtype}/{hybrid_mode}"

        gen_orig = model.generate_with_cache(tok, prompt="abcde", max_new_tokens=6, seed=7)
        gen_new = reloaded.generate_with_cache(tok, prompt="abcde", max_new_tokens=6, seed=7)
        assert gen_new.startswith("abcde")
        if qtype == "F32":
            assert gen_new == gen_orig

    @pytest.mark.parametrize("activation", ["relu", "gelu", "swiglu"])
    @pytest.mark.parametrize("bits", [8, 4])
    @pytest.mark.parametrize("save_qtype", ["F32", "Q8_0"])
    def test_save_model_gguf_quantized_feedforward_and_tied_no_raw_key_leak(
        self, tmp_path, activation, bits, save_qtype
    ):
        np.random.seed(99)
        model = MiniTransformer(
            vocab_size=48,
            block_size=32,
            n_layer=2,
            n_head=4,
            n_kv_heads=2,
            d_model=32,
            d_ff=64,
            activation=activation,
            norm_type="layernorm",
            use_rope=True,
            rope_base=25000.0,
            tie_weights=True,
        )
        model.eval()
        x = np.random.randint(0, 48, size=(1, 12))

        quantize_model(model, bits=bits, group_size=16)
        q_logits = model.forward(x)

        out_path = tmp_path / f"quant_{activation}_b{bits}_{save_qtype}.gguf"
        save_model_gguf(model, out_path, quant_type=save_qtype)

        raw_tensors = load_gguf(out_path, dequantize=True)
        leaked = [
            k
            for k in raw_tensors
            if k.endswith("_W_q")
            or k.endswith("_scales")
            or k.endswith("_b")
            or k.endswith(".W_q")
            or k.endswith(".scales")
        ]
        assert leaked == [], f"Leaked quantized/underscore keys in GGUF: {leaked}"

        reloaded = load_model_gguf(out_path)
        assert reloaded.tie_weights is True
        assert reloaded.lm_head.params["W"] is reloaded.tok_emb.params["W"]
        assert reloaded.rope_base == pytest.approx(25000.0)

        new_logits = reloaded.forward(x)
        cos = float(
            np.dot(q_logits.ravel(), new_logits.ravel())
            / (np.linalg.norm(q_logits) * np.linalg.norm(new_logits))
        )
        assert cos > 0.99

    def test_save_gguf_0d_scalar_and_hybrid_convert_npz_roundtrip(self, tmp_path):
        # 1. 0-D scalar tensor F32 GGUF roundtrip
        scalar_path = tmp_path / "scalar.gguf"
        scalar_val = np.array(3.25, dtype=np.float32)
        save_gguf(scalar_path, {"s": scalar_val, "v": np.array([1.0, 2.0], dtype=np.float32)}, quant_type="F32")
        loaded = load_gguf(scalar_path)
        assert loaded["s"].shape == ()
        assert loaded["s"].dtype == np.float32
        assert float(loaded["s"]) == pytest.approx(3.25)

        # 2. save_model_gguf -> convert_gguf_to_npz -> MiniTransformer.load_pretrained hybrid + rope_base
        np.random.seed(55)
        model = MiniTransformer(
            vocab_size=40,
            block_size=48,
            n_layer=4,
            n_head=4,
            n_kv_heads=2,
            d_model=32,
            d_ff=64,
            activation="swiglu",
            norm_type="rmsnorm",
            use_rope=True,
            rope_base=50000.0,
            tie_weights=True,
            window_size=12,
            global_attn_every=2,
            sink_tokens=3,
        )
        model.eval()
        x = np.random.randint(0, 40, size=(1, 30))
        orig_logits = model.forward(x)

        gguf_path = tmp_path / "hybrid_src.gguf"
        npz_path = tmp_path / "hybrid_conv.npz"
        save_model_gguf(model, gguf_path, quant_type="F32")
        convert_gguf_to_npz(gguf_path, npz_path)

        reloaded = MiniTransformer.load_pretrained(str(npz_path))
        assert reloaded.window_size == 12
        assert reloaded.global_attn_every == 2
        assert reloaded.sink_tokens == 3
        assert reloaded.rope_base == pytest.approx(50000.0)
        assert reloaded.layer_attention_types == ["swa+sink", "global", "swa+sink", "global"]
        assert reloaded.tie_weights is True
        assert reloaded.lm_head.params["W"] is reloaded.tok_emb.params["W"]
        assert np.allclose(reloaded.forward(x), orig_logits, atol=1e-5)
