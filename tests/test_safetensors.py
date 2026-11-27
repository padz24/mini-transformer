"""
Unit and Integration Test Suite for Pure-Python/NumPy SafeTensors Reader, Writer, and Importer.
Covers Milestone 4 (Ecosystem Interoperability):
1. Save and load roundtrip across supported dtypes (F32, F16, F64, BF16, I8, U8, I32, I64, BOOL)
2. Binary header structure (<Q length, UTF-8 JSON, data_offsets, __metadata__)
3. Zero-element and scalar tensors
4. Validation and error handling (empty, truncated, corrupt header, OOB offsets, bad dtype)
5. Model weight conversion (convert_safetensors_to_npz) with 2D linear transposition,
   embedding/norm preservation, Llama-style mapping, and MiniTransformer.load_pretrained integration.
"""

import json
import struct
import subprocess
import sys
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer
from mini_transformer.tokenizer import CharacterTokenizer
from mini_transformer.safetensors import (
    bfloat16_to_float32,
    convert_safetensors_to_npz,
    float32_to_bfloat16,
    load_safetensors,
    main as safetensors_cli_main,
    save_safetensors,
)


class TestSafeTensorsRoundtrip:
    def test_save_and_load_all_standard_dtypes(self, tmp_path):
        tensors = {
            "f32": np.array([[1.5, -2.25], [3.0, 0.0]], dtype=np.float32),
            "f16": np.array([1.0, -0.5, 4.25], dtype=np.float16),
            "f64": np.array([3.141592653589793, -1e-8], dtype=np.float64),
            "i8": np.array([-128, 0, 127], dtype=np.int8),
            "u8": np.array([0, 42, 255], dtype=np.uint8),
            "i32": np.array([-100000, 0, 100000], dtype=np.int32),
            "i64": np.array([-(10**12), 0, 10**12], dtype=np.int64),
            "b": np.array([[True, False], [False, True]], dtype=bool),
        }
        path = tmp_path / "all_dtypes.safetensors"
        save_safetensors(path, tensors)
        loaded = load_safetensors(path)

        assert set(loaded.keys()) == set(tensors.keys())
        for name, orig in tensors.items():
            assert loaded[name].dtype == orig.dtype
            assert loaded[name].shape == orig.shape
            assert np.array_equal(loaded[name], orig)
            assert loaded[name].flags.writeable

    def test_bfloat16_save_and_load_conversion(self, tmp_path):
        orig = np.array([[1.0, -2.5], [0.125, 16.0]], dtype=np.float32)
        u16 = float32_to_bfloat16(orig)
        expected_f32 = bfloat16_to_float32(u16)

        path = tmp_path / "bf16.safetensors"
        save_safetensors(path, {"bf16_w": orig}, dtypes={"bf16_w": "BF16"})

        with open(path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
        assert header["bf16_w"]["dtype"] == "BF16"
        assert header["bf16_w"]["data_offsets"] == [0, 8]

        loaded = load_safetensors(path)
        assert loaded["bf16_w"].dtype == np.float32
        assert loaded["bf16_w"].shape == orig.shape
        assert np.array_equal(loaded["bf16_w"], expected_f32)

    def test_header_structure_and_metadata_preservation(self, tmp_path):
        tensors = {
            "a": np.arange(6, dtype=np.float32).reshape(2, 3),
            "b": np.ones((4,), dtype=np.int32),
        }
        metadata = {"format": "pt", "author": "mini-transformer", "version": "0.6.0"}
        path = tmp_path / "meta.safetensors"
        save_safetensors(path, tensors, metadata=metadata)

        with open(path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))

        assert header["__metadata__"] == metadata
        assert header["a"]["dtype"] == "F32"
        assert header["a"]["shape"] == [2, 3]
        assert header["a"]["data_offsets"] == [0, 24]
        assert header["b"]["dtype"] == "I32"
        assert header["b"]["shape"] == [4]
        assert header["b"]["data_offsets"] == [24, 40]

        loaded, loaded_meta = load_safetensors(path, return_metadata=True)
        assert loaded_meta == metadata
        assert np.array_equal(loaded["a"], tensors["a"])
        assert np.array_equal(loaded["b"], tensors["b"])

    def test_zero_element_and_scalar_tensors(self, tmp_path):
        tensors = {
            "empty_2d": np.zeros((0, 16), dtype=np.float32),
            "scalar_f32": np.array(42.5, dtype=np.float32),
        }
        path = tmp_path / "edge_shapes.safetensors"
        save_safetensors(path, tensors)
        loaded = load_safetensors(path)

        assert loaded["empty_2d"].shape == (0, 16)
        assert loaded["empty_2d"].dtype == np.float32
        assert loaded["scalar_f32"].shape == ()
        assert float(loaded["scalar_f32"]) == pytest.approx(42.5)


class TestSafeTensorsErrorHandling:
    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_safetensors(tmp_path / "does_not_exist.safetensors")

    def test_empty_and_short_file_raises_value_error(self, tmp_path):
        empty = tmp_path / "empty.safetensors"
        empty.write_bytes(b"")
        with pytest.raises(ValueError):
            load_safetensors(empty)

        short = tmp_path / "short.safetensors"
        short.write_bytes(b"\x01\x02\x03\x04")
        with pytest.raises(ValueError):
            load_safetensors(short)

    def test_corrupted_header_size_or_json_raises(self, tmp_path):
        bad_len = tmp_path / "bad_len.safetensors"
        bad_len.write_bytes(struct.pack("<Q", 999999) + b"{}")
        with pytest.raises(ValueError):
            load_safetensors(bad_len)

        zero_len = tmp_path / "zero_len.safetensors"
        zero_len.write_bytes(struct.pack("<Q", 0) + b"abcd")
        with pytest.raises(ValueError):
            load_safetensors(zero_len)

        bad_json = tmp_path / "bad_json.safetensors"
        payload = b"{not valid json"
        bad_json.write_bytes(struct.pack("<Q", len(payload)) + payload)
        with pytest.raises(ValueError):
            load_safetensors(bad_json)

    def test_out_of_bounds_offsets_and_byte_mismatch_raises(self, tmp_path):
        oob = tmp_path / "oob.safetensors"
        meta = {"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 1024]}}
        meta_bytes = json.dumps(meta).encode("utf-8")
        oob.write_bytes(struct.pack("<Q", len(meta_bytes)) + meta_bytes + b"\x00" * 16)
        with pytest.raises(ValueError):
            load_safetensors(oob)

        mismatch = tmp_path / "mismatch.safetensors"
        meta2 = {"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 8]}}
        meta2_bytes = json.dumps(meta2).encode("utf-8")
        mismatch.write_bytes(struct.pack("<Q", len(meta2_bytes)) + meta2_bytes + b"\x00" * 16)
        with pytest.raises(ValueError):
            load_safetensors(mismatch)

    def test_unknown_dtype_raises_value_error(self, tmp_path):
        bad_dt = tmp_path / "bad_dtype.safetensors"
        meta = {"w": {"dtype": "FLOAT128", "shape": [2], "data_offsets": [0, 32]}}
        meta_bytes = json.dumps(meta).encode("utf-8")
        bad_dt.write_bytes(struct.pack("<Q", len(meta_bytes)) + meta_bytes + b"\x00" * 32)
        with pytest.raises(ValueError):
            load_safetensors(bad_dt)

    def test_unsupported_numpy_dtype_on_save_raises(self, tmp_path):
        with pytest.raises(ValueError):
            save_safetensors(tmp_path / "c64.safetensors", {"c": np.array([1 + 2j], dtype=np.complex64)})

    def test_overlapping_and_aliased_offsets_raise_value_error(self, tmp_path):
        # Overlapping: [0, 16] and [8, 24]
        overlap_path = tmp_path / "overlap.safetensors"
        header_overlap = {
            "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]},
        }
        hb = json.dumps(header_overlap).encode("utf-8")
        overlap_path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 24)
        with pytest.raises(ValueError, match="Overlapping or aliased data_offsets"):
            load_safetensors(overlap_path)

        # Aliased: [0, 16] and [0, 16]
        aliased_path = tmp_path / "aliased.safetensors"
        header_aliased = {
            "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "b": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        }
        hb2 = json.dumps(header_aliased).encode("utf-8")
        aliased_path.write_bytes(struct.pack("<Q", len(hb2)) + hb2 + b"\x00" * 16)
        with pytest.raises(ValueError, match="Overlapping or aliased data_offsets"):
            load_safetensors(aliased_path)

        # Out-of-order non-overlapping [16, 32] and [0, 16] + empty [0, 0] is valid
        valid_path = tmp_path / "out_of_order_valid.safetensors"
        header_valid = {
            "empty1": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
            "empty2": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
            "second": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]},
            "first": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        }
        hb3 = json.dumps(header_valid).encode("utf-8")
        data = np.array([1.0, 2.0, 3.0, 4.0], dtype="<f4").tobytes()
        valid_path.write_bytes(struct.pack("<Q", len(hb3)) + hb3 + data)
        loaded = load_safetensors(valid_path)
        assert np.allclose(loaded["first"], [1.0, 2.0])
        assert np.allclose(loaded["second"], [3.0, 4.0])
        assert loaded["empty1"].shape == (0,)

    def test_bool_in_shape_or_offsets_raises_value_error(self, tmp_path):
        bool_shape = tmp_path / "bool_shape.safetensors"
        hb = json.dumps({"w": {"dtype": "F32", "shape": [True, 2], "data_offsets": [0, 8]}}).encode("utf-8")
        bool_shape.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 8)
        with pytest.raises(ValueError):
            load_safetensors(bool_shape)

        bool_offsets = tmp_path / "bool_offsets.safetensors"
        hb2 = json.dumps({"w": {"dtype": "U8", "shape": [1], "data_offsets": [False, True]}}).encode("utf-8")
        bool_offsets.write_bytes(struct.pack("<Q", len(hb2)) + hb2 + b"\x00")
        with pytest.raises(ValueError):
            load_safetensors(bool_offsets)

    def test_invalid_metadata_raises_value_error(self, tmp_path):
        bad_meta_str = tmp_path / "bad_meta_str.safetensors"
        hb = json.dumps({"__metadata__": "invalid_string"}).encode("utf-8")
        bad_meta_str.write_bytes(struct.pack("<Q", len(hb)) + hb)
        with pytest.raises(ValueError):
            load_safetensors(bad_meta_str)

        bad_meta_val = tmp_path / "bad_meta_val.safetensors"
        hb2 = json.dumps({"__metadata__": {"count": 123}}).encode("utf-8")
        bad_meta_val.write_bytes(struct.pack("<Q", len(hb2)) + hb2)
        with pytest.raises(ValueError):
            load_safetensors(bad_meta_val)


class TestConvertSafeTensorsToNpz:
    def test_linear_weight_transposed_and_embedding_norm_preserved(self, tmp_path):
        np.random.seed(0)
        tensors = {
            "model.embed_tokens.weight": np.random.randn(32, 16).astype(np.float32),
            "layers.0.linear.weight": np.random.randn(24, 16).astype(np.float32),
            "layers.0.linear.bias": np.random.randn(24).astype(np.float32),
            "model.norm.weight": np.ones((16,), dtype=np.float32),
        }
        st_path = tmp_path / "weights.safetensors"
        npz_path = tmp_path / "weights.npz"
        save_safetensors(st_path, tensors)
        convert_safetensors_to_npz(str(st_path), str(npz_path))

        loaded = np.load(npz_path)
        assert loaded["param_tok_emb.W"].shape == (32, 16)
        assert np.allclose(loaded["param_tok_emb.W"], tensors["model.embed_tokens.weight"])
        assert loaded["param_layers.0.linear.weight"].shape == (16, 24)
        assert np.allclose(loaded["param_layers.0.linear.weight"], tensors["layers.0.linear.weight"].T)
        assert loaded["param_layers.0.linear.bias"].shape == (24,)
        assert loaded["param_ln_f.gamma"].shape == (16,)

    def test_llama_layout_converts_and_loads_into_minitransformer(self, tmp_path):
        np.random.seed(7)
        vocab_size, d_model, d_ff, n_head = 16, 8, 16, 2
        llama_tensors = {
            "model.embed_tokens.weight": np.random.randn(vocab_size, d_model).astype(np.float32) * 0.1,
            "model.layers.0.input_layernorm.weight": np.ones(d_model, dtype=np.float32),
            "model.layers.0.self_attn.q_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.k_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.v_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.o_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.post_attention_layernorm.weight": np.ones(d_model, dtype=np.float32),
            "model.layers.0.mlp.gate_proj.weight": np.random.randn(d_ff, d_model).astype(np.float32) * 0.1,
            "model.layers.0.mlp.up_proj.weight": np.random.randn(d_ff, d_model).astype(np.float32) * 0.1,
            "model.layers.0.mlp.down_proj.weight": np.random.randn(d_model, d_ff).astype(np.float32) * 0.1,
            "model.norm.weight": np.ones(d_model, dtype=np.float32),
            "lm_head.weight": np.random.randn(vocab_size, d_model).astype(np.float32) * 0.1,
        }
        tok = CharacterTokenizer(chars=[chr(ord("a") + i) for i in range(vocab_size)])
        st_path = tmp_path / "llama.safetensors"
        npz_path = tmp_path / "llama.npz"
        save_safetensors(st_path, llama_tensors)
        convert_safetensors_to_npz(
            str(st_path),
            str(npz_path),
            config={"block_size": 32, "n_head": n_head, "n_kv_heads": n_head, "use_rope": True},
            tokenizer_meta=tok.to_dict(),
        )

        model, loaded_tok = MiniTransformer.load_pretrained(str(npz_path))
        assert model.vocab_size == vocab_size
        assert model.d_model == d_model
        assert model.activation == "swiglu"
        assert model.norm_type == "rmsnorm"
        assert np.allclose(model.lm_head.params["W"], llama_tensors["lm_head.weight"].T)
        assert np.allclose(
            model.blocks[0].ffn.w_gate.params["W"],
            llama_tensors["model.layers.0.mlp.gate_proj.weight"].T,
        )

        x = np.array([[0, 1, 2]], dtype=np.int64)
        logits = model.forward(x)
        assert logits.shape == (1, 3, vocab_size)
        assert np.all(np.isfinite(logits))
        assert loaded_tok.vocab_size == vocab_size

    def test_mlp_fc1_fc2_mapped_and_loaded_into_minitransformer(self, tmp_path):
        np.random.seed(11)
        vocab_size, d_model, d_ff, n_head = 16, 8, 24, 2
        tensors = {
            "model.embed_tokens.weight": np.random.randn(vocab_size, d_model).astype(np.float32) * 0.1,
            "model.layers.0.input_layernorm.weight": np.ones(d_model, dtype=np.float32),
            "model.layers.0.input_layernorm.bias": np.zeros(d_model, dtype=np.float32),
            "model.layers.0.self_attn.q_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.k_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.v_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.o_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.post_attention_layernorm.weight": np.ones(d_model, dtype=np.float32),
            "model.layers.0.post_attention_layernorm.bias": np.zeros(d_model, dtype=np.float32),
            "model.layers.0.mlp.fc1.weight": np.random.randn(d_ff, d_model).astype(np.float32) * 0.1,
            "model.layers.0.mlp.fc1.bias": np.random.randn(d_ff).astype(np.float32) * 0.1,
            "model.layers.0.mlp.fc2.weight": np.random.randn(d_model, d_ff).astype(np.float32) * 0.1,
            "model.layers.0.mlp.fc2.bias": np.random.randn(d_model).astype(np.float32) * 0.1,
            "model.norm.weight": np.ones(d_model, dtype=np.float32),
            "model.norm.bias": np.zeros(d_model, dtype=np.float32),
            "lm_head.weight": np.random.randn(vocab_size, d_model).astype(np.float32) * 0.1,
        }
        st_path = tmp_path / "fc_mlp.safetensors"
        npz_path = tmp_path / "fc_mlp.npz"
        save_safetensors(st_path, tensors)
        convert_safetensors_to_npz(str(st_path), str(npz_path))

        model = MiniTransformer.load_pretrained(str(npz_path))
        assert model.activation == "relu"
        assert model.d_ff == d_ff
        assert np.allclose(model.blocks[0].ffn.fc1.params["W"], tensors["model.layers.0.mlp.fc1.weight"].T)
        assert np.allclose(model.blocks[0].ffn.fc1.params["b"], tensors["model.layers.0.mlp.fc1.bias"])
        assert np.allclose(model.blocks[0].ffn.fc2.params["W"], tensors["model.layers.0.mlp.fc2.weight"].T)
        assert np.allclose(model.blocks[0].ffn.fc2.params["b"], tensors["model.layers.0.mlp.fc2.bias"])

    def test_gqa_n_kv_heads_inferred_without_explicit_config(self, tmp_path):
        np.random.seed(13)
        vocab_size, d_model, kv_dim, d_ff = 20, 16, 8, 32
        gqa_tensors = {
            "model.embed_tokens.weight": np.random.randn(vocab_size, d_model).astype(np.float32) * 0.1,
            "model.layers.0.input_layernorm.weight": np.ones(d_model, dtype=np.float32),
            "model.layers.0.self_attn.q_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.k_proj.weight": np.random.randn(kv_dim, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.v_proj.weight": np.random.randn(kv_dim, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.o_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.post_attention_layernorm.weight": np.ones(d_model, dtype=np.float32),
            "model.layers.0.mlp.gate_proj.weight": np.random.randn(d_ff, d_model).astype(np.float32) * 0.1,
            "model.layers.0.mlp.up_proj.weight": np.random.randn(d_ff, d_model).astype(np.float32) * 0.1,
            "model.layers.0.mlp.down_proj.weight": np.random.randn(d_model, d_ff).astype(np.float32) * 0.1,
            "model.norm.weight": np.ones(d_model, dtype=np.float32),
            "lm_head.weight": np.random.randn(vocab_size, d_model).astype(np.float32) * 0.1,
        }
        st_path = tmp_path / "gqa.safetensors"
        npz_path = tmp_path / "gqa.npz"
        save_safetensors(st_path, gqa_tensors)
        convert_safetensors_to_npz(str(st_path), str(npz_path))

        model = MiniTransformer.load_pretrained(str(npz_path))
        assert model.n_head == 8
        assert model.n_kv_heads == 4
        assert np.allclose(
            model.blocks[0].attn.k_proj.params["W"],
            gqa_tensors["model.layers.0.self_attn.k_proj.weight"].T,
        )
        assert np.allclose(
            model.blocks[0].attn.v_proj.params["W"],
            gqa_tensors["model.layers.0.self_attn.v_proj.weight"].T,
        )
        logits = model.forward(np.array([[0, 1, 2]], dtype=np.int64))
        assert logits.shape == (1, 3, vocab_size)
        assert np.all(np.isfinite(logits))

    def test_no_forbidden_imports(self):
        for forbidden in ("safetensors", "torch", "tensorflow", "jax"):
            assert forbidden not in sys.modules


class TestSafeTensorsCLI:
    def test_cli_module_execution_and_config_override(self, tmp_path):
        np.random.seed(7)
        vocab_size, d_model, d_ff = 16, 8, 16
        tensors = {
            "model.embed_tokens.weight": np.random.randn(vocab_size, d_model).astype(np.float32) * 0.1,
            "model.layers.0.input_layernorm.weight": np.ones(d_model, dtype=np.float32),
            "model.layers.0.self_attn.q_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.k_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.v_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.o_proj.weight": np.random.randn(d_model, d_model).astype(np.float32) * 0.1,
            "model.layers.0.post_attention_layernorm.weight": np.ones(d_model, dtype=np.float32),
            "model.layers.0.mlp.gate_proj.weight": np.random.randn(d_ff, d_model).astype(np.float32) * 0.1,
            "model.layers.0.mlp.up_proj.weight": np.random.randn(d_ff, d_model).astype(np.float32) * 0.1,
            "model.layers.0.mlp.down_proj.weight": np.random.randn(d_model, d_ff).astype(np.float32) * 0.1,
            "model.norm.weight": np.ones(d_model, dtype=np.float32),
            "lm_head.weight": np.random.randn(vocab_size, d_model).astype(np.float32) * 0.1,
        }
        st_path = tmp_path / "cli_model.safetensors"
        npz_path = tmp_path / "cli_model.npz"
        cfg_path = tmp_path / "override.json"
        cfg_path.write_text(json.dumps({"block_size": 64, "window_size": 32}), encoding="utf-8")
        save_safetensors(st_path, tensors)

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mini_transformer.safetensors",
                "--input",
                str(st_path),
                "--output",
                str(npz_path),
                "--config",
                str(cfg_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}"
        assert npz_path.exists()

        model = MiniTransformer.load_pretrained(str(npz_path))
        assert model.block_size == 64
        assert model.window_size == 32

    def test_cli_inline_json_and_invalid_config(self, tmp_path):
        st_path = tmp_path / "small.safetensors"
        npz_path = tmp_path / "small.npz"
        save_safetensors(st_path, {"tok_emb.W": np.zeros((8, 4), dtype=np.float32)})

        rc = safetensors_cli_main(
            ["--input", str(st_path), "--output", str(npz_path), "--config", '{"block_size": 32}']
        )
        assert rc == 0
        with np.load(npz_path) as data:
            cfg = json.loads(str(data["__config__"].item()))
            assert cfg["block_size"] == 32

        with pytest.raises(ValueError, match="JSON object"):
            safetensors_cli_main(
                ["--input", str(st_path), "--output", str(npz_path), "--config", "[1, 2, 3]"]
            )
