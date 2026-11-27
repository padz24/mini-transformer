"""
tests_e2e/v070/tier1_feature_coverage/test_t1_hybrid_quant_mmap.py
Tier 1 Feature Coverage: Hybrid Attention + Sinks (F5), INT8/INT4 Quantization & GGUF v3 (F6),
and Zero-Copy mmap SafeTensors (F9).

Covers 15 opaque-box, deterministic tests (5 per feature).
All v0.7.0-only symbols are imported lazily inside test functions.
"""

import gc
import tracemalloc

import numpy as np


# =====================================================================
# F5: Hybrid Attention (SWA + Periodic Global + Attention Sinks) (5 tests)
# =====================================================================


def test_t1_f5_ring_buffer_kv_cache_attention_sinks_pinning():
    """Verify RingBufferKVCache(..., sink_tokens=2) pins initial tokens [0, 1] after > 2*W updates."""
    from mini_transformer.attention import CausalSelfAttention, RingBufferKVCache

    B, n_kv_heads, W, d_k, S = 1, 1, 6, 4, 2
    cache = RingBufferKVCache(
        batch_size=B, n_kv_heads=n_kv_heads, window_size=W, d_k=d_k, sink_tokens=S
    )
    total_pushes = 16  # > 2 * W
    for pos in range(total_pushes):
        k_tok = np.full((B, n_kv_heads, 1, d_k), float(pos), dtype=np.float32)
        v_tok = np.full((B, n_kv_heads, 1, d_k), float(pos * 10), dtype=np.float32)
        cache.update(k_tok, v_tok, global_pos=pos)

    k_view, v_view = cache.get_view()
    assert k_view.shape[2] == S + W
    expected_k = np.array([0.0, 1.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0], dtype=np.float32)
    assert np.allclose(k_view[0, 0, :, 0], expected_k, atol=1e-6)
    assert np.allclose(v_view[0, 0, :, 0], expected_k * 10.0, atol=1e-6)

    # Also verify CausalSelfAttention forward preserves sensitivity to sink token 0 at T=16
    rng = np.random.default_rng(42)
    attn = CausalSelfAttention(d_model=16, n_heads=2, max_seq_len=32, window_size=W, sink_tokens=S)
    x_base = rng.standard_normal((1, 16, 16)).astype(np.float32)
    x_mod_sink = x_base.copy()
    x_mod_sink[0, 0, :] += 5.0
    x_mod_evicted = x_base.copy()
    x_mod_evicted[0, 3, :] += 5.0  # Neither sink (<2) nor in window of pos 15 (15-3 >= 6)

    y_base = attn.forward(x_base)
    y_sink = attn.forward(x_mod_sink)
    y_evicted = attn.forward(x_mod_evicted)

    assert not np.allclose(y_base[:, 15, :], y_sink[:, 15, :], atol=1e-5)
    assert np.allclose(y_base[:, 15, :], y_evicted[:, 15, :], atol=1e-5)


def test_t1_f5_mini_transformer_hybrid_periodic_global_layers(long_context_hybrid_factory):
    """Verify MiniTransformer(window_size=128, global_attn_every=2, sink_tokens=4) exposes hybrid types & caches."""
    from mini_transformer.attention import KVCache, RingBufferKVCache

    model = long_context_hybrid_factory(
        seed=42,
        n_layer=4,
        window_size=128,
        global_attn_every=2,
        sink_tokens=4,
        block_size=8192,
    )

    assert hasattr(model, "layer_attention_types")
    assert list(model.layer_attention_types) == ["swa+sink", "global", "swa+sink", "global"]

    caches = model.init_kv_cache(batch_size=1)
    assert len(caches) == 4
    assert isinstance(caches[0], RingBufferKVCache)
    assert caches[0].sink_tokens == 4
    assert caches[0].window_size == 128
    assert isinstance(caches[1], KVCache)
    assert isinstance(caches[2], RingBufferKVCache)
    assert isinstance(caches[3], KVCache)


def test_t1_f5_mini_transformer_explicit_global_layers_selection(long_context_hybrid_factory):
    """Verify explicit global_layers=[0, 2] overrides global_attn_every cleanly."""
    from mini_transformer.attention import KVCache, RingBufferKVCache

    model = long_context_hybrid_factory(
        seed=42,
        n_layer=4,
        window_size=64,
        global_attn_every=None,
        global_layers=[0, 2],
        sink_tokens=2,
        block_size=512,
    )

    assert list(model.layer_attention_types) == ["global", "swa+sink", "global", "swa+sink"]
    caches = model.init_kv_cache(batch_size=1)
    assert isinstance(caches[0], KVCache)
    assert isinstance(caches[1], RingBufferKVCache)
    assert isinstance(caches[2], KVCache)
    assert isinstance(caches[3], RingBufferKVCache)


def test_t1_f5_long_context_4096_end_to_end_within_ram_budget(
    long_context_hybrid_factory, dummy_tokenizer
):
    """Verify 4,096-token Hybrid Attention forward + generate_with_cache stays finite and < 150 MiB peak delta RAM."""
    model = long_context_hybrid_factory(seed=42)
    model.eval()

    prompt_text = ("1+1=2; " * 600)[:4096]
    prompt_ids = dummy_tokenizer.encode(prompt_text)[:4096]
    assert len(prompt_ids) == 4096

    gc.collect()
    tracemalloc.start()
    try:
        x = np.array([prompt_ids], dtype=np.int64)
        logits = model.forward(x)
        assert logits.shape == (1, 4096, model.vocab_size)
        assert np.all(np.isfinite(logits))

        out_text = model.generate_with_cache(
            tokenizer=dummy_tokenizer,
            prompt=prompt_text,
            max_new_tokens=8,
            temperature=0.0,
            seed=42,
            include_prompt=True,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert isinstance(out_text, str)
    assert len(out_text) >= len(prompt_text)
    assert peak_bytes < 150 * 1024 * 1024, f"Peak traced RAM {peak_bytes / (1024**2):.2f} MiB >= 150 MiB"


def test_t1_f5_hybrid_config_save_load_roundtrip(long_context_hybrid_factory, tmp_path):
    """Verify MiniTransformer save() and load() persist hybrid attention configuration and logits."""
    from mini_transformer.model import MiniTransformer

    model = long_context_hybrid_factory(
        seed=42,
        n_layer=3,
        window_size=64,
        global_attn_every=None,
        global_layers=[1],
        sink_tokens=4,
        block_size=512,
    )
    ckpt_path = str(tmp_path / "hybrid_model.npz")
    model.save(ckpt_path)

    reloaded = MiniTransformer.load_pretrained(ckpt_path)
    assert reloaded.window_size == 64
    assert getattr(reloaded, "sink_tokens", 0) == 4
    assert list(reloaded.layer_attention_types) == ["swa+sink", "global", "swa+sink"]

    model.eval()
    reloaded.eval()
    x = np.array([[0, 4, 8, 12, 16, 20]], dtype=np.int64)
    assert np.allclose(model.forward(x), reloaded.forward(x), atol=1e-6)


# =====================================================================
# F6: INT8/INT4 Quantization & GGUF v3 + Quantized SafeTensors (5 tests)
# =====================================================================


def test_t1_f6_int4_quantize_dequantize_bounded_error():
    """Verify quantize_weights_int4 / dequantize_weights_int4 pack nibbles and reconstruct within error bounds."""
    from mini_transformer.quantization import dequantize_weights_int4, quantize_weights_int4

    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.5, size=(32, 64)).astype(np.float32)

    packed, scales, orig_shape = quantize_weights_int4(w, group_size=32)
    w_rec = dequantize_weights_int4(packed, scales, orig_shape, group_size=32)

    assert orig_shape == (32, 64)
    assert packed.dtype == np.uint8
    assert packed.nbytes < w.nbytes // 4
    assert w_rec.shape == (32, 64)
    assert w_rec.dtype == np.float32

    mae = float(np.mean(np.abs(w_rec - w)))
    assert mae < 0.1 * float(np.std(w))


def test_t1_f6_quantized_linear_int4_int8_accuracy_and_memory():
    """Verify QuantizedLinear.from_linear(bits=4|8) matches Linear forward within tolerance and reduces RAM."""
    from mini_transformer.layers import Linear
    from mini_transformer.quantization import QuantizedLinear

    rng = np.random.default_rng(42)
    lin = Linear(32, 64, bias=True)
    lin.params["W"] = rng.normal(0.0, 0.1, size=(32, 64)).astype(np.float64)
    lin.params["b"] = rng.normal(0.0, 0.05, size=(64,)).astype(np.float64)

    ql8 = QuantizedLinear.from_linear(lin, bits=8, group_size=32)
    ql4 = QuantizedLinear.from_linear(lin, bits=4, group_size=32)

    fp32_bytes = lin.params["W"].astype(np.float32).nbytes
    assert ql8.memory_bytes() < fp32_bytes
    assert ql4.memory_bytes() < ql8.memory_bytes()

    X = rng.standard_normal((2, 4, 32)).astype(np.float32)
    y_ref = lin.forward(X).astype(np.float32)
    y8 = ql8.forward(X)
    y4 = ql4.forward(X)

    assert y8.shape == y_ref.shape and np.all(np.isfinite(y8))
    assert y4.shape == y_ref.shape and np.all(np.isfinite(y4))

    mae8 = float(np.mean(np.abs(y8 - y_ref)))
    mae4 = float(np.mean(np.abs(y4 - y_ref)))
    assert mae8 < 0.02
    assert mae4 < 0.10


def test_t1_f6_quantize_model_int4_int8_finite_inference(tiny_transformer_factory):
    """Verify quantize_model(model, bits=4|8) replaces Linear layers with QuantizedLinear and runs finite inference."""
    from mini_transformer.quantization import QuantizedLinear, quantize_model

    m_ref = tiny_transformer_factory(seed=42, d_model=32, n_head=2, d_ff=64, block_size=32)
    m_int8 = tiny_transformer_factory(seed=42, d_model=32, n_head=2, d_ff=64, block_size=32)
    m_int4 = tiny_transformer_factory(seed=42, d_model=32, n_head=2, d_ff=64, block_size=32)

    quantize_model(m_int8, bits=8, group_size=16)
    quantize_model(m_int4, bits=4, group_size=16)

    assert isinstance(m_int8.blocks[0].attn.q_proj, QuantizedLinear)
    assert isinstance(m_int4.blocks[0].attn.q_proj, QuantizedLinear)

    m_ref.eval()
    m_int8.eval()
    m_int4.eval()
    x = np.array([[1, 4, 9, 12, 15]], dtype=np.int64)

    y_ref = m_ref.forward(x)
    y8 = m_int8.forward(x)
    y4 = m_int4.forward(x)

    assert y8.shape == y_ref.shape and np.all(np.isfinite(y8))
    assert y4.shape == y_ref.shape and np.all(np.isfinite(y4))
    assert float(np.mean(np.abs(y8 - y_ref))) < 0.05
    assert float(np.mean(np.abs(y4 - y_ref))) < 0.25


def test_t1_f6_gguf_v3_all_types_model_and_npz_roundtrip(
    tiny_transformer_factory, tmp_path, temp_gguf_file
):
    """Verify save_gguf/load_gguf (F32, F16, Q8_0, Q4_0), save_model_gguf/load_model_gguf, and npz conversion."""
    from mini_transformer.gguf import (
        convert_gguf_to_npz,
        convert_npz_to_gguf,
        load_gguf,
        load_model_gguf,
        save_gguf,
        save_model_gguf,
    )

    rng = np.random.default_rng(42)
    tensors = {
        "w0": rng.normal(0.0, 0.25, size=(4, 32)).astype(np.float32),
        "w1": rng.normal(0.0, 0.25, size=(16, 32)).astype(np.float32),
    }

    for qtype, tol in (("F32", 0.0), ("F16", 1e-3), ("Q8_0", 2e-2), ("Q4_0", 8e-2)):
        path = str(tmp_path / f"test_{qtype.lower()}.gguf")
        save_gguf(path, tensors, metadata={"quant": qtype}, quant_type=qtype)
        loaded, meta = load_gguf(path, return_metadata=True, dequantize=True)
        assert meta.get("quant") == qtype
        for k, orig in tensors.items():
            assert loaded[k].shape == orig.shape
            if tol == 0.0:
                assert np.array_equal(loaded[k], orig)
            else:
                assert float(np.mean(np.abs(loaded[k] - orig))) < tol

    # Model GGUF roundtrip
    model = tiny_transformer_factory(seed=42, d_model=32, n_head=2, d_ff=64, block_size=32)
    model.eval()
    save_model_gguf(model, str(temp_gguf_file), quant_type="Q8_0")
    reloaded_model = load_model_gguf(str(temp_gguf_file))
    reloaded_model.eval()

    x = np.array([[0, 5, 10, 15]], dtype=np.int64)
    logits_orig = model.forward(x)
    logits_gguf = reloaded_model.forward(x)
    assert logits_gguf.shape == logits_orig.shape and np.all(np.isfinite(logits_gguf))
    assert float(np.mean(np.abs(logits_gguf - logits_orig))) < 0.05

    # NPZ <-> GGUF conversion roundtrip
    npz_in = str(tmp_path / "in.npz")
    gguf_conv = str(tmp_path / "conv.gguf")
    npz_out = str(tmp_path / "out.npz")
    np.savez(npz_in, **tensors)
    convert_npz_to_gguf(npz_in, gguf_conv, quant_type="F32")
    convert_gguf_to_npz(gguf_conv, npz_out)
    with np.load(npz_out) as data_out:
        assert set(data_out.files) == set(tensors.keys())
        for k in tensors:
            assert np.allclose(data_out[k], tensors[k], atol=1e-6)


def test_t1_f6_quantized_safetensors_roundtrip(temp_safetensors_file):
    """Verify save_quantized_safetensors / load_quantized_safetensors roundtrip."""
    from mini_transformer.safetensors import load_quantized_safetensors, save_quantized_safetensors

    rng = np.random.default_rng(42)
    tensors = {
        "proj.weight": rng.normal(0.0, 0.25, size=(16, 32)).astype(np.float32),
        "proj.bias": rng.normal(0.0, 0.05, size=(32,)).astype(np.float32),
    }

    save_quantized_safetensors(
        str(temp_safetensors_file),
        tensors,
        bits=4,
        group_size=16,
        metadata={"format": "quant-st"},
    )
    loaded = load_quantized_safetensors(str(temp_safetensors_file), dequantize=True)

    assert set(loaded.keys()) == set(tensors.keys())
    assert float(np.mean(np.abs(loaded["proj.weight"] - tensors["proj.weight"]))) < 0.08
    assert np.allclose(loaded["proj.bias"], tensors["proj.bias"], atol=1e-6)


# =====================================================================
# F9: Zero-Copy mmap SafeTensors (5 tests)
# =====================================================================


def test_t1_f9_mmap_load_readonly_and_bit_exact_with_standard(temp_safetensors_file):
    """Verify load_safetensors(path, mmap=True) returns read-only views bit-exact with mmap=False."""
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    rng = np.random.default_rng(42)
    tensors = {f"w_{i}": rng.standard_normal((32, 32)).astype(np.float32) for i in range(6)}
    save_safetensors(str(temp_safetensors_file), tensors)

    loaded_std = load_safetensors(str(temp_safetensors_file), mmap=False)
    loaded_mmap = load_safetensors(str(temp_safetensors_file), mmap=True)

    assert set(loaded_mmap.keys()) == set(loaded_std.keys())
    for k in tensors:
        assert loaded_mmap[k].flags.writeable is False
        assert np.array_equal(loaded_mmap[k], loaded_std[k])


def test_t1_f9_default_mmap_false_returns_writeable_arrays(temp_safetensors_file):
    """Verify default load_safetensors(path) (mmap=False) returns writeable NumPy arrays."""
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    tensors = {"w": np.ones((8, 8), dtype=np.float32)}
    save_safetensors(str(temp_safetensors_file), tensors)

    loaded = load_safetensors(str(temp_safetensors_file))
    assert loaded["w"].flags.writeable is True
    loaded["w"][0, 0] = 42.0
    assert loaded["w"][0, 0] == 42.0


def test_t1_f9_open_safetensors_context_manager_lifecycle(temp_safetensors_file):
    """Verify open_safetensors(path) context manager reads tensors cleanly and closes on exit."""
    from mini_transformer.safetensors import open_safetensors, save_safetensors

    rng = np.random.default_rng(42)
    tensors = {
        "a": rng.standard_normal((16, 16)).astype(np.float32),
        "b": rng.integers(-10, 10, size=(8, 8), dtype=np.int32),
    }
    save_safetensors(str(temp_safetensors_file), tensors, metadata={"stage": "mmap-ctx"})

    with open_safetensors(str(temp_safetensors_file)) as st:
        keys = list(st.keys()) if hasattr(st, "keys") else list(st.tensors.keys())
        assert set(keys) == set(tensors.keys())
        for k, expected in tensors.items():
            arr = st[k] if hasattr(st, "__getitem__") else st.tensors[k]
            assert np.array_equal(arr, expected)
            assert arr.flags.writeable is False

    # Re-opening immediately confirms file descriptor / mmap handle closed cleanly
    with open_safetensors(str(temp_safetensors_file)) as st_again:
        arr_a = st_again["a"] if hasattr(st_again, "__getitem__") else st_again.tensors["a"]
        assert np.array_equal(arr_a, tensors["a"])


def test_t1_f9_mmap_with_metadata_and_multiple_dtypes(temp_safetensors_file):
    """Verify mmap=True works with return_metadata=True across F32, F16, I8, and U8 dtypes."""
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    rng = np.random.default_rng(42)
    tensors = {
        "f32": rng.standard_normal((16, 16)).astype(np.float32),
        "f16": rng.standard_normal((16, 16)).astype(np.float16),
        "i8": rng.integers(-128, 128, size=(16, 16), dtype=np.int8),
        "u8": rng.integers(0, 256, size=(16, 16), dtype=np.uint8),
    }
    meta = {"arch": "mini-transformer", "version": "0.7.0"}
    save_safetensors(str(temp_safetensors_file), tensors, metadata=meta)

    loaded, loaded_meta = load_safetensors(
        str(temp_safetensors_file), return_metadata=True, mmap=True
    )
    assert loaded_meta == meta
    for k, expected in tensors.items():
        assert loaded[k].dtype == expected.dtype
        assert loaded[k].flags.writeable is False
        assert np.array_equal(loaded[k], expected)


def test_t1_f9_mmap_lower_initial_copy_allocation_than_standard(tmp_path):
    """Verify mmap=True incurs lower Python/NumPy copy memory allocation than mmap=False on multi-MB bundles."""
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    rng = np.random.default_rng(42)
    # 6 tensors * (512, 512) float32 = 6 MiB payload
    tensors = {f"big_{i}": rng.standard_normal((512, 512)).astype(np.float32) for i in range(6)}
    st_path = str(tmp_path / "multi_mb.safetensors")
    save_safetensors(st_path, tensors)

    gc.collect()
    tracemalloc.start()
    loaded_std = load_safetensors(st_path, mmap=False)
    _, peak_std = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del loaded_std

    gc.collect()
    tracemalloc.start()
    loaded_mmap = load_safetensors(st_path, mmap=True)
    _, peak_mmap = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del loaded_mmap

    assert peak_std > 4 * 1024 * 1024
    assert peak_mmap < 0.25 * peak_std, (
        f"Expected mmap peak {peak_mmap} B << standard peak {peak_std} B"
    )
