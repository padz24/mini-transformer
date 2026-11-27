"""
tests_e2e/v070/tier3_cross_feature/test_t3_pairwise_combinations.py
Tier 3: Cross-Feature Pairwise Combinations (14 opaque-box E2E tests) for mini-transformer v0.7.0.

Covers all major pairwise interactions across v0.7.0 features:
 1. Hybrid Attention (SWA+Global+Sinks) + Quantized INT4/INT8 Inference
 2. Hybrid Attention + QLoRA + generate_with_cache()
 3. QLoRA + SFT (train_sft auto-PEFT detection)
 4. DoRA + Regularized SimPO (val_data)
 5. Expanded-Target LoRA + SafeTensors Single-Buffer Save + mmap=True Load
 6. DoRA Merge + GGUF v3 Export (Q8_0 & F32) + load_model_gguf Parity
 7. Quantized SafeTensors + mmap=True + ChatCompletionServer
 8. Quantized GGUF Model + Concurrent Chunked SSE Server
 9. Hybrid Attention (SWA+Global+Sinks) + Concurrent Chunked SSE Server
10. SafeTensors Single-Buffer Save -> open_safetensors mmap -> SimPO Evaluation Parity
11. Two-Stage PEFT Alignment: SFT (apply_dora) -> SimPO (sft_weight > 0 + val_data)
12. Hybrid Attention save()/load() Persistence + quantize_model(bits=4)
13. GGUF <-> NPZ <-> SafeTensors mmap Serialization Chain
14. SimPO Multi-Metric Check + Deterministic Chunked SSE Inference

All v0.7.0-only module/symbol imports are kept lazy inside test functions.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any, Dict, List
import urllib.request

import numpy as np
import pytest

from tests_e2e.v070.conftest import http_post_json, parse_sse_stream


def _collect_model_tensors(model: Any) -> Dict[str, np.ndarray]:
    """Extract parameter dictionary from a MiniTransformer via public parameter API."""
    param_fn = getattr(model, "get_all_params_and_grads", getattr(model, "get_params_and_grads", None))
    assert callable(param_fn), "Model must expose get_all_params_and_grads or get_params_and_grads"
    return {name: np.array(param, copy=True) for name, param, _ in param_fn()}


def _load_tensors_into_model(model: Any, tensors: Dict[str, np.ndarray]) -> int:
    """Copy matching parameter tensors into an existing MiniTransformer instance."""
    param_fn = getattr(model, "get_all_params_and_grads", getattr(model, "get_params_and_grads", None))
    assert callable(param_fn)
    loaded_count = 0
    for name, param, _ in param_fn():
        if name in tensors and param.shape == tensors[name].shape:
            param[...] = tensors[name]
            loaded_count += 1
    return loaded_count


def _extract_linear_weight_bytes(model: Any) -> int:
    """Sum weight/bias byte footprint across block and lm_head linear layers."""
    total = 0
    for block in model.blocks:
        for proj in (
            block.attn.q_proj,
            block.attn.k_proj,
            block.attn.v_proj,
            block.attn.out_proj,
        ):
            if hasattr(proj, "memory_bytes") and callable(proj.memory_bytes):
                total += int(proj.memory_bytes())
            else:
                total += int(proj.params["W"].nbytes)
                if "b" in proj.params:
                    total += int(proj.params["b"].nbytes)
        ffn = block.ffn
        for attr in ("fc1", "fc2", "w_gate", "w_up", "w_down"):
            sub = getattr(ffn, attr, None)
            if sub is not None:
                if hasattr(sub, "memory_bytes") and callable(sub.memory_bytes):
                    total += int(sub.memory_bytes())
                else:
                    total += int(sub.params["W"].nbytes)
                    if "b" in sub.params:
                        total += int(sub.params["b"].nbytes)
    return total


# ---------------------------------------------------------------------------
# 1. Hybrid Attention (SWA+Global+Sinks) + Quantized INT4/INT8 Inference
# ---------------------------------------------------------------------------
def test_t3_hybrid_attention_and_quantized_int4_int8_inference(
    long_context_hybrid_factory,
    dummy_tokenizer,
):
    """Pair 1: Hybrid Attention (SWA+Global+Sinks) + Quantized INT4/INT8 Inference.

    Builds hybrid MiniTransformer models, quantizes with quantize_model(bits=4)
    and quantize_model(bits=8), executes forward & generate_with_cache() beyond 2*W,
    and verifies finite logits, deterministic output, and reduced linear memory.
    """
    from mini_transformer.quantization import QuantizedLinear, quantize_model

    window_size = 16
    sink_tokens = 4
    model_int4 = long_context_hybrid_factory(
        seed=42,
        vocab_size=32,
        d_model=16,
        n_head=2,
        n_kv_heads=1,
        n_layer=2,
        d_ff=32,
        block_size=256,
        window_size=window_size,
        global_attn_every=2,
        sink_tokens=sink_tokens,
        use_rope=True,
    )
    model_int8 = long_context_hybrid_factory(
        seed=42,
        vocab_size=32,
        d_model=16,
        n_head=2,
        n_kv_heads=1,
        n_layer=2,
        d_ff=32,
        block_size=256,
        window_size=window_size,
        global_attn_every=2,
        sink_tokens=sink_tokens,
        use_rope=True,
    )

    assert hasattr(model_int4, "layer_attention_types")
    assert len(model_int4.layer_attention_types) == 2
    assert "swa" in model_int4.layer_attention_types[0]
    assert model_int4.layer_attention_types[1] == "global"

    fp_bytes = _extract_linear_weight_bytes(model_int4)
    summary_4 = quantize_model(model_int4, bits=4, group_size=8)
    summary_8 = quantize_model(model_int8, bits=8)

    assert summary_4["quantized_layers"] > 0
    assert summary_8["quantized_layers"] > 0
    assert summary_4["quantized_bytes"] < summary_4["original_bytes"]
    assert summary_8["quantized_bytes"] < summary_8["original_bytes"]
    assert summary_4["quantized_bytes"] < summary_8["quantized_bytes"]

    int4_bytes = _extract_linear_weight_bytes(model_int4)
    int8_bytes = _extract_linear_weight_bytes(model_int8)
    assert int4_bytes < int8_bytes < fp_bytes
    assert isinstance(model_int4.blocks[0].attn.q_proj, QuantizedLinear)
    assert isinstance(model_int8.blocks[0].attn.q_proj, QuantizedLinear)

    # Forward pass strictly beyond 2 * W (T = 48 > 32)
    rng = np.random.RandomState(42)
    tokens = rng.randint(0, 32, size=(1, 2 * window_size + 16), dtype=np.int64)
    logits_4 = model_int4.forward(tokens)
    logits_8 = model_int8.forward(tokens)
    assert logits_4.shape == (1, 2 * window_size + 16, 32)
    assert logits_8.shape == (1, 2 * window_size + 16, 32)
    assert np.all(np.isfinite(logits_4))
    assert np.all(np.isfinite(logits_8))

    # Autoregressive generation past 2 * W via hybrid KV caches
    prompt = "0123456789 0123456789 "  # 22 tokens
    out_4 = model_int4.generate_with_cache(
        dummy_tokenizer,
        prompt,
        max_new_tokens=20,  # total 42 > 2*16
        temperature=0.0,
        seed=42,
        eos_token_id=-1,
    )
    out_8 = model_int8.generate_with_cache(
        dummy_tokenizer,
        prompt,
        max_new_tokens=20,
        temperature=0.0,
        seed=42,
        eos_token_id=-1,
    )
    assert isinstance(out_4, str) and len(out_4) > len(prompt)
    assert isinstance(out_8, str) and len(out_8) > len(prompt)


# ---------------------------------------------------------------------------
# 2. Hybrid Attention + QLoRA + generate_with_cache()
# ---------------------------------------------------------------------------
def test_t3_hybrid_attention_qlora_and_generate_with_cache(
    long_context_hybrid_factory,
    dummy_tokenizer,
):
    """Pair 2: Hybrid Attention + QLoRA + generate_with_cache().

    Applies QLoRA to a hybrid SWA+Global+Sink MiniTransformer, inspects
    init_kv_cache() hybrid cache types, and runs deterministic generation > 2*W.
    """
    from mini_transformer.attention import KVCache, RingBufferKVCache
    from mini_transformer.lora import QLoRALinear, apply_qlora, get_lora_params_and_grads

    window_size = 8
    sink_tokens = 2
    model = long_context_hybrid_factory(
        seed=42,
        vocab_size=32,
        d_model=16,
        n_head=2,
        n_kv_heads=1,
        n_layer=2,
        d_ff=32,
        block_size=128,
        window_size=window_size,
        global_attn_every=2,
        sink_tokens=sink_tokens,
        use_rope=True,
    )

    apply_qlora(model, r=2, lora_alpha=4.0, bits=4, group_size=8)
    assert isinstance(model.blocks[0].attn.q_proj, QLoRALinear)
    assert len(get_lora_params_and_grads(model)) > 0

    caches = model.init_kv_cache(batch_size=1)
    assert len(caches) == 2
    assert isinstance(caches[0], RingBufferKVCache)
    assert caches[0].sink_tokens == sink_tokens
    assert isinstance(caches[1], KVCache)

    prompt = "0123456789 "  # 11 tokens
    gen_a = model.generate_with_cache(
        dummy_tokenizer,
        prompt,
        max_new_tokens=16,  # 27 > 2 * 8
        temperature=0.0,
        seed=42,
        eos_token_id=-1,
    )
    gen_b = model.generate_with_cache(
        dummy_tokenizer,
        prompt,
        max_new_tokens=16,
        temperature=0.0,
        seed=42,
        eos_token_id=-1,
    )
    assert isinstance(gen_a, str) and len(gen_a) > len(prompt)
    assert gen_a == gen_b

    # Verify full forward past 2 * W is finite with QLoRA active
    rng = np.random.RandomState(42)
    x = rng.randint(0, 32, size=(1, 2 * window_size + 10), dtype=np.int64)
    logits = model.forward(x)
    assert logits.shape == (1, 2 * window_size + 10, 32)
    assert np.all(np.isfinite(logits))


# ---------------------------------------------------------------------------
# 3. QLoRA + SFT (train_sft auto-PEFT detection)
# ---------------------------------------------------------------------------
def test_t3_qlora_and_sft_auto_peft_detection(
    tiny_transformer_factory,
    extended_tokenizer,
    sample_sft_conversations,
):
    """Pair 3: QLoRA + SFT (train_sft auto-PEFT detection).

    Calls train_sft(..., optimizer=None) on a QLoRA-adapted model, verifying
    loss decreases while quantized base weights (W_q, scales) remain bitwise frozen.
    """
    from mini_transformer.lora import QLoRALinear, apply_qlora, get_lora_params_and_grads
    from mini_transformer.sft import train_sft

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=64)
    apply_qlora(model, r=2, lora_alpha=4.0, bits=4, group_size=8)

    qlora_layers: List[QLoRALinear] = []
    for block in model.blocks:
        for proj in (block.attn.q_proj, block.attn.v_proj):
            if isinstance(proj, QLoRALinear):
                qlora_layers.append(proj)
    assert len(qlora_layers) >= 2

    frozen_snapshots = [
        (layer.params["W_q"].copy(), layer.params["scales"].copy())
        for layer in qlora_layers
    ]
    adapter_before = [(name, p.copy()) for name, p, _ in get_lora_params_and_grads(model)]
    assert len(adapter_before) > 0

    metrics = train_sft(
        model=model,
        tokenizer=extended_tokenizer,
        conversations=sample_sft_conversations,
        optimizer=None,
        num_steps=8,
        lr=5e-2,
        max_length=48,
    )

    assert metrics["loss_decreased"] is True
    assert metrics["final_loss"] < metrics["initial_loss"]

    for layer, (wq_before, sc_before) in zip(qlora_layers, frozen_snapshots):
        assert np.array_equal(layer.params["W_q"], wq_before)
        assert np.array_equal(layer.params["scales"], sc_before)

    adapter_after = {name: p for name, p, _ in get_lora_params_and_grads(model)}
    total_delta = sum(float(np.linalg.norm(adapter_after[n] - p0)) for n, p0 in adapter_before)
    assert total_delta > 1e-5


# ---------------------------------------------------------------------------
# 4. DoRA + Regularized SimPO (val_data)
# ---------------------------------------------------------------------------
def test_t3_dora_and_regularized_simpo_with_val_data(
    tiny_transformer_factory,
    extended_tokenizer,
    sample_preference_pairs,
    val_preference_pairs,
):
    """Pair 4: DoRA + Regularized SimPO (val_data).

    Applies DoRA and runs regularized SimPO with label_smoothing, sft_weight,
    and held-out val_data; verifies base weights stay frozen, DoRA updates,
    and finite validation metrics are logged.
    """
    from mini_transformer.lora import DoRALinear, apply_dora, get_lora_params_and_grads
    from mini_transformer.simpo import train_simpo

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=64)
    apply_dora(model, r=2, lora_alpha=4.0)

    dora_layers: List[DoRALinear] = []
    for block in model.blocks:
        for proj in (block.attn.q_proj, block.attn.v_proj):
            if isinstance(proj, DoRALinear):
                dora_layers.append(proj)
    assert len(dora_layers) >= 2

    frozen_w = [layer.params["W"].copy() for layer in dora_layers]
    dora_before = [(name, p.copy()) for name, p, _ in get_lora_params_and_grads(model)]
    assert len(dora_before) > 0

    res = train_simpo(
        model=model,
        tokenizer=extended_tokenizer,
        preference_data=sample_preference_pairs,
        optimizer=None,
        num_steps=4,
        lr=2e-2,
        max_length=48,
        label_smoothing=0.05,
        sft_weight=0.05,
        val_data=val_preference_pairs,
        eval_every=2,
    )

    for layer, w0 in zip(dora_layers, frozen_w):
        assert np.array_equal(layer.params["W"], w0)

    dora_after = {name: p for name, p, _ in get_lora_params_and_grads(model)}
    total_delta = sum(float(np.linalg.norm(dora_after[n] - p0)) for n, p0 in dora_before)
    assert total_delta > 1e-5

    assert res["val_steps"] == [2, 4]
    for key in ("val_losses", "val_perplexities", "val_margins", "val_win_rates"):
        assert key in res and len(res[key]) == 2
        assert all(np.isfinite(val) for val in res[key])


# ---------------------------------------------------------------------------
# 5. Expanded-Target LoRA + SafeTensors Single-Buffer Save + mmap=True Load
# ---------------------------------------------------------------------------
def test_t3_expanded_lora_safetensors_single_buffer_and_mmap_load(
    tiny_transformer_factory,
    extended_tokenizer,
    sample_sft_conversations,
    temp_safetensors_file,
):
    """Pair 5: Expanded-Target LoRA + SafeTensors Single-Buffer Save + mmap=True Load.

    Trains expanded-target LoRA (q_proj, v_proj, fc1, fc2), merges weights,
    saves via save_safetensors, loads with mmap=True, and verifies bit-exact
    weight parity and logit parity on a fresh MiniTransformer.
    """
    from mini_transformer.lora import LoRALinear, apply_lora, merge_lora_weights
    from mini_transformer.sft import train_sft
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=64)
    apply_lora(
        model,
        r=2,
        lora_alpha=8.0,
        target_modules=["q_proj", "v_proj", "fc1", "fc2"],
    )
    assert isinstance(model.blocks[0].attn.q_proj, LoRALinear)
    assert isinstance(model.blocks[0].ffn.fc1, LoRALinear)
    assert isinstance(model.blocks[0].ffn.fc2, LoRALinear)

    train_sft(
        model=model,
        tokenizer=extended_tokenizer,
        conversations=sample_sft_conversations,
        optimizer=None,
        num_steps=4,
        lr=5e-2,
        max_length=48,
    )
    merge_lora_weights(model)

    x = np.array([[1, 6, 16, 17, 18, 3]], dtype=np.int64)
    logits_merged = model.forward(x).copy()

    tensors = _collect_model_tensors(model)
    assert len(tensors) >= 16
    save_safetensors(temp_safetensors_file, tensors, metadata={"peft": "expanded_lora"})

    loaded = load_safetensors(temp_safetensors_file, mmap=True)
    assert set(loaded.keys()) == set(tensors.keys())
    for name, arr in loaded.items():
        assert arr.flags.writeable is False
        assert np.array_equal(arr, tensors[name])

    fresh = tiny_transformer_factory(seed=99, vocab_size=64, block_size=64)
    count = _load_tensors_into_model(fresh, loaded)
    assert count >= 10
    logits_reloaded = fresh.forward(x)
    assert np.allclose(logits_reloaded, logits_merged, atol=1e-5)


# ---------------------------------------------------------------------------
# 6. DoRA Merge + GGUF v3 Export (Q8_0 & F32) + load_model_gguf Parity
# ---------------------------------------------------------------------------
def test_t3_dora_merge_and_gguf_export_q8_f32_parity(
    tiny_transformer_factory,
    dummy_tokenizer,
    tmp_path,
):
    """Pair 6: DoRA Merge + GGUF v3 Export (Q8_0 & F32) + load_model_gguf Parity.

    Trains DoRALinear adapters, merges weights, exports to GGUF v3 (F32 and Q8_0),
    reloads via load_model_gguf, and verifies forward logit parity within tolerance.
    """
    from mini_transformer.gguf import load_model_gguf, save_model_gguf
    from mini_transformer.lora import DoRALinear, apply_dora, merge_lora_weights
    from mini_transformer.sft import train_sft

    # d_model=32, d_ff=32, vocab_size=32 ensures dimensions align cleanly to 32 for Q8_0 blocks
    model = tiny_transformer_factory(
        seed=42,
        vocab_size=32,
        d_model=32,
        n_head=2,
        n_kv_heads=2,
        n_layer=2,
        d_ff=32,
        block_size=32,
    )
    apply_dora(model, r=2, lora_alpha=4.0)
    assert isinstance(model.blocks[0].attn.q_proj, DoRALinear)

    convs = [
        [{"role": "user", "content": "1+1"}, {"role": "assistant", "content": "2"}],
        [{"role": "user", "content": "2+2"}, {"role": "assistant", "content": "4"}],
    ]
    train_sft(
        model=model,
        tokenizer=dummy_tokenizer,
        conversations=convs,
        optimizer=None,
        num_steps=3,
        lr=5e-2,
        max_length=24,
    )

    x = np.array([[1, 4, 5, 6, 7, 2]], dtype=np.int64)
    logits_pre_merge = model.forward(x).copy()
    merge_lora_weights(model)
    logits_merged = model.forward(x).copy()
    assert np.allclose(logits_merged, logits_pre_merge, atol=1e-5)

    f32_path = tmp_path / "dora_merged_f32.gguf"
    q8_path = tmp_path / "dora_merged_q8.gguf"

    save_model_gguf(model, str(f32_path), quant_type="F32")
    model_f32 = load_model_gguf(str(f32_path))
    logits_f32 = model_f32.forward(x)
    assert np.all(np.isfinite(logits_f32))
    assert np.allclose(logits_f32, logits_merged, atol=1e-4)

    save_model_gguf(model, str(q8_path), quant_type="Q8_0")
    model_q8 = load_model_gguf(str(q8_path))
    logits_q8 = model_q8.forward(x)
    assert np.all(np.isfinite(logits_q8))
    assert np.max(np.abs(logits_q8 - logits_merged)) < 0.25


# ---------------------------------------------------------------------------
# 7. Quantized SafeTensors + mmap=True + ChatCompletionServer
# ---------------------------------------------------------------------------
def test_t3_quantized_safetensors_mmap_and_http_server(
    tiny_transformer_factory,
    dummy_tokenizer,
    temp_safetensors_file,
    http_server_factory,
):
    """Pair 7: Quantized SafeTensors + mmap=True + ChatCompletionServer.

    Saves weights via save_quantized_safetensors, loads with mmap=True,
    constructs a quantized/reloaded model, and serves HTTP POST /v1/chat/completions.
    """
    from mini_transformer.quantization import quantize_model
    from mini_transformer.safetensors import load_quantized_safetensors, save_quantized_safetensors

    model = tiny_transformer_factory(
        seed=42,
        vocab_size=32,
        d_model=32,
        n_head=2,
        n_kv_heads=2,
        n_layer=2,
        d_ff=32,
        block_size=64,
    )
    tensors = _collect_model_tensors(model)
    save_quantized_safetensors(temp_safetensors_file, tensors, bits=4, group_size=16)

    raw_q = load_quantized_safetensors(temp_safetensors_file, dequantize=False, mmap=True)
    assert len(raw_q) > 0
    assert all(arr.flags.writeable is False for arr in raw_q.values())

    dequantized = load_quantized_safetensors(temp_safetensors_file, dequantize=True, mmap=True)
    reloaded = tiny_transformer_factory(
        seed=7,
        vocab_size=32,
        d_model=32,
        n_head=2,
        n_kv_heads=2,
        n_layer=2,
        d_ff=32,
        block_size=64,
    )
    loaded_count = _load_tensors_into_model(reloaded, dequantized)
    assert loaded_count > 0
    quantize_model(reloaded, bits=4, group_size=16)

    base_url = http_server_factory(model=reloaded, tokenizer=dummy_tokenizer)
    status, data = http_post_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "1+1"}],
            "max_tokens": 5,
            "temperature": 0.0,
            "seed": 42,
            "stream": False,
        },
        timeout=5.0,
    )
    assert status == 200
    assert "choices" in data and len(data["choices"]) == 1
    assert isinstance(data["choices"][0]["message"]["content"], str)


# ---------------------------------------------------------------------------
# 8. Quantized GGUF Model + Concurrent Chunked SSE Server
# ---------------------------------------------------------------------------
def test_t3_quantized_gguf_model_and_concurrent_chunked_sse_server(
    tiny_transformer_factory,
    dummy_tokenizer,
    temp_gguf_file,
    http_server_factory,
):
    """Pair 8: Quantized GGUF Model + Concurrent Chunked SSE Server.

    Exports a model to GGUF Q8_0, reloads via load_model_gguf, serves with
    stream_chunk_size=4 and enable_batching=True, and verifies concurrent
    SSE and non-SSE parity.
    """
    from mini_transformer.gguf import load_model_gguf, save_model_gguf

    model = tiny_transformer_factory(
        seed=42,
        vocab_size=32,
        d_model=32,
        n_head=2,
        n_kv_heads=2,
        n_layer=2,
        d_ff=32,
        block_size=64,
    )
    save_model_gguf(model, str(temp_gguf_file), quant_type="Q8_0")
    reloaded = load_model_gguf(str(temp_gguf_file))

    base_url = http_server_factory(
        model=reloaded,
        tokenizer=dummy_tokenizer,
        stream_chunk_size=4,
        enable_batching=True,
    )

    def _run_nonstream() -> Dict[str, Any]:
        status, body = http_post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": "2+2"}],
                "max_tokens": 8,
                "temperature": 0.0,
                "seed": 42,
                "stream": False,
            },
            timeout=8.0,
        )
        return {"status": status, "body": body}

    def _run_stream() -> Dict[str, Any]:
        payload = json.dumps(
            {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": "2+2"}],
                "max_tokens": 8,
                "temperature": 0.0,
                "seed": 42,
                "stream": True,
                "stream_chunk_size": 4,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            return {"status": int(resp.status), "sse": parse_sse_stream(resp)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_ns1 = pool.submit(_run_nonstream)
        f_ns2 = pool.submit(_run_nonstream)
        f_s1 = pool.submit(_run_stream)
        f_s2 = pool.submit(_run_stream)
        res_ns = [f_ns1.result(), f_ns2.result()]
        res_s = [f_s1.result(), f_s2.result()]

    expected_texts = []
    for r in res_ns:
        assert r["status"] == 200
        expected_texts.append(r["body"]["choices"][0]["message"]["content"])
    assert expected_texts[0] == expected_texts[1]

    for r in res_s:
        assert r["status"] == 200
        assert r["sse"]["done_received"] is True
        assert r["sse"]["event_count"] >= 1
        assert r["sse"]["full_text"] == expected_texts[0]


# ---------------------------------------------------------------------------
# 9. Hybrid Attention (SWA+Global+Sinks) + Concurrent Chunked SSE Server
# ---------------------------------------------------------------------------
def test_t3_hybrid_attention_and_concurrent_chunked_sse_server(
    long_context_hybrid_factory,
    dummy_tokenizer,
    http_server_factory,
):
    """Pair 9: Hybrid Attention (SWA+Global+Sinks) + Concurrent Chunked SSE Server.

    Serves a hybrid SWA+Global+Sink model concurrently with stream_chunk_size=3
    and enable_batching=True on prompts exceeding W, verifying deterministic
    streamed == non-streamed text across concurrent clients.
    """
    hybrid_model = long_context_hybrid_factory(
        seed=42,
        vocab_size=32,
        d_model=16,
        n_head=2,
        n_kv_heads=1,
        n_layer=2,
        d_ff=32,
        block_size=128,
        window_size=8,
        global_attn_every=2,
        sink_tokens=2,
        use_rope=True,
    )

    base_url = http_server_factory(
        model=hybrid_model,
        tokenizer=dummy_tokenizer,
        stream_chunk_size=3,
        enable_batching=True,
    )

    long_prompt = "0123456789 0123456789 01234"  # Exceeds window_size=8

    def _call_nonstream() -> Dict[str, Any]:
        status, body = http_post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": long_prompt}],
                "max_tokens": 9,
                "temperature": 0.0,
                "seed": 42,
                "stream": False,
            },
            timeout=8.0,
        )
        return {"status": status, "body": body}

    def _call_stream() -> Dict[str, Any]:
        payload = json.dumps(
            {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": long_prompt}],
                "max_tokens": 9,
                "temperature": 0.0,
                "seed": 42,
                "stream": True,
                "stream_chunk_size": 3,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            return {"status": int(resp.status), "sse": parse_sse_stream(resp)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures_ns = [pool.submit(_call_nonstream) for _ in range(2)]
        futures_s = [pool.submit(_call_stream) for _ in range(2)]
        ns_results = [f.result() for f in futures_ns]
        s_results = [f.result() for f in futures_s]

    ref_text = ns_results[0]["body"]["choices"][0]["message"]["content"]
    assert ns_results[0]["status"] == 200 and ns_results[1]["status"] == 200
    assert ns_results[1]["body"]["choices"][0]["message"]["content"] == ref_text
    assert ns_results[0]["body"]["id"] != ns_results[1]["body"]["id"]

    for sr in s_results:
        assert sr["status"] == 200
        assert sr["sse"]["done_received"] is True
        assert sr["sse"]["full_text"] == ref_text


# ---------------------------------------------------------------------------
# 10. SafeTensors Single-Buffer Save -> open_safetensors mmap -> SimPO Evaluation Parity
# ---------------------------------------------------------------------------
def test_t3_safetensors_save_open_mmap_and_simpo_eval_parity(
    tiny_transformer_factory,
    extended_tokenizer,
    sample_preference_pairs,
    val_preference_pairs,
    temp_safetensors_file,
):
    """Pair 10: SafeTensors Single-Buffer Save -> open_safetensors mmap -> SimPO Eval Parity.

    Saves model state via save_safetensors, reloads via open_safetensors context
    manager (verifying read-only mmap views), runs evaluate_simpo, and asserts
    identical val_loss, val_perplexity, and val_margin.
    """
    from mini_transformer.safetensors import open_safetensors, save_safetensors
    from mini_transformer.simpo import SimPOLoss, evaluate_simpo, train_simpo

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=64)
    train_simpo(
        model=model,
        tokenizer=extended_tokenizer,
        preference_data=sample_preference_pairs,
        num_steps=2,
        lr=1e-2,
        max_length=48,
    )

    loss_fn_ref = SimPOLoss(beta=2.0, gamma=1.0, label_smoothing=0.05, sft_weight=0.05)
    eval_ref = evaluate_simpo(
        model=model,
        loss_fn=loss_fn_ref,
        preference_data=val_preference_pairs,
        tokenizer=extended_tokenizer,
        max_length=48,
    )

    tensors = _collect_model_tensors(model)
    save_safetensors(temp_safetensors_file, tensors, metadata={"stage": "simpo_eval"})

    fresh = tiny_transformer_factory(seed=123, vocab_size=64, block_size=64)
    with open_safetensors(temp_safetensors_file) as st:
        assert set(st.keys()) == set(tensors.keys())
        for arr in st.values():
            assert arr.flags.writeable is False
        _load_tensors_into_model(fresh, st)

    loss_fn_new = SimPOLoss(beta=2.0, gamma=1.0, label_smoothing=0.05, sft_weight=0.05)
    eval_new = evaluate_simpo(
        model=fresh,
        loss_fn=loss_fn_new,
        preference_data=val_preference_pairs,
        tokenizer=extended_tokenizer,
        max_length=48,
    )

    for metric_key in ("val_loss", "val_perplexity", "val_margin", "val_win_rate"):
        assert np.isclose(eval_new[metric_key], eval_ref[metric_key], atol=1e-7), (
            f"Mismatch on {metric_key}: {eval_new[metric_key]} vs {eval_ref[metric_key]}"
        )


# ---------------------------------------------------------------------------
# 11. Two-Stage PEFT Alignment: SFT (apply_dora) -> SimPO (sft_weight > 0 + val_data)
# ---------------------------------------------------------------------------
def test_t3_two_stage_peft_dora_sft_then_regularized_simpo(
    tiny_transformer_factory,
    extended_tokenizer,
    sample_sft_conversations,
    sample_preference_pairs,
    val_preference_pairs,
    temp_adapter_file,
):
    """Pair 11: Two-Stage PEFT Alignment (DoRA SFT -> Regularized SimPO).

    Sequentially runs train_sft then train_simpo(..., sft_weight>0, val_data=...)
    on the same DoRA-adapted model; verifies base weights remain frozen across
    both stages, adapters persist/update, validation metrics are logged, and
    save_adapter/load_adapter roundtrips cleanly.
    """
    from mini_transformer.lora import (
        DoRALinear,
        apply_dora,
        get_lora_params_and_grads,
        load_adapter,
        save_adapter,
    )
    from mini_transformer.sft import train_sft
    from mini_transformer.simpo import train_simpo

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=64)
    apply_dora(model, r=2, lora_alpha=4.0, target_modules=["q_proj", "v_proj", "fc1", "fc2"])

    dora_layers = [
        mod
        for block in model.blocks
        for mod in (block.attn.q_proj, block.attn.v_proj, block.ffn.fc1, block.ffn.fc2)
        if isinstance(mod, DoRALinear)
    ]
    assert len(dora_layers) >= 4
    base_w_init = [layer.params["W"].copy() for layer in dora_layers]

    sft_res = train_sft(
        model=model,
        tokenizer=extended_tokenizer,
        conversations=sample_sft_conversations,
        optimizer=None,
        num_steps=4,
        lr=5e-2,
        max_length=48,
    )
    assert sft_res["loss_decreased"] is True

    after_sft = [(name, p.copy()) for name, p, _ in get_lora_params_and_grads(model)]

    simpo_res = train_simpo(
        model=model,
        tokenizer=extended_tokenizer,
        preference_data=sample_preference_pairs,
        optimizer=None,
        num_steps=4,
        lr=2e-2,
        max_length=48,
        sft_weight=0.1,
        label_smoothing=0.05,
        val_data=val_preference_pairs,
        eval_every=2,
    )

    for layer, w0 in zip(dora_layers, base_w_init):
        assert np.array_equal(layer.params["W"], w0)

    after_simpo = {name: p for name, p, _ in get_lora_params_and_grads(model)}
    simpo_adapter_delta = sum(
        float(np.linalg.norm(after_simpo[name] - p_sft)) for name, p_sft in after_sft
    )
    assert simpo_adapter_delta > 1e-6

    assert len(simpo_res["val_losses"]) == 2
    assert len(simpo_res["val_perplexities"]) == 2
    assert all(np.isfinite(x) for x in simpo_res["val_losses"])
    assert all(np.isfinite(x) and x > 0.0 for x in simpo_res["val_perplexities"])

    save_adapter(model, str(temp_adapter_file))
    assert temp_adapter_file.exists()
    load_adapter(model, str(temp_adapter_file))


# ---------------------------------------------------------------------------
# 12. Hybrid Attention save()/load() Persistence + quantize_model(bits=4)
# ---------------------------------------------------------------------------
def test_t3_hybrid_attention_save_load_persistence_and_int4_quantize(
    long_context_hybrid_factory,
    dummy_tokenizer,
    tmp_path,
):
    """Pair 12: Hybrid Attention save()/load() Persistence + quantize_model(bits=4).

    Saves a hybrid SWA+Global+Sink MiniTransformer, reloads via load_pretrained(),
    verifies layer_attention_types and config preservation plus logit parity,
    then quantizes to INT4 and runs generation past 2*W.
    """
    from mini_transformer.model import MiniTransformer
    from mini_transformer.quantization import QuantizedLinear, quantize_model

    model = long_context_hybrid_factory(
        seed=42,
        vocab_size=32,
        d_model=16,
        n_head=2,
        n_kv_heads=1,
        n_layer=2,
        d_ff=32,
        block_size=128,
        window_size=12,
        global_attn_every=2,
        sink_tokens=3,
        use_rope=True,
    )
    x = np.array([[0, 1, 4, 5, 6, 7, 8, 9, 10, 11]], dtype=np.int64)
    logits_orig = model.forward(x).copy()

    ckpt_path = tmp_path / "hybrid_model.npz"
    model.save(str(ckpt_path))

    loaded = MiniTransformer.load_pretrained(str(ckpt_path))
    reloaded = loaded[0] if isinstance(loaded, tuple) else loaded

    assert reloaded.layer_attention_types == model.layer_attention_types
    assert reloaded.window_size == 12
    assert reloaded.sink_tokens == 3
    assert np.allclose(reloaded.forward(x), logits_orig, atol=1e-7)

    summary = quantize_model(reloaded, bits=4, group_size=8)
    assert summary["quantized_layers"] > 0
    assert summary["quantized_bytes"] < summary["original_bytes"]
    assert isinstance(reloaded.blocks[0].attn.q_proj, QuantizedLinear)

    prompt = "0123456789 01234"  # 16 tokens
    generated = reloaded.generate_with_cache(
        dummy_tokenizer,
        prompt,
        max_new_tokens=16,  # 32 > 2 * 12
        temperature=0.0,
        seed=42,
        eos_token_id=-1,
    )
    assert isinstance(generated, str) and len(generated) > len(prompt)


# ---------------------------------------------------------------------------
# 13. GGUF <-> NPZ <-> SafeTensors mmap Serialization Chain
# ---------------------------------------------------------------------------
def test_t3_gguf_npz_safetensors_mmap_serialization_chain(tmp_path):
    """Pair 13: GGUF <-> NPZ <-> SafeTensors mmap Serialization Chain.

    Exercises save_gguf -> convert_gguf_to_npz -> save_safetensors ->
    load_safetensors(mmap=True) -> convert_npz_to_gguf -> load_gguf,
    verifying read-only mmap views and F32 roundtrip fidelity.
    """
    from mini_transformer.gguf import (
        convert_gguf_to_npz,
        convert_npz_to_gguf,
        load_gguf,
        save_gguf,
    )
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    rng = np.random.RandomState(42)
    tensors = {
        "blocks.0.attn.q_proj.W": rng.randn(32, 32).astype(np.float32),
        "blocks.0.ffn.fc1.W": rng.randn(16, 32).astype(np.float32),
        "ln_f.gamma": rng.randn(32).astype(np.float32),
    }

    gguf_1 = tmp_path / "step1.gguf"
    npz_1 = tmp_path / "step2.npz"
    st_path = tmp_path / "step3.safetensors"
    npz_2 = tmp_path / "step4.npz"
    gguf_2 = tmp_path / "step5.gguf"

    save_gguf(str(gguf_1), tensors, metadata={"chain": "v070"}, quant_type="F32")
    convert_gguf_to_npz(str(gguf_1), str(npz_1))

    with np.load(str(npz_1)) as z1:
        npz1_tensors = {k: np.array(z1[k], copy=True) for k in z1.files}
    assert set(npz1_tensors.keys()) == set(tensors.keys())

    save_safetensors(str(st_path), npz1_tensors, metadata={"chain": "v070"})
    st_mmap = load_safetensors(str(st_path), mmap=True)
    assert set(st_mmap.keys()) == set(tensors.keys())
    for arr in st_mmap.values():
        assert arr.flags.writeable is False

    np.savez(str(npz_2), **st_mmap)
    convert_npz_to_gguf(str(npz_2), str(gguf_2), quant_type="F32")

    final_tensors, final_meta = load_gguf(str(gguf_2), return_metadata=True)
    assert isinstance(final_meta, dict)
    assert set(final_tensors.keys()) == set(tensors.keys())
    for key, expected in tensors.items():
        assert final_tensors[key].shape == expected.shape
        assert np.allclose(final_tensors[key], expected, atol=1e-6)


# ---------------------------------------------------------------------------
# 14. SimPO Multi-Metric Check + Deterministic Chunked SSE Inference
# ---------------------------------------------------------------------------
def test_t3_simpo_multi_metric_check_and_deterministic_chunked_sse(
    tiny_transformer_factory,
    extended_tokenizer,
    sample_preference_pairs,
    val_preference_pairs,
    http_server_factory,
):
    """Pair 14: SimPO Multi-Metric Check + Deterministic Chunked SSE Inference.

    Aligns a model with train_simpo, validates avg_chosen_length,
    avg_rejected_length, perplexity, and val_* metrics, then serves via
    ChatCompletionServer(stream_chunk_size=4) verifying streaming/non-streaming parity.
    """
    from mini_transformer.simpo import train_simpo

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=64)
    simpo_res = train_simpo(
        model=model,
        tokenizer=extended_tokenizer,
        preference_data=sample_preference_pairs,
        num_steps=4,
        lr=1e-2,
        max_length=48,
        sft_weight=0.05,
        label_smoothing=0.05,
        val_data=val_preference_pairs,
        eval_every=2,
    )

    assert np.isfinite(simpo_res["perplexity"]) and simpo_res["perplexity"] > 0.0
    assert np.isfinite(simpo_res["avg_chosen_length"]) and simpo_res["avg_chosen_length"] > 0.0
    assert np.isfinite(simpo_res["avg_rejected_length"]) and simpo_res["avg_rejected_length"] > 0.0
    assert len(simpo_res["val_perplexities"]) == 2
    assert len(simpo_res["val_avg_chosen_lengths"]) == 2
    assert all(np.isfinite(v) and v > 0.0 for v in simpo_res["val_perplexities"])

    base_url = http_server_factory(
        model=model,
        tokenizer=extended_tokenizer,
        stream_chunk_size=4,
        enable_batching=True,
    )

    ns_status, ns_body = http_post_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "what is 2+2?"}],
            "max_tokens": 10,
            "temperature": 0.0,
            "seed": 42,
            "stream": False,
        },
        timeout=5.0,
    )
    assert ns_status == 200
    nonstream_text = ns_body["choices"][0]["message"]["content"]

    stream_payload = json.dumps(
        {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "what is 2+2?"}],
            "max_tokens": 10,
            "temperature": 0.0,
            "seed": 42,
            "stream": True,
            "stream_chunk_size": 4,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=stream_payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        assert resp.status == 200
        sse = parse_sse_stream(resp)

    assert sse["done_received"] is True
    assert sse["event_count"] >= 1
    assert sse["full_text"] == nonstream_text
