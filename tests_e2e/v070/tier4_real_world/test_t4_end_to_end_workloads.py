"""
tests_e2e/v070/tier4_real_world/test_t4_end_to_end_workloads.py
Tier 4: Real-World End-to-End Workloads & Acceptance Gates for mini-transformer v0.7.0.

Covers 8 opaque-box, deterministic (seed=42), CPU-RAM-safe (< 150 MiB) acceptance scenarios:
1. Long-Context 4,096-8,192 Needle / System-Prompt Retention Pipeline (Hybrid vs Pure SWA + Peak RAM)
2. LoRA Convergence Plateau Resolution vs Full SFT & Zero-Overhead DoRA Merge
3. SafeTensors 4 MB (16+ Tensors) Single-Buffer Save Throughput + Zero-Copy mmap Parity
4. Full PEFT Lifecycle: QLoRA SFT -> Merge -> GGUF & Quantized SafeTensors Export -> mmap Reload -> Concurrent Chunked SSE Serving
5. Regularized SimPO Alignment w/ Held-Out Validation, Perplexity & Length-Bias Control
6. Concurrent Multi-Client Mixed Streaming/Non-Streaming OpenAI Serving Under Determinism & Load
7. evaluate_and_benchmark_v070.py --quick --seed 42 Benchmark & Data Analysis Gate
8. Static Pure-NumPy Core Purity, Zero-Stub Scan & Packaging 0.7.0 Gate

All v0.7.0-only module and symbol imports are kept lazy inside test functions.
"""

import ast
import copy
import csv
import gc
import json
import math
import re
import struct
import subprocess
import sys
import threading
import time
import tracemalloc
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

from tests_e2e.v070.conftest import http_get_json, http_post_json


# ---------------------------------------------------------------------------
# Scenario 1: Long-Context 4,096-8,192 Needle / System-Prompt Retention
# ---------------------------------------------------------------------------

def test_t4_s1_long_context_4096_8192_hybrid_retention_and_ram(
    long_context_hybrid_factory,
    extended_chatml_tokenizer,
):
    """
    Verify Hybrid Attention (SWA W=128 + periodic Global Attention + Attention Sinks=4)
    completes T=4096 and T=8192 prefill+decode within < 150 MiB peak delta RAM,
    and retains sensitivity to initial system-prompt/sink tokens at T=4096 where
    Pure SWA (global_attn_every=None, sink_tokens=0) evicts them.
    """
    from mini_transformer.attention import KVCache, RingBufferKVCache

    hybrid_model = long_context_hybrid_factory(
        seed=42,
        vocab_size=64,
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
    hybrid_model.eval()

    assert hasattr(hybrid_model, "layer_attention_types")
    assert list(hybrid_model.layer_attention_types) == ["swa+sink", "global"]

    caches = hybrid_model.init_kv_cache(batch_size=1)
    assert len(caches) == 2
    assert isinstance(caches[0], RingBufferKVCache)
    assert caches[0].sink_tokens == 4
    assert isinstance(caches[1], KVCache)

    # Measure peak delta RAM for T=4096 and T=8192 prefill + decode
    for target_len, prompt_len, max_new in [(4096, 4092, 4), (8192, 8188, 4)]:
        prompt_str = "a" * prompt_len
        gc.collect()
        tracemalloc.start()
        try:
            out_text = hybrid_model.generate_with_cache(
                tokenizer=extended_chatml_tokenizer,
                prompt=prompt_str,
                max_new_tokens=max_new,
                temperature=0.0,
                seed=42,
                include_prompt=True,
            )
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert isinstance(out_text, str)
        out_ids = extended_chatml_tokenizer.encode(out_text)
        assert len(out_ids) >= prompt_len + 1
        assert len(out_ids) <= target_len
        assert peak_bytes < 150 * 1024 * 1024, (
            f"T={target_len} peak delta RAM {peak_bytes / (1024 * 1024):.2f} MiB >= 150 MiB"
        )

    # Compare initial-token / system-prompt sensitivity at T=4096: Hybrid vs Pure SWA
    pure_swa_model = long_context_hybrid_factory(
        seed=42,
        vocab_size=64,
        d_model=16,
        n_head=2,
        n_kv_heads=1,
        n_layer=2,
        d_ff=32,
        block_size=8192,
        window_size=128,
        global_attn_every=None,
        sink_tokens=0,
        use_rope=True,
    )
    pure_swa_model.eval()
    assert list(pure_swa_model.layer_attention_types) == ["swa", "swa"]

    rng = np.random.RandomState(42)
    base_seq = rng.randint(4, 60, size=(1, 4096), dtype=np.int64)
    seq_a = base_seq.copy()
    seq_b = base_seq.copy()
    # Perturb only the first sink_tokens=4 system-prompt tokens
    seq_a[0, :4] = np.array([6, 7, 8, 9], dtype=np.int64)
    seq_b[0, :4] = np.array([30, 31, 32, 33], dtype=np.int64)

    def _prefill_and_decode_last_logits(model_obj: Any, seq: np.ndarray) -> np.ndarray:
        kv = model_obj.init_kv_cache(batch_size=1)
        _, kv = model_obj.forward(seq[:, :-1], past_kvs=kv, use_cache=True)
        logits_last, _ = model_obj.forward(seq[:, -1:], past_kvs=kv, use_cache=True)
        return logits_last[0, -1, :]

    hyb_a = _prefill_and_decode_last_logits(hybrid_model, seq_a)
    hyb_b = _prefill_and_decode_last_logits(hybrid_model, seq_b)
    swa_a = _prefill_and_decode_last_logits(pure_swa_model, seq_a)
    swa_b = _prefill_and_decode_last_logits(pure_swa_model, seq_b)

    assert np.all(np.isfinite(hyb_a)) and np.all(np.isfinite(hyb_b))
    assert np.all(np.isfinite(swa_a)) and np.all(np.isfinite(swa_b))

    hyb_diff = float(np.max(np.abs(hyb_a - hyb_b)))
    swa_diff = float(np.max(np.abs(swa_a - swa_b)))
    assert hyb_diff > 1e-4, f"Hybrid Attention failed to retain initial sink tokens at T=4096 (diff={hyb_diff})"
    assert swa_diff < 1e-6, f"Pure SWA unexpectedly retained evicted early tokens at T=4096 (diff={swa_diff})"

    # Also verify non-cached forward pass at T=4096 preserves the same contrast
    hyb_fwd_a = hybrid_model.forward(seq_a)[0, -1, :]
    hyb_fwd_b = hybrid_model.forward(seq_b)[0, -1, :]
    swa_fwd_a = pure_swa_model.forward(seq_a)[0, -1, :]
    swa_fwd_b = pure_swa_model.forward(seq_b)[0, -1, :]
    assert float(np.max(np.abs(hyb_fwd_a - hyb_fwd_b))) > 1e-4
    assert float(np.max(np.abs(swa_fwd_a - swa_fwd_b))) < 1e-6


# ---------------------------------------------------------------------------
# Scenario 2: LoRA Convergence Plateau Resolution vs Full SFT & DoRA Merge
# ---------------------------------------------------------------------------

def test_t4_s2_lora_plateau_resolution_dora_and_zero_overhead_merge(
    tiny_transformer_factory,
    extended_chatml_tokenizer,
    sample_sft_conversations,
):
    """
    On a realistic ChatML SFT workload (seed=42), compare Full SFT, expanded-target
    LoRA (attention + MLP, higher relative lr), and DoRALinear:
    - Both LoRA and DoRA break strictly below v0.6.0's 1.89 loss plateau.
    - train_sft(..., optimizer=None) automatically trains only PEFT parameters.
    - merge_lora_weights() restores inference equivalence with zero adapter overhead.
    """
    from mini_transformer.lora import (
        DoRALinear,
        LoRALinear,
        apply_dora,
        apply_lora,
        get_lora_params_and_grads,
        merge_lora_weights,
        unmerge_lora_weights,
    )
    from mini_transformer.sft import train_sft

    base_model = tiny_transformer_factory(
        seed=42,
        vocab_size=64,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_kv_heads=2,
        d_model=32,
        d_ff=64,
        use_rope=True,
        tie_weights=False,
        dropout=0.0,
    )

    # Pre-warm base model so embeddings and LM head represent a realistic pretrained checkpoint
    prewarm_convs = [
        [
            {"role": "system", "content": "be concise and exact."},
            {"role": "user", "content": "compute 1+1."},
            {"role": "assistant", "content": "1+1=2."},
        ],
        [
            {"role": "user", "content": "compute 4+4."},
            {"role": "assistant", "content": "4+4=8."},
        ],
        [
            {"role": "user", "content": "compute 6-2."},
            {"role": "assistant", "content": "6-2=4."},
        ],
    ]
    train_sft(base_model, extended_chatml_tokenizer, prewarm_convs, num_steps=16, lr=0.025)

    expanded_targets = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]

    # 1. Full SFT baseline
    model_full = copy.deepcopy(base_model)
    res_full = train_sft(
        model_full,
        extended_chatml_tokenizer,
        sample_sft_conversations,
        num_steps=35,
        lr=0.002,
    )
    assert res_full["loss_decreased"] is True
    assert res_full["final_loss"] < 1.89

    # 2. Expanded-target LoRA (5x relative lr vs Full SFT, optimizer=None auto-PEFT)
    model_lora = copy.deepcopy(base_model)
    apply_lora(model_lora, r=8, lora_alpha=32.0, target_modules=expanded_targets)
    emb_before_lora = model_lora.tok_emb.params["W"].copy()
    head_before_lora = model_lora.lm_head.params["W"].copy()

    res_lora = train_sft(
        model_lora,
        extended_chatml_tokenizer,
        sample_sft_conversations,
        optimizer=None,
        num_steps=35,
        lr=0.01,
    )
    assert res_lora["loss_decreased"] is True
    assert res_lora["final_loss"] < 1.89, (
        f"Expanded LoRA failed to break v0.6.0 1.89 plateau: final_loss={res_lora['final_loss']:.4f}"
    )
    # Frozen base weights remain unchanged prior to merge
    assert np.array_equal(model_lora.tok_emb.params["W"], emb_before_lora)
    assert np.array_equal(model_lora.lm_head.params["W"], head_before_lora)

    # 3. DoRA (Weight-Decomposed Low-Rank Adaptation, optimizer=None auto-PEFT)
    model_dora = copy.deepcopy(base_model)
    apply_dora(model_dora, r=8, lora_alpha=32.0, target_modules=expanded_targets)
    assert any(isinstance(getattr(b.attn, "q_proj"), DoRALinear) for b in model_dora.blocks)
    dora_params = get_lora_params_and_grads(model_dora)
    assert len(dora_params) > 0
    emb_before_dora = model_dora.tok_emb.params["W"].copy()

    res_dora = train_sft(
        model_dora,
        extended_chatml_tokenizer,
        sample_sft_conversations,
        optimizer=None,
        num_steps=35,
        lr=0.01,
    )
    assert res_dora["loss_decreased"] is True
    assert res_dora["final_loss"] < 1.89, (
        f"DoRA failed to break v0.6.0 1.89 plateau: final_loss={res_dora['final_loss']:.4f}"
    )
    assert res_dora["final_loss"] <= res_lora["final_loss"] + 0.15
    assert np.array_equal(model_dora.tok_emb.params["W"], emb_before_dora)

    # 4. Zero-overhead merge / unmerge equivalence for DoRA & LoRA
    probe_idx = np.array([extended_chatml_tokenizer.encode("<|user|>\ncompute 2+2.")], dtype=np.int64)
    model_dora.eval()
    logits_unmerged = model_dora.forward(probe_idx)

    merge_lora_weights(model_dora)
    for block in model_dora.blocks:
        assert block.attn.q_proj.merged is True
        assert block.ffn.fc1.merged is True
    logits_merged = model_dora.forward(probe_idx)
    assert np.allclose(logits_unmerged, logits_merged, atol=1e-4)

    unmerge_lora_weights(model_dora)
    for block in model_dora.blocks:
        assert block.attn.q_proj.merged is False
    logits_reunmerged = model_dora.forward(probe_idx)
    assert np.allclose(logits_unmerged, logits_reunmerged, atol=1e-4)

    model_lora.eval()
    lora_pre = model_lora.forward(probe_idx)
    merge_lora_weights(model_lora)
    assert any(isinstance(b.attn.q_proj, LoRALinear) and b.attn.q_proj.merged for b in model_lora.blocks)
    lora_post = model_lora.forward(probe_idx)
    assert np.allclose(lora_pre, lora_post, atol=1e-4)


# ---------------------------------------------------------------------------
# Scenario 3: SafeTensors 4 MB (16+ Tensors) Single-Buffer Save & Zero-Copy mmap
# ---------------------------------------------------------------------------

def test_t4_s3_safetensors_4mb_single_buffer_throughput_and_mmap_parity(tmp_path: Path):
    """
    Benchmark warmup + timed saves on 2 MB (8 tensors) and 4 MB (16 tensors) SafeTensors bundles:
    - Bit-exact roundtrip (max_abs_diff == 0.0)
    - No >30% throughput collapse at 4 MB (save_4mb >= 0.80 * save_2mb or > 110.94 MB/s)
    - mmap=True returns read-only zero-copy views bit-identical to mmap=False
    - open_safetensors releases handles cleanly
    """
    from mini_transformer.safetensors import (
        load_safetensors,
        open_safetensors,
        save_safetensors,
    )

    rng = np.random.RandomState(42)
    bundle_2mb = {
        f"layer_{i}.weight": rng.randn(256, 256).astype(np.float32)
        for i in range(8)
    }
    bundle_4mb = {
        f"layer_{i}.weight": rng.randn(256, 256).astype(np.float32)
        for i in range(16)
    }

    bytes_2mb = sum(arr.nbytes for arr in bundle_2mb.values())
    bytes_4mb = sum(arr.nbytes for arr in bundle_4mb.values())
    mb_2 = bytes_2mb / (1024.0 * 1024.0)
    mb_4 = bytes_4mb / (1024.0 * 1024.0)

    path_2mb = tmp_path / "bundle_2mb.safetensors"
    path_4mb = tmp_path / "bundle_4mb.safetensors"

    # Warmup passes
    for _ in range(2):
        save_safetensors(str(path_2mb), bundle_2mb, metadata={"profile": "2mb"})
        save_safetensors(str(path_4mb), bundle_4mb, metadata={"profile": "4mb"})
        _ = load_safetensors(str(path_4mb), mmap=False)

    # Timed save runs
    save_times_2: List[float] = []
    save_times_4: List[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        save_safetensors(str(path_2mb), bundle_2mb, metadata={"profile": "2mb"})
        save_times_2.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        save_safetensors(str(path_4mb), bundle_4mb, metadata={"profile": "4mb"})
        save_times_4.append(time.perf_counter() - t1)

    save_2mb_mbs = mb_2 / max(float(np.median(save_times_2)), 1e-9)
    save_4mb_mbs = mb_4 / max(float(np.median(save_times_4)), 1e-9)
    assert (save_4mb_mbs >= 0.80 * save_2mb_mbs) or (save_4mb_mbs > 110.94), (
        f"4 MB save throughput regressed sharply: 2MB={save_2mb_mbs:.2f} MB/s, 4MB={save_4mb_mbs:.2f} MB/s"
    )

    # Bit-exact parity between original, mmap=False, and mmap=True
    std_loaded, std_meta = load_safetensors(str(path_4mb), return_metadata=True, mmap=False)
    mmap_loaded, mmap_meta = load_safetensors(str(path_4mb), return_metadata=True, mmap=True)
    assert std_meta.get("profile") == "4mb"
    assert mmap_meta.get("profile") == "4mb"
    assert set(std_loaded.keys()) == set(bundle_4mb.keys())
    assert set(mmap_loaded.keys()) == set(bundle_4mb.keys())

    max_abs_diff = 0.0
    for k, orig in bundle_4mb.items():
        std_arr = std_loaded[k]
        mm_arr = mmap_loaded[k]
        assert std_arr.flags.writeable is True
        assert mm_arr.flags.writeable is False
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(orig - std_arr))))
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(std_arr - mm_arr))))
    assert max_abs_diff == 0.0

    # Zero-copy read-only view enforces immutability
    first_key = "layer_0.weight"
    try:
        mmap_loaded[first_key][0, 0] = 123.0
        raised_readonly = False
    except (ValueError, TypeError):
        raised_readonly = True
    assert raised_readonly is True, "mmap=True array must be read-only"

    # Explicit open_safetensors context manager lifecycle
    with open_safetensors(str(path_4mb)) as st_handle:
        assert set(st_handle.keys()) == set(bundle_4mb.keys())
        for k in bundle_4mb:
            view = st_handle[k]
            assert view.flags.writeable is False
            assert np.array_equal(view, bundle_4mb[k])

    del mmap_loaded, st_handle
    gc.collect()
    path_4mb.unlink()
    assert not path_4mb.exists()


# ---------------------------------------------------------------------------
# Scenario 4: Full PEFT Lifecycle -> GGUF & Quantized SafeTensors -> mmap -> SSE
# ---------------------------------------------------------------------------

def test_t4_s4_full_peft_to_gguf_safetensors_mmap_and_sse_serving(
    tiny_transformer_factory,
    extended_chatml_tokenizer,
    sample_sft_conversations,
    http_server_factory,
    sse_chunk_collector,
    temp_gguf_file,
    temp_safetensors_file,
):
    """
    End-to-end production pipeline:
    QLoRA SFT -> Merge -> GGUF Q8_0 export & reload + Quantized SafeTensors export
    & mmap reload -> Live OpenAI-compatible HTTP serving with chunked SSE & batching.
    """
    from mini_transformer.gguf import load_model_gguf, save_model_gguf
    from mini_transformer.lora import QLoRALinear, apply_qlora, merge_lora_weights
    from mini_transformer.safetensors import load_quantized_safetensors, save_quantized_safetensors
    from mini_transformer.sft import train_sft

    model = tiny_transformer_factory(
        seed=42,
        vocab_size=64,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_kv_heads=2,
        d_model=32,
        d_ff=64,
        use_rope=True,
        tie_weights=False,
        dropout=0.0,
    )

    apply_qlora(
        model,
        r=8,
        lora_alpha=32.0,
        bits=4,
        group_size=32,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    )
    q_layer = model.blocks[0].attn.q_proj
    assert isinstance(q_layer, QLoRALinear)
    wq_initial = q_layer.W_q.copy()
    scales_initial = q_layer.scales.copy()

    # 1. QLoRA SFT (auto-PEFT detection via optimizer=None)
    sft_res = train_sft(
        model,
        extended_chatml_tokenizer,
        sample_sft_conversations,
        optimizer=None,
        num_steps=12,
        lr=0.01,
    )
    assert sft_res["loss_decreased"] is True
    assert np.array_equal(model.blocks[0].attn.q_proj.W_q, wq_initial)
    assert np.array_equal(model.blocks[0].attn.q_proj.scales, scales_initial)

    # 2. Merge PEFT weights & record reference logits
    merge_lora_weights(model)
    model.eval()
    probe_ids = np.array([extended_chatml_tokenizer.encode("<|user|>\ncompute 2+2.")], dtype=np.int64)
    merged_logits = model.forward(probe_ids)
    assert np.all(np.isfinite(merged_logits))

    # 3. Export to GGUF Q8_0 and reload
    save_model_gguf(
        model,
        str(temp_gguf_file),
        quant_type="Q8_0",
        metadata={"general.name": "mini-transformer-e2e-v070"},
    )
    assert temp_gguf_file.exists() and temp_gguf_file.stat().st_size > 0
    assert temp_gguf_file.read_bytes()[:4] == b"GGUF"
    gguf_version = struct.unpack("<I", temp_gguf_file.read_bytes()[4:8])[0]
    assert gguf_version == 3

    reloaded_model = load_model_gguf(str(temp_gguf_file))
    reloaded_model.eval()
    reloaded_logits = reloaded_model.forward(probe_ids)
    assert reloaded_logits.shape == merged_logits.shape
    assert np.all(np.isfinite(reloaded_logits))
    mae = float(np.mean(np.abs(reloaded_logits - merged_logits)))
    assert mae < 0.25, f"GGUF Q8_0 reload logits drifted excessively: MAE={mae}"

    # 4. Export weights to Quantized SafeTensors & verify mmap=True parity with mmap=False
    param_tensors = {
        name: np.asarray(param, dtype=np.float32)
        for name, param, _ in reloaded_model.get_all_params_and_grads()
    }
    save_quantized_safetensors(
        str(temp_safetensors_file),
        param_tensors,
        bits=8,
        group_size=32,
        metadata={"format": "quant-v070"},
    )
    qst_std = load_quantized_safetensors(str(temp_safetensors_file), dequantize=True, mmap=False)
    qst_mmap = load_quantized_safetensors(str(temp_safetensors_file), dequantize=True, mmap=True)
    assert set(qst_std.keys()) == set(param_tensors.keys())
    assert set(qst_mmap.keys()) == set(param_tensors.keys())
    for k in param_tensors:
        assert np.all(np.isfinite(qst_mmap[k]))
        assert np.array_equal(qst_std[k], qst_mmap[k])

    # 5. Serve reloaded GGUF model via concurrent chunked SSE HTTP server
    base_url = http_server_factory(
        model=reloaded_model,
        tokenizer=extended_chatml_tokenizer,
        stream_chunk_size=4,
        enable_batching=True,
        max_batch_size=8,
    )
    health_code, health_body = http_get_json(f"{base_url}/health")
    assert health_code == 200
    assert health_body.get("status") == "ok"

    payload_base = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "compute 2+2."}],
        "max_tokens": 12,
        "temperature": 0.0,
        "seed": 42,
    }
    ns_code, ns_body = http_post_json(
        f"{base_url}/v1/chat/completions",
        {**payload_base, "stream": False},
    )
    assert ns_code == 200
    expected_text = ns_body["choices"][0]["message"]["content"]

    stream_results: List[Dict[str, Any]] = [{} for _ in range(2)]
    errors: List[BaseException] = []
    barrier = threading.Barrier(2)

    def _stream_worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps({**payload_base, "stream": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                assert resp.status == 200
                stream_results[idx] = sse_chunk_collector(resp)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_stream_worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    assert not errors, f"Concurrent SSE workers failed: {errors}"
    for res in stream_results:
        assert res["done_received"] is True
        assert res["full_text"] == expected_text


# ---------------------------------------------------------------------------
# Scenario 5: Regularized SimPO Alignment w/ Validation, Perplexity & Length Control
# ---------------------------------------------------------------------------

def test_t4_s5_regularized_simpo_with_validation_perplexity_and_length_control(
    tiny_transformer_factory,
    extended_chatml_tokenizer,
    sample_preference_pairs,
    val_preference_pairs,
):
    """
    Run regularized SimPO (label_smoothing, sft_weight, kl_weight) with disjoint val_data:
    - Tracks val_loss, val_perplexity, val_win_rate, val_margin, avg_chosen_length, avg_rejected_length
    - Regularization prevents unchecked margin explosion vs unregularized SimPO
    - evaluate_simpo() computes finite held-out metrics without mutating weights or mode
    """
    from mini_transformer.simpo import SimPOLoss, evaluate_simpo, train_simpo

    model_unreg = tiny_transformer_factory(
        seed=42,
        vocab_size=64,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_kv_heads=2,
        d_model=16,
        d_ff=32,
        use_rope=True,
        tie_weights=False,
        dropout=0.0,
    )
    model_reg = copy.deepcopy(model_unreg)

    res_unreg = train_simpo(
        model_unreg,
        extended_chatml_tokenizer,
        sample_preference_pairs,
        num_steps=20,
        beta=2.0,
        gamma=1.0,
        lr=5e-3,
        val_data=val_preference_pairs,
        eval_every=5,
    )

    res_reg = train_simpo(
        model_reg,
        extended_chatml_tokenizer,
        sample_preference_pairs,
        num_steps=20,
        beta=2.0,
        gamma=1.0,
        lr=5e-3,
        label_smoothing=0.1,
        sft_weight=0.1,
        kl_weight=0.05,
        val_data=val_preference_pairs,
        eval_every=5,
    )

    assert res_reg["loss_decreased"] is True
    assert res_reg["val_steps"] == [5, 10, 15, 20]

    for key in (
        "val_losses",
        "val_win_rates",
        "val_margins",
        "val_perplexities",
        "val_avg_chosen_lengths",
        "val_avg_rejected_lengths",
    ):
        vals = res_reg[key]
        assert len(vals) == 4, f"{key} expected 4 entries, got {len(vals)}"
        assert all(math.isfinite(float(v)) for v in vals), f"Non-finite value in {key}: {vals}"

    for key in ("perplexities", "avg_chosen_lengths", "avg_rejected_lengths"):
        vals = res_reg[key]
        assert len(vals) == 20
        assert all(math.isfinite(float(v)) and float(v) > 0.0 for v in vals)

    # Length-normalized tracking accurately reflects concise chosen vs verbose rejected
    assert res_reg["val_avg_chosen_lengths"][-1] < res_reg["val_avg_rejected_lengths"][-1]
    assert all(0.0 <= wr <= 1.0 for wr in res_reg["val_win_rates"])

    # Regularization curbs unchecked margin explosion and prevents 0.0 loss collapse
    assert res_reg["final_loss"] > 0.0
    assert abs(res_reg["final_margin"]) <= abs(res_unreg["final_margin"]) + 1e-6

    # Direct evaluate_simpo call preserves model mode & weights
    model_reg.train()
    weight_snapshot = model_reg.tok_emb.params["W"].copy()
    loss_fn = SimPOLoss(beta=2.0, gamma=1.0, label_smoothing=0.1, sft_weight=0.1, kl_weight=0.05)
    val_eval = evaluate_simpo(model_reg, loss_fn, val_preference_pairs, extended_chatml_tokenizer)
    assert model_reg.training is True
    assert np.array_equal(model_reg.tok_emb.params["W"], weight_snapshot)
    for k in (
        "val_loss",
        "val_win_rate",
        "val_margin",
        "val_perplexity",
        "val_avg_chosen_length",
        "val_avg_rejected_length",
        "val_reward_chosen",
        "val_reward_rejected",
    ):
        assert k in val_eval and math.isfinite(float(val_eval[k]))


# ---------------------------------------------------------------------------
# Scenario 6: Concurrent Multi-Client Mixed Streaming/Non-Streaming Serving
# ---------------------------------------------------------------------------

def test_t4_s6_concurrent_mixed_streaming_and_nonstreaming_serving(
    tiny_transformer_factory,
    extended_chatml_tokenizer,
    http_server_factory,
    sse_chunk_collector,
):
    """
    Launch ChatCompletionServer(stream_chunk_size=4, enable_batching=True, max_batch_size=8)
    and execute 6 concurrent client threads mixing stream=True and stream=False with distinct
    prompts and seeds. Verify HTTP 200, [DONE], deterministic equality, and zero cross-request leakage.
    """
    model = tiny_transformer_factory(
        seed=42,
        vocab_size=64,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_kv_heads=2,
        d_model=16,
        d_ff=32,
        use_rope=True,
        tie_weights=False,
        dropout=0.0,
    )
    base_url = http_server_factory(
        model=model,
        tokenizer=extended_chatml_tokenizer,
        stream_chunk_size=4,
        enable_batching=True,
        batch_window_ms=10.0,
        max_batch_size=8,
    )

    prompts = [
        ("alpha one", 101),
        ("bravo two two", 102),
        ("charlie three three", 103),
        ("delta four four four", 104),
        ("echo five five", 105),
        ("foxtrot six six", 106),
    ]

    # Reference deterministic non-streaming outputs
    ref_outputs: List[str] = []
    for prompt_text, req_seed in prompts:
        code, body = http_post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": 16,
                "temperature": 0.0,
                "seed": req_seed,
                "stream": False,
            },
        )
        assert code == 200
        ref_outputs.append(body["choices"][0]["message"]["content"])

    # Run 6 concurrent threads mixing stream=True and stream=False, then flip modes in round 2
    for round_flip in (False, True):
        results: List[Dict[str, Any]] = [{} for _ in range(6)]
        errors: List[BaseException] = []
        barrier = threading.Barrier(6)

        def _client(idx: int) -> None:
            prompt_text, req_seed = prompts[idx]
            use_stream = (idx % 2 == 0) ^ round_flip
            payload = {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": 16,
                "temperature": 0.0,
                "seed": req_seed,
                "stream": use_stream,
            }
            if use_stream:
                payload["stream_chunk_size"] = 4
            try:
                barrier.wait(timeout=5.0)
                if use_stream:
                    req = urllib.request.Request(
                        f"{base_url}/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=12.0) as resp:
                        assert resp.status == 200
                        parsed = sse_chunk_collector(resp)
                        assert parsed["done_received"] is True
                        assert len(parsed["chunks"]) > 0
                        req_ids = {c.get("id") for c in parsed["chunks"] if "id" in c}
                        assert len(req_ids) == 1
                        results[idx] = {
                            "stream": True,
                            "id": next(iter(req_ids)),
                            "text": parsed["full_text"],
                            "event_count": parsed["event_count"],
                        }
                else:
                    code, body = http_post_json(f"{base_url}/v1/chat/completions", payload, timeout=12.0)
                    assert code == 200
                    results[idx] = {
                        "stream": False,
                        "id": body["id"],
                        "text": body["choices"][0]["message"]["content"],
                    }
            except BaseException as exc:
                errors.append(exc)

        workers = [threading.Thread(target=_client, args=(i,)) for i in range(6)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=20.0)

        assert not errors, f"Concurrent client error(s): {errors}"
        ids_seen: Set[str] = set()
        for idx, res in enumerate(results):
            assert res["text"] == ref_outputs[idx], (
                f"Prompt {idx} output mismatch/leakage: got {res['text']!r}, expected {ref_outputs[idx]!r}"
            )
            ids_seen.add(res["id"])
        assert len(ids_seen) == 6, "Each concurrent response must have a unique request id"

    # Verify micro-batching reduces SSE event count vs stream_chunk_size=1
    def _count_sse_events(chunk_size: int) -> int:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "mini-transformer",
                    "messages": [{"role": "user", "content": "alpha one"}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "seed": 101,
                    "stream": True,
                    "stream_chunk_size": chunk_size,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            parsed = sse_chunk_collector(resp)
        assert parsed["done_received"] is True
        assert parsed["full_text"] == ref_outputs[0]
        return len(parsed["tokens"])

    tok_events_k1 = _count_sse_events(1)
    tok_events_k4 = _count_sse_events(4)
    if tok_events_k1 > 4:
        assert tok_events_k4 < tok_events_k1, (
            f"Expected stream_chunk_size=4 ({tok_events_k4}) to batch fewer events than k=1 ({tok_events_k1})"
        )


# ---------------------------------------------------------------------------
# Scenario 7: evaluate_and_benchmark_v070.py Benchmark & Data Analysis Gate
# ---------------------------------------------------------------------------

def test_t4_s7_benchmark_script_v070_csvs_figures_and_report_gate(
    repo_root: Path,
    tmp_path: Path,
):
    """
    Validate evaluate_and_benchmark_v070.py --quick --seed 42 execution and delivered
    v0.7.0 benchmark artifacts:
    - CSVs exist, non-empty, zero NaN/Inf/nulls, include Peak RAM Usage, End-to-End
      Perplexity, 4096-8192 context, and 100M-1B scale profiles
    - PNGs in reports/figures_v070/ have valid PNG header, >=1200x600, aspect [1.2, 3.0], ~300 DPI
    - reports/DATA_ANALYSIS_V070_REPORT.md satisfies SKILL.md sections + v0.6.0 vs v0.7.0 comparison
    - v0.6.0 data/v060_*.csv and reports/figures_v060/* remain intact
    """
    from PIL import Image

    script_path = repo_root / "evaluate_and_benchmark_v070.py"
    assert script_path.exists(), f"Missing benchmark script: {script_path}"

    out_data = tmp_path / "data"
    out_figs = tmp_path / "figures_v070"
    out_report = tmp_path / "DATA_ANALYSIS_V070_REPORT.md"

    cmd = [
        sys.executable,
        str(script_path),
        "--quick",
        "--seed",
        "42",
        "--output-dir",
        str(out_data),
        "--figures-dir",
        str(out_figs),
        "--report-path",
        str(out_report),
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=90)
    assert proc.returncode == 0, f"--quick failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    invalid_tokens = {"", "nan", "null", "none", "n/a", "inf", "-inf"}

    def _validate_csv_dir(csv_dir: Path) -> None:
        csv_files = sorted(csv_dir.glob("v070_*.csv"))
        assert len(csv_files) >= 5, f"Expected >= 5 v070_*.csv files in {csv_dir}, found {len(csv_files)}"
        combined_text_parts: List[str] = []
        for csv_path in csv_files:
            assert csv_path.stat().st_size > 0, f"Empty CSV: {csv_path}"
            combined_text_parts.append(csv_path.read_text(encoding="utf-8").lower())
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                cols = list(reader.fieldnames or [])
                rows = list(reader)
            assert len(cols) >= 4
            assert len(rows) >= 2, f"{csv_path.name} has too few rows: {len(rows)}"
            for idx, row in enumerate(rows):
                assert len(row) == len(cols)
                for col, val in row.items():
                    assert val is not None
                    cleaned = val.strip().lower()
                    assert cleaned not in invalid_tokens, (
                        f"{csv_path.name} row {idx} col {col} has invalid token {val!r}"
                    )

        combined = "\n".join(combined_text_parts)
        assert "ram" in combined, "CSVs must track Peak RAM Usage"
        assert "perplexity" in combined or "ppl" in combined, "CSVs must track End-to-End Perplexity"
        assert "4096" in combined and "8192" in combined, "CSVs must cover 4,096-8,192 contexts"
        assert ("100m" in combined or "100_000_000" in combined or "0.1b" in combined) and (
            "1b" in combined or "1000m" in combined or "1_000_000_000" in combined
        ), "CSVs must cover 100M-1B parameter scale profiles"

    # Validate isolated --quick outputs
    _validate_csv_dir(out_data)
    quick_pngs = sorted(out_figs.glob("*.png"))
    assert len(quick_pngs) >= 5, f"Expected >= 5 PNGs in --quick mode, got {len(quick_pngs)}"
    for png in quick_pngs:
        assert png.stat().st_size > 10_000
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert out_report.exists() and out_report.stat().st_size > 3000

    # Validate committed v0.7.0 deliverables in data/, reports/figures_v070/, reports/
    _validate_csv_dir(repo_root / "data")

    figs_dir = repo_root / "reports" / "figures_v070"
    assert figs_dir.exists(), f"Missing figures directory: {figs_dir}"
    committed_pngs = sorted(figs_dir.glob("*.png"))
    assert len(committed_pngs) >= 5, f"Expected >= 5 PNG figures in {figs_dir}"
    for fig_path in committed_pngs:
        assert fig_path.stat().st_size > 10_000, f"Figure too small: {fig_path}"
        hdr = fig_path.read_bytes()[:24]
        assert hdr[:8] == b"\x89PNG\r\n\x1a\n"
        width, height = struct.unpack(">II", hdr[16:24])
        assert width >= 1200, f"{fig_path.name} width {width} < 1200"
        assert height >= 600, f"{fig_path.name} height {height} < 600"
        aspect = width / float(height)
        assert 1.2 <= aspect <= 3.0, f"{fig_path.name} aspect {aspect:.2f} out of [1.2, 3.0]"
        with Image.open(fig_path) as im:
            assert im.size == (width, height)
            dpi = im.info.get("dpi")
            assert dpi is not None, f"{fig_path.name} missing DPI metadata"
            assert abs(dpi[0] - 300.0) <= 2.0 and abs(dpi[1] - 300.0) <= 2.0

    report_path = repo_root / "reports" / "DATA_ANALYSIS_V070_REPORT.md"
    assert report_path.exists() and report_path.stat().st_size > 3000
    report_text = report_path.read_text(encoding="utf-8")
    assert len(report_text.splitlines()) >= 100
    lower = report_text.lower()

    for kw in (
        "dataset overview",
        "statistical summary",
        "mean",
        "median",
        "std dev",
        "min",
        "max",
        "key findings",
        "visualizations",
        "recommendations",
        "v0.6.0",
        "v0.7.0",
        "peak ram",
        "perplexity",
    ):
        assert kw in lower, f"DATA_ANALYSIS_V070_REPORT.md missing required content: {kw!r}"

    table_seps = re.findall(r"^\|(?:\s*:?-+:?\s*\|)+$", report_text, flags=re.MULTILINE)
    assert len(table_seps) >= 5, f"Expected >= 5 markdown tables in report, found {len(table_seps)}"

    # Confirm v0.6.0 baseline data and reports remain intact
    for v060_csv in (
        "v060_lora_benchmark.csv",
        "v060_simpo_benchmark.csv",
        "v060_swa_benchmark.csv",
        "v060_server_benchmark.csv",
        "v060_safetensors_benchmark.csv",
    ):
        p = repo_root / "data" / v060_csv
        assert p.exists() and p.stat().st_size > 0, f"v0.6.0 baseline CSV damaged: {p}"
    assert (repo_root / "reports" / "DATA_ANALYSIS_V060_REPORT.md").exists()
    assert len(list((repo_root / "reports" / "figures_v060").glob("*.png"))) >= 5


# ---------------------------------------------------------------------------
# Scenario 8: Static Pure-NumPy Core Purity, Zero-Stub Scan & Packaging 0.7.0
# ---------------------------------------------------------------------------

def test_t4_s8_pure_numpy_core_purity_zero_stubs_and_packaging_070(repo_root: Path):
    """
    AST-scan every .py file in mini_transformer/:
    - Fail on any forbidden external dependency import.
    - Fail on any `raise NotImplementedError` stub.
    Verify mini_transformer.__version__ == "0.7.0", pyproject.toml/setup.py version "0.7.0",
    and every PROJECT.md public symbol is exported and importable from mini_transformer.
    """
    forbidden_modules = {
        "torch",
        "tensorflow",
        "jax",
        "transformers",
        "peft",
        "trl",
        "safetensors",
        "fastapi",
        "flask",
        "accelerate",
        "bitsandbytes",
        "datasets",
        "scipy",
        "sklearn",
        "pandas",
        "matplotlib",
    }

    pkg_dir = repo_root / "mini_transformer"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert len(py_files) >= 15

    allowed_abstract = {
        ("layers.py", "Module", "forward"),
        ("layers.py", "Module", "backward"),
        ("optimizer.py", "LRScheduler", "get_lr"),
    }

    def _check_not_implemented(
        node: ast.AST, fname: str, cls_name: str = "", fn_name: str = ""
    ) -> None:
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                _check_not_implemented(child, fname, node.name, fn_name)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in node.body:
                _check_not_implemented(child, fname, cls_name, node.name)
            return
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc_name = None
            if isinstance(node.exc, ast.Name):
                exc_name = node.exc.id
            elif isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name):
                exc_name = node.exc.func.id
            if exc_name == "NotImplementedError":
                assert (fname, cls_name, fn_name) in allowed_abstract, (
                    f"Forbidden NotImplementedError stub in {fname}:{node.lineno} ({cls_name}.{fn_name})"
                )
            return
        for child in ast.iter_child_nodes(node):
            _check_not_implemented(child, fname, cls_name, fn_name)

    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".")[0]
                    assert top_mod not in forbidden_modules, (
                        f"Forbidden import {alias.name!r} in {py_file.name}:{node.lineno}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top_mod = node.module.split(".")[0]
                    assert top_mod not in forbidden_modules, (
                        f"Forbidden import from {node.module!r} in {py_file.name}:{node.lineno}"
                    )
        _check_not_implemented(tree, py_file.name)

    import mini_transformer

    assert mini_transformer.__version__ == "0.7.0"
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    setup_text = (repo_root / "setup.py").read_text(encoding="utf-8")
    assert 'version = "0.7.0"' in pyproject_text
    assert 'version="0.7.0"' in setup_text or "version='0.7.0'" in setup_text

    expected_public_symbols = [
        "KVCache",
        "RingBufferKVCache",
        "CausalSelfAttention",
        "TransformerBlock",
        "MiniTransformer",
        "quantize_weights",
        "dequantize_weights",
        "quantize_weights_int4",
        "dequantize_weights_int4",
        "QuantizedLinear",
        "quantize_model",
        "save_gguf",
        "load_gguf",
        "convert_gguf_to_npz",
        "convert_npz_to_gguf",
        "save_model_gguf",
        "load_model_gguf",
        "save_safetensors",
        "load_safetensors",
        "open_safetensors",
        "save_quantized_safetensors",
        "load_quantized_safetensors",
        "convert_safetensors_to_npz",
        "LoRALinear",
        "DoRALinear",
        "QLoRALinear",
        "apply_lora",
        "apply_dora",
        "apply_qlora",
        "get_lora_params_and_grads",
        "save_adapter",
        "load_adapter",
        "merge_lora_weights",
        "unmerge_lora_weights",
        "SimPOLoss",
        "create_preference_dataset",
        "evaluate_simpo",
        "train_simpo",
        "ChatCompletionServer",
        "start_server",
        "create_server",
    ]
    for sym in expected_public_symbols:
        assert hasattr(mini_transformer, sym), f"mini_transformer missing public export {sym!r}"
        assert getattr(mini_transformer, sym) is not None, f"mini_transformer.{sym} is None"
        assert sym in mini_transformer.__all__, f"{sym!r} missing from mini_transformer.__all__"
