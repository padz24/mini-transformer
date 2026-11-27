"""
tests_e2e/v070/tier1_feature_coverage/test_t1_r1_fixes.py
Tier 1 Feature Coverage: v0.6.0 Anomaly & Bugfix Resolutions (R1.1-R1.4 / F1-F4).

Covers 20 opaque-box, deterministic tests (5 per feature):
- F1: LoRA Convergence Fix & Expanded Targets (attention + MLP, alpha/r & lr, auto-PEFT in train_sft)
- F2: SafeTensors Single-Buffer Write (16+ tensor 4 MB bit-exactness, multi-dtype, metadata, determinism, throughput stability)
- F3: SSE Streaming Micro-Batching (`stream_chunk_size`, per-request override, parity with stream=False, schema, chunk=1 compat)
- F4: SimPO Regularization & Validation Split (regularized loss, analytical gradcheck, val_data logging, margin control, v0.6.0 keys)
"""

import json
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from tests_e2e.v070.conftest import http_post_json


def _rel_error(grad_analytic: np.ndarray, grad_numeric: np.ndarray, eps: float = 1e-12) -> float:
    diff = float(np.linalg.norm(grad_analytic - grad_numeric))
    denom = max(float(np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric)), eps)
    return diff / denom


# =====================================================================
# F1: LoRA Convergence Fix & Expanded Targets (5 tests)
# =====================================================================


def test_t1_f1_apply_lora_expanded_targets_attention_and_mlp(tiny_transformer_factory):
    """Verify apply_lora adapts both attention (q/k/v/out_proj) and MLP (fc1/fc2 or w_gate/w_up/w_down)."""
    from mini_transformer.lora import LoRALinear, apply_lora, get_lora_params_and_grads

    relu_model = tiny_transformer_factory(
        seed=42, d_model=16, n_head=2, n_layer=2, d_ff=32, activation="relu", tie_weights=False
    )
    relu_targets = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    apply_lora(relu_model, r=4, lora_alpha=16.0, target_modules=relu_targets)

    for block in relu_model.blocks:
        for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            assert isinstance(getattr(block.attn, proj_name), LoRALinear)
        assert isinstance(block.ffn.fc1, LoRALinear)
        assert isinstance(block.ffn.fc2, LoRALinear)
    assert not isinstance(relu_model.lm_head, LoRALinear)

    relu_params = get_lora_params_and_grads(relu_model)
    assert len(relu_params) == 2 * 6 * 2  # 2 layers * 6 modules * (A, B)

    swiglu_model = tiny_transformer_factory(
        seed=42, d_model=16, n_head=2, n_layer=1, d_ff=32, activation="swiglu", tie_weights=False
    )
    swiglu_targets = ["q_proj", "k_proj", "v_proj", "out_proj", "w_gate", "w_up", "w_down"]
    apply_lora(swiglu_model, r=4, lora_alpha=16.0, target_modules=swiglu_targets)

    blk = swiglu_model.blocks[0]
    for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        assert isinstance(getattr(blk.attn, proj_name), LoRALinear)
    for mlp_name in ("w_gate", "w_up", "w_down"):
        assert isinstance(getattr(blk.ffn, mlp_name), LoRALinear)


def test_t1_f1_lora_higher_alpha_and_lr_reduces_sft_loss(
    tiny_transformer_factory, dummy_tokenizer, sample_sft_conversations
):
    """Verify expanded targets with higher alpha/r and higher relative lr steadily reduce SFT loss."""
    from mini_transformer.lora import apply_lora
    from mini_transformer.sft import train_sft

    model = tiny_transformer_factory(seed=42, d_model=16, n_head=2, n_layer=2, d_ff=32, block_size=64)
    apply_lora(
        model,
        r=4,
        lora_alpha=16.0,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    )

    np.random.seed(42)
    history = train_sft(
        model=model,
        tokenizer=dummy_tokenizer,
        conversations=sample_sft_conversations[:3],
        optimizer=None,
        num_steps=16,
        lr=1.5e-2,
        max_length=48,
    )

    losses = history["losses"]
    assert len(losses) == 16
    assert all(np.isfinite(val) for val in losses)
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.7 * losses[0]


def test_t1_f1_train_sft_auto_detects_peft_and_freezes_base(
    tiny_transformer_factory, dummy_tokenizer, sample_sft_conversations
):
    """Verify train_sft(..., optimizer=None) auto-detects LoRA params and leaves non-LoRA base weights frozen."""
    from mini_transformer.lora import apply_lora
    from mini_transformer.sft import train_sft

    model = tiny_transformer_factory(seed=42, d_model=16, n_head=2, n_layer=2, d_ff=32, block_size=64)
    apply_lora(
        model,
        r=4,
        lora_alpha=16.0,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    )

    tok_emb_before = model.tok_emb.params["W"].copy()
    lm_head_before = model.lm_head.params["W"].copy()
    ln1_gamma_before = model.blocks[0].ln1.params["gamma"].copy()
    q_base_before = model.blocks[0].attn.q_proj.params["W"].copy()
    fc1_base_before = model.blocks[0].ffn.fc1.params["W"].copy()

    history = train_sft(
        model=model,
        tokenizer=dummy_tokenizer,
        conversations=sample_sft_conversations[:2],
        optimizer=None,
        num_steps=6,
        lr=1e-2,
        max_length=48,
    )

    assert history["losses"][-1] < history["losses"][0]
    assert np.array_equal(model.tok_emb.params["W"], tok_emb_before)
    assert np.array_equal(model.lm_head.params["W"], lm_head_before)
    assert np.array_equal(model.blocks[0].ln1.params["gamma"], ln1_gamma_before)
    assert np.array_equal(model.blocks[0].attn.q_proj.params["W"], q_base_before)
    assert np.array_equal(model.blocks[0].ffn.fc1.params["W"], fc1_base_before)
    assert np.any(model.blocks[0].attn.q_proj.params["lora_B"] != 0.0)


def test_t1_f1_lora_merge_unmerge_equivalence_expanded_targets(tiny_transformer_factory):
    """Verify merge_lora_weights / unmerge_lora_weights preserve forward logits across attention+MLP adapters."""
    from mini_transformer.lora import apply_lora, merge_lora_weights, unmerge_lora_weights

    model = tiny_transformer_factory(seed=42, d_model=16, n_head=2, n_layer=2, d_ff=32, block_size=32)
    apply_lora(
        model,
        r=4,
        lora_alpha=16.0,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    )

    rng = np.random.default_rng(42)
    for block in model.blocks:
        for layer in (block.attn.q_proj, block.attn.k_proj, block.attn.v_proj, block.attn.out_proj, block.ffn.fc1, block.ffn.fc2):
            layer.params["lora_B"] = rng.normal(0.0, 0.05, size=layer.params["lora_B"].shape).astype(np.float32)

    model.eval()
    x = np.array([[1, 5, 8, 12, 4, 9]], dtype=np.int64)
    logits_unmerged = model.forward(x)

    merge_lora_weights(model)
    logits_merged = model.forward(x)
    assert np.allclose(logits_merged, logits_unmerged, atol=1e-4)

    unmerge_lora_weights(model)
    logits_restored = model.forward(x)
    assert np.allclose(logits_restored, logits_unmerged, atol=1e-5)


def test_t1_f1_lora_save_load_adapter_expanded_roundtrip(tiny_transformer_factory, temp_adapter_file):
    """Verify save_adapter / load_adapter roundtrip across expanded attention+MLP LoRA targets."""
    from mini_transformer.lora import apply_lora, get_lora_params_and_grads, load_adapter, save_adapter

    targets = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    model_src = tiny_transformer_factory(seed=42, d_model=16, n_head=2, n_layer=2, d_ff=32, block_size=32)
    model_dst = tiny_transformer_factory(seed=42, d_model=16, n_head=2, n_layer=2, d_ff=32, block_size=32)
    apply_lora(model_src, r=4, lora_alpha=16.0, target_modules=targets)
    apply_lora(model_dst, r=4, lora_alpha=16.0, target_modules=targets)

    rng = np.random.default_rng(123)
    for _, p, _ in get_lora_params_and_grads(model_src):
        p[...] = rng.normal(0.0, 0.05, size=p.shape).astype(p.dtype)

    save_adapter(model_src, str(temp_adapter_file))
    load_adapter(model_dst, str(temp_adapter_file))

    for (n1, p1, _), (n2, p2, _) in zip(
        get_lora_params_and_grads(model_src), get_lora_params_and_grads(model_dst)
    ):
        assert n1 == n2
        assert np.allclose(p1, p2, atol=1e-6)

    model_src.eval()
    model_dst.eval()
    x = np.array([[0, 4, 7, 11, 2]], dtype=np.int64)
    assert np.allclose(model_src.forward(x), model_dst.forward(x), atol=1e-5)


# =====================================================================
# F2: SafeTensors Single-Buffer Write (5 tests)
# =====================================================================


def test_t1_f2_safetensors_16_tensor_4mb_bit_exact_roundtrip(temp_safetensors_file):
    """Verify save_safetensors on a 16-tensor 4 MB bundle roundtrips bit-exactly (max_abs_diff == 0.0)."""
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    rng = np.random.default_rng(42)
    tensors = {
        f"layer_{i:02d}.weight": rng.standard_normal((256, 256)).astype(np.float32)
        for i in range(16)
    }
    save_safetensors(str(temp_safetensors_file), tensors)
    loaded = load_safetensors(str(temp_safetensors_file))

    assert set(loaded.keys()) == set(tensors.keys())
    for key, expected in tensors.items():
        assert loaded[key].dtype == expected.dtype
        assert loaded[key].shape == expected.shape
        assert float(np.max(np.abs(loaded[key] - expected))) == 0.0


def test_t1_f2_safetensors_multi_dtype_roundtrip(temp_safetensors_file):
    """Verify single-buffer save_safetensors roundtrips F32, F64, F16, BF16, I8, and U8."""
    from mini_transformer.safetensors import (
        bfloat16_to_float32,
        float32_to_bfloat16,
        load_safetensors,
        save_safetensors,
    )

    rng = np.random.default_rng(42)
    bf16_src = rng.standard_normal((16, 16)).astype(np.float32)
    tensors = {
        "t_f32": rng.standard_normal((16, 16)).astype(np.float32),
        "t_f64": rng.standard_normal((8, 8)).astype(np.float64),
        "t_f16": rng.standard_normal((16, 16)).astype(np.float16),
        "t_bf16": bf16_src,
        "t_i8": rng.integers(-128, 128, size=(32, 16), dtype=np.int8),
        "t_u8": rng.integers(0, 256, size=(32, 16), dtype=np.uint8),
    }
    save_safetensors(str(temp_safetensors_file), tensors, dtypes={"t_bf16": "BF16"})
    loaded = load_safetensors(str(temp_safetensors_file))

    for k in ("t_f32", "t_f64", "t_f16", "t_i8", "t_u8"):
        assert loaded[k].dtype == tensors[k].dtype
        assert np.array_equal(loaded[k], tensors[k])

    expected_bf16 = bfloat16_to_float32(float32_to_bfloat16(bf16_src))
    assert np.array_equal(loaded["t_bf16"], expected_bf16)


def test_t1_f2_safetensors_metadata_preservation(temp_safetensors_file):
    """Verify string metadata is preserved intact alongside a 16-tensor bundle."""
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    rng = np.random.default_rng(7)
    tensors = {f"w_{i:02d}": rng.standard_normal((32, 32)).astype(np.float32) for i in range(16)}
    metadata = {"format": "mini-transformer", "version": "0.7.0", "io_mode": "single-buffer"}

    save_safetensors(str(temp_safetensors_file), tensors, metadata=metadata)
    loaded, loaded_meta = load_safetensors(str(temp_safetensors_file), return_metadata=True)

    assert loaded_meta == metadata
    for k, arr in tensors.items():
        assert np.array_equal(loaded[k], arr)


def test_t1_f2_safetensors_deterministic_byte_identical_saves(tmp_path):
    """Verify repeated saves of the same tensor bundle and metadata emit byte-identical files."""
    from mini_transformer.safetensors import save_safetensors

    rng = np.random.default_rng(42)
    tensors = {f"blk.{i}.w": rng.standard_normal((64, 64)).astype(np.float32) for i in range(16)}
    metadata = {"seed": "42", "stage": "t1"}

    path_a = tmp_path / "run_a.safetensors"
    path_b = tmp_path / "run_b.safetensors"
    save_safetensors(str(path_a), tensors, metadata=metadata)
    save_safetensors(str(path_b), tensors, metadata=metadata)

    bytes_a = path_a.read_bytes()
    bytes_b = path_b.read_bytes()
    assert len(bytes_a) > 0
    assert bytes_a == bytes_b


def test_t1_f2_safetensors_4mb_16_tensors_no_sharp_regression_vs_2mb(tmp_path):
    """Verify 4 MB (16 tensors) single-buffer save avoids sharp throughput drop vs 2 MB (8 tensors)."""
    from mini_transformer.safetensors import load_safetensors, save_safetensors

    rng = np.random.default_rng(42)
    tensors_2mb = {f"t2_{i:02d}": rng.standard_normal((256, 256)).astype(np.float32) for i in range(8)}
    tensors_4mb = {f"t4_{i:02d}": rng.standard_normal((256, 256)).astype(np.float32) for i in range(16)}

    p2 = tmp_path / "bundle_2mb.safetensors"
    p4 = tmp_path / "bundle_4mb.safetensors"

    # Warmup
    save_safetensors(str(p2), tensors_2mb)
    save_safetensors(str(p4), tensors_4mb)

    def _median_throughput_mb_s(path: Path, bundle: Dict[str, np.ndarray], size_mb: float) -> float:
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            save_safetensors(str(path), bundle)
            times.append(time.perf_counter() - t0)
        med = float(np.median(times))
        return size_mb / max(med, 1e-6)

    tp_2mb = _median_throughput_mb_s(p2, tensors_2mb, 2.0)
    tp_4mb = _median_throughput_mb_s(p4, tensors_4mb, 4.0)

    assert tp_2mb > 20.0
    assert tp_4mb > 20.0
    assert tp_4mb >= 0.70 * tp_2mb, f"4MB throughput {tp_4mb:.2f} MB/s dropped sharply vs 2MB {tp_2mb:.2f} MB/s"
    loaded_4mb = load_safetensors(str(p4))
    assert len(loaded_4mb) == 16


# =====================================================================
# F3: SSE Streaming Micro-Batching (5 tests)
# =====================================================================


def test_t1_f3_sse_micro_batching_fewer_events_than_chunk_size_1(http_server_factory, sse_chunk_collector):
    """Verify ChatCompletionServer(stream_chunk_size=4) emits fewer SSE events than stream_chunk_size=1."""
    srv_1 = http_server_factory(stream_chunk_size=1)
    srv_4 = http_server_factory(stream_chunk_size=4)

    payload = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "1+1"}],
        "temperature": 0.0,
        "max_tokens": 12,
        "stream": True,
    }

    def _stream(base_url: str) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            return sse_chunk_collector(resp)

    res_1 = _stream(srv_1)
    res_4 = _stream(srv_4)

    assert res_1["done_received"] is True
    assert res_4["done_received"] is True
    assert len(res_1["tokens"]) >= 6
    assert res_4["full_text"] == res_1["full_text"]
    assert res_4["event_count"] < res_1["event_count"]


def test_t1_f3_sse_per_request_stream_chunk_size_override(http_server_factory, sse_chunk_collector):
    """Verify per-request 'stream_chunk_size' groups tokens into fewer SSE events dynamically."""
    base_url = http_server_factory(stream_chunk_size=2)

    def _stream_with_chunk(chunk_size: int) -> Dict[str, Any]:
        payload = {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "max_tokens": 12,
            "stream": True,
            "stream_chunk_size": chunk_size,
        }
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            return sse_chunk_collector(resp)

    res_1 = _stream_with_chunk(1)
    res_6 = _stream_with_chunk(6)

    assert res_1["done_received"] is True
    assert res_6["done_received"] is True
    assert len(res_1["tokens"]) >= 6
    assert res_6["full_text"] == res_1["full_text"]
    assert res_6["event_count"] < res_1["event_count"]


def test_t1_f3_sse_concatenated_text_matches_non_streaming(http_server_factory, sse_chunk_collector):
    """Verify concatenated micro-batched SSE delta text equals stream=False completion under temperature=0.0."""
    base_url = http_server_factory(stream_chunk_size=4)

    base_payload = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "2+2="}],
        "temperature": 0.0,
        "max_tokens": 10,
    }
    status, nonstream_data = http_post_json(
        f"{base_url}/v1/chat/completions", {**base_payload, "stream": False}
    )
    assert status == 200
    expected_text = nonstream_data["choices"][0]["message"]["content"]

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps({**base_payload, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        assert resp.status == 200
        stream_res = sse_chunk_collector(resp)

    assert stream_res["done_received"] is True
    assert len(expected_text) >= 6
    assert stream_res["full_text"] == expected_text


def test_t1_f3_sse_valid_openai_schema_role_and_done(http_server_factory, sse_chunk_collector):
    """Verify micro-batched SSE emits valid OpenAI chunk schema, role delta, finish_reason, and [DONE]."""
    base_url = http_server_factory(stream_chunk_size=3)

    payload = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "test"}],
        "temperature": 0.0,
        "max_tokens": 7,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        assert resp.status == 200
        assert "text/event-stream" in resp.headers.get("Content-Type", "")
        res = sse_chunk_collector(resp)

    assert res["done_received"] is True
    assert res["raw_lines"][-1] == "data: [DONE]"
    chunks = res["chunks"]
    assert len(chunks) >= 2

    for chunk in chunks:
        assert chunk.get("object") == "chat.completion.chunk"
        assert "id" in chunk and "created" in chunk and "model" in chunk
        assert isinstance(chunk.get("choices"), list) and len(chunk["choices"]) == 1
        assert "delta" in chunk["choices"][0]

    assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
    assert chunks[-1]["choices"][0].get("finish_reason") in ("stop", "length")
    assert len(res["tokens"]) >= 1 and len(res["full_text"]) > 0


def test_t1_f3_sse_chunk_size_1_backward_compatibility(http_server_factory, sse_chunk_collector):
    """Verify stream_chunk_size=1 preserves v0.6.0 token-by-token SSE compatibility."""
    base_url = http_server_factory(stream_chunk_size=1)
    payload = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "abc"}],
        "temperature": 0.0,
        "max_tokens": 5,
    }
    status, nonstream = http_post_json(f"{base_url}/v1/chat/completions", {**payload, "stream": False})
    assert status == 200

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps({**payload, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        assert resp.status == 200
        res = sse_chunk_collector(resp)

    assert res["done_received"] is True
    assert len(res["tokens"]) >= 1
    assert res["full_text"] == nonstream["choices"][0]["message"]["content"]


# =====================================================================
# F4: SimPO Regularization & Validation Split (5 tests)
# =====================================================================


def test_t1_f4_simpo_loss_regularized_positive_finite():
    """Verify SimPOLoss with label_smoothing, sft_weight, and kl_weight computes finite positive loss."""
    from mini_transformer.simpo import SimPOLoss

    rng = np.random.default_rng(42)
    B, T, V = 2, 5, 8
    c_logits = rng.standard_normal((B, T, V)).astype(np.float32)
    r_logits = rng.standard_normal((B, T, V)).astype(np.float32)
    c_targets = rng.integers(0, V, size=(B, T))
    r_targets = rng.integers(0, V, size=(B, T))
    mask = np.array([[0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0]], dtype=np.float32)

    base_loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
    reg_loss_fn = SimPOLoss(beta=2.0, gamma=1.0, label_smoothing=0.1, sft_weight=0.1, kl_weight=0.05)

    base_loss = base_loss_fn.forward(c_logits, c_targets, mask, r_logits, r_targets, mask)
    reg_loss = reg_loss_fn.forward(c_logits, c_targets, mask, r_logits, r_targets, mask)

    assert np.isfinite(reg_loss) and reg_loss > 0.0
    assert reg_loss != base_loss


def test_t1_f4_simpo_regularized_analytical_gradcheck():
    """Verify analytical backward() of regularized SimPOLoss matches finite-difference gradients."""
    from mini_transformer.simpo import SimPOLoss

    rng = np.random.default_rng(42)
    B, T, V = 2, 4, 5
    c_logits = rng.standard_normal((B, T, V)).astype(np.float64)
    r_logits = rng.standard_normal((B, T, V)).astype(np.float64)
    c_targets = rng.integers(0, V, size=(B, T))
    r_targets = rng.integers(0, V, size=(B, T))
    c_mask = np.array([[0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]], dtype=np.float64)
    r_mask = np.array([[0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]], dtype=np.float64)

    loss_fn = SimPOLoss(beta=2.0, gamma=0.5, label_smoothing=0.1, sft_weight=0.2, kl_weight=0.1)
    loss_fn.forward(c_logits, c_targets, c_mask, r_logits, r_targets, r_mask)
    grad_c, grad_r = loss_fn.backward()

    # Prompt positions remain zero
    assert np.all(grad_c[:, 0, :] == 0.0)
    assert np.all(grad_r[:, 0, :] == 0.0)

    eps = 1e-5
    num_c = np.zeros_like(c_logits)
    num_r = np.zeros_like(r_logits)

    for b in range(B):
        for t in range(T):
            for v in range(V):
                c_pos = c_logits.copy()
                c_pos[b, t, v] += eps
                c_neg = c_logits.copy()
                c_neg[b, t, v] -= eps
                num_c[b, t, v] = (
                    loss_fn.forward(c_pos, c_targets, c_mask, r_logits, r_targets, r_mask)
                    - loss_fn.forward(c_neg, c_targets, c_mask, r_logits, r_targets, r_mask)
                ) / (2.0 * eps)

                r_pos = r_logits.copy()
                r_pos[b, t, v] += eps
                r_neg = r_logits.copy()
                r_neg[b, t, v] -= eps
                num_r[b, t, v] = (
                    loss_fn.forward(c_logits, c_targets, c_mask, r_pos, r_targets, r_mask)
                    - loss_fn.forward(c_logits, c_targets, c_mask, r_neg, r_targets, r_mask)
                ) / (2.0 * eps)

    assert _rel_error(grad_c, num_c) < 1e-4
    assert _rel_error(grad_r, num_r) < 1e-4


def test_t1_f4_train_simpo_with_val_data_and_eval_every(
    tiny_transformer_factory, dummy_tokenizer, sample_preference_pairs, val_preference_pairs
):
    """Verify train_simpo(..., val_data=..., eval_every=2) decreases train loss and logs validation metrics."""
    from mini_transformer.simpo import train_simpo

    model = tiny_transformer_factory(seed=42, block_size=64)
    res = train_simpo(
        model=model,
        tokenizer=dummy_tokenizer,
        preference_data=sample_preference_pairs,
        num_steps=6,
        beta=2.0,
        gamma=0.5,
        lr=2e-3,
        max_length=48,
        label_smoothing=0.1,
        sft_weight=0.05,
        val_data=val_preference_pairs,
        eval_every=2,
    )

    assert res["final_loss"] < res["initial_loss"]
    assert res["val_steps"] == [2, 4, 6]
    assert len(res["val_losses"]) == 3
    assert len(res["val_win_rates"]) == 3
    assert len(res["val_perplexities"]) == 3
    assert all(np.isfinite(v) for v in res["val_losses"])
    assert all(0.0 <= w <= 1.0 for w in res["val_win_rates"])


def test_t1_f4_simpo_regularization_curbs_margin_explosion(
    tiny_transformer_factory, dummy_tokenizer, sample_preference_pairs
):
    """Verify label_smoothing + sft_weight + kl_weight curb unchecked margin explosion vs unregularized SimPO."""
    from mini_transformer.simpo import train_simpo

    model_unreg = tiny_transformer_factory(seed=42, block_size=64)
    model_reg = tiny_transformer_factory(seed=42, block_size=64)

    res_unreg = train_simpo(
        model=model_unreg,
        tokenizer=dummy_tokenizer,
        preference_data=sample_preference_pairs,
        num_steps=10,
        beta=2.0,
        gamma=0.5,
        lr=4e-3,
        max_length=48,
        label_smoothing=0.0,
        sft_weight=0.0,
        kl_weight=0.0,
    )
    res_reg = train_simpo(
        model=model_reg,
        tokenizer=dummy_tokenizer,
        preference_data=sample_preference_pairs,
        num_steps=10,
        beta=2.0,
        gamma=0.5,
        lr=4e-3,
        max_length=48,
        label_smoothing=0.15,
        sft_weight=0.1,
        kl_weight=0.1,
    )

    assert np.isfinite(res_reg["final_loss"]) and np.isfinite(res_reg["final_margin"])
    assert res_reg["final_margin"] < res_unreg["final_margin"]


def test_t1_f4_train_simpo_preserves_v060_return_keys(
    tiny_transformer_factory, dummy_tokenizer, sample_preference_pairs
):
    """Verify train_simpo preserves all v0.6.0 return dictionary keys."""
    from mini_transformer.simpo import train_simpo

    model = tiny_transformer_factory(seed=42, block_size=64)
    res = train_simpo(
        model=model,
        tokenizer=dummy_tokenizer,
        preference_data=sample_preference_pairs,
        num_steps=3,
        max_length=48,
    )

    expected_v060_keys = {
        "losses",
        "loss",
        "initial_loss",
        "final_loss",
        "margins",
        "margin",
        "initial_margin",
        "final_margin",
        "rewards_chosen",
        "rewards_rejected",
        "loss_decreased",
        "margin_increased",
        "num_steps",
    }
    assert expected_v060_keys.issubset(res.keys())
    assert res["num_steps"] == 3
