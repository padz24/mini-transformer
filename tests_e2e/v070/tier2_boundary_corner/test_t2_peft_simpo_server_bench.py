"""
tests_e2e/v070/tier2_boundary_corner/test_t2_peft_simpo_server_bench.py
Tier 2: Boundary, Corner & Error-Rejection E2E Tests for mini-transformer v0.7.0.

Covers (43 opaque-box tests):
- F1: LoRA Convergence Fix & Expanded Target Boundaries (5 tests)
- F3: Chunked / Micro-Batched SSE Streaming Boundaries (5 tests)
- F4: SimPO Regularization & Validation Split Boundaries (6 tests)
- F7: DoRA & QLoRA Boundaries (6 tests)
- F8: SimPO Multi-Metric Evaluation Boundaries (5 tests)
- F10: Concurrent Batching Server Boundaries (5 tests)
- F11: Pure NumPy Compliance & v0.7.0 Packaging Boundaries (5 tests)
- F12: Benchmark CSVs, 300-DPI Figures & SKILL.md Report Boundaries (6 tests)

All v0.7.0-only module and symbol imports are kept lazy inside test functions.
"""

import ast
import csv
import importlib
import importlib.metadata
import json
import math
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

from tests_e2e.v070.conftest import http_get_json, http_post_json


# =====================================================================
# Feature F1: LoRA Fix Boundaries (5 tests)
# =====================================================================


def test_t2_f1_lora_rank_zero_acts_as_frozen_base():
    """LoRALinear(r=0) acts as a frozen base Linear layer with zero-sized adapters."""
    from mini_transformer.lora import LoRALinear

    np.random.seed(42)
    layer = LoRALinear(16, 12, r=0, lora_alpha=8.0, bias=True)
    assert layer.params["lora_A"].shape == (16, 0)
    assert layer.params["lora_B"].shape == (0, 12)

    X = np.random.RandomState(42).randn(2, 5, 16).astype(np.float32)
    expected = np.matmul(X, layer.params["W"]) + layer.params["b"]
    out = layer.forward(X)
    assert np.allclose(out, expected, atol=1e-6)

    grad_out = np.ones_like(out)
    grad_X = layer.backward(grad_out)
    assert grad_X.shape == X.shape
    assert np.all(np.isfinite(grad_X))
    assert np.all(layer.grads["W"] == 0.0)
    assert np.all(layer.grads["b"] == 0.0)

    layer.merge_weights()
    assert layer.merged is True
    assert np.allclose(layer.forward(X), expected, atol=1e-6)
    layer.unmerge_weights()
    assert layer.merged is False


def test_t2_f1_lora_minimal_rank_one_updates_cleanly(
    tiny_transformer_factory, dummy_tokenizer, sample_sft_conversations
):
    """Minimal rank r=1 with expanded attention+MLP targets updates adapters via train_sft without mutating base W."""
    from mini_transformer.lora import apply_lora, get_lora_params_and_grads
    from mini_transformer.sft import train_sft

    model = tiny_transformer_factory(seed=42, vocab_size=32, d_model=16, n_head=2, n_layer=2, block_size=64)
    apply_lora(model, r=1, lora_alpha=4.0, target_modules=["q_proj", "v_proj", "fc1", "fc2"])

    lora_items = get_lora_params_and_grads(model)
    assert len(lora_items) > 0
    for name, p, _ in lora_items:
        assert 1 in p.shape, f"Expected rank-1 tensor for {name}, got {p.shape}"

    base_q0 = model.blocks[0].attn.q_proj.params["W"].copy()
    base_fc1 = model.blocks[0].ffn.fc1.params["W"].copy()
    initial_B = [p.copy() for name, p, _ in lora_items if name.endswith("lora_B")]

    metrics = train_sft(
        model,
        dummy_tokenizer,
        sample_sft_conversations[:2],
        optimizer=None,
        num_steps=3,
        lr=5e-3,
        verbose=False,
    )
    assert len(metrics["losses"]) == 3
    assert all(math.isfinite(x) for x in metrics["losses"])
    assert np.array_equal(model.blocks[0].attn.q_proj.params["W"], base_q0)
    assert np.array_equal(model.blocks[0].ffn.fc1.params["W"], base_fc1)

    updated_B = [p for name, p, _ in get_lora_params_and_grads(model) if name.endswith("lora_B")]
    assert any(not np.allclose(b0, b1) for b0, b1 in zip(initial_B, updated_B))


def test_t2_f1_lora_backward_while_merged_raises_runtimeerror():
    """Calling LoRALinear.backward() while merged=True must raise RuntimeError."""
    from mini_transformer.lora import LoRALinear

    layer = LoRALinear(16, 16, r=2, lora_alpha=4.0)
    layer.params["lora_B"][:] = 0.05
    X = np.random.RandomState(42).randn(1, 3, 16).astype(np.float32)

    layer.merge_weights()
    _ = layer.forward(X)
    with pytest.raises(RuntimeError):
        layer.backward(np.ones((1, 3, 16), dtype=np.float32))

    layer.unmerge_weights()
    _ = layer.forward(X)
    grad_X = layer.backward(np.ones((1, 3, 16), dtype=np.float32))
    assert grad_X.shape == X.shape


def test_t2_f1_lora_double_merge_and_unmerged_unmerge_raise_runtimeerror(tiny_transformer_factory):
    """Double merge_weights() and unmerged unmerge_weights() raise RuntimeError on layers and models."""
    from mini_transformer.lora import (
        LoRALinear,
        apply_lora,
        merge_lora_weights,
        unmerge_lora_weights,
    )

    layer = LoRALinear(8, 8, r=2, lora_alpha=4.0)
    with pytest.raises(RuntimeError):
        layer.unmerge_weights()

    layer.merge_weights()
    with pytest.raises(RuntimeError):
        layer.merge_weights()
    layer.unmerge_weights()

    model = tiny_transformer_factory(seed=42)
    apply_lora(model, r=2, lora_alpha=4.0)
    with pytest.raises(RuntimeError):
        unmerge_lora_weights(model)
    merge_lora_weights(model)
    with pytest.raises(RuntimeError):
        merge_lora_weights(model)
    unmerge_lora_weights(model)


def test_t2_f1_lora_tie_weights_skips_lm_head(tiny_transformer_factory):
    """When tie_weights=True, apply_lora must skip lm_head to avoid breaking TiedLinear."""
    from mini_transformer.layers import TiedLinear
    from mini_transformer.lora import LoRALinear, apply_lora

    model = tiny_transformer_factory(seed=42, tie_weights=True)
    assert isinstance(model.lm_head, TiedLinear)

    apply_lora(model, r=2, lora_alpha=4.0, target_modules=["q_proj", "v_proj", "lm_head"])
    assert isinstance(model.lm_head, TiedLinear)
    assert not isinstance(model.lm_head, LoRALinear)
    assert isinstance(model.blocks[0].attn.q_proj, LoRALinear)


# =====================================================================
# Feature F3: Chunked / Micro-Batched SSE Streaming Boundaries (5 tests)
# =====================================================================


def test_t2_f3_invalid_stream_chunk_size_returns_http_400(ephemeral_http_server):
    """Invalid stream_chunk_size (0, -1, bool True, str, float) returns HTTP 400 OpenAI error JSON."""
    from mini_transformer.server import ChatCompletionServer

    base_url = ephemeral_http_server
    url = f"{base_url}/v1/chat/completions"

    for bad_chunk in (0, -1, True, False, "abc", 2.5):
        status, body = http_post_json(
            url,
            {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "max_tokens": 4,
                "stream_chunk_size": bad_chunk,
            },
        )
        assert status == 400, f"Expected HTTP 400 for stream_chunk_size={bad_chunk!r}, got {status}: {body}"
        assert "error" in body

    for bad_srv_chunk in (0, -2, True, "bad"):
        with pytest.raises(ValueError):
            ChatCompletionServer(model=None, tokenizer=None, host="127.0.0.1", port=0, stream_chunk_size=bad_srv_chunk)


def test_t2_f3_stream_chunk_size_larger_than_max_tokens_flushes_remainder(
    ephemeral_http_server, sse_chunk_collector
):
    """When stream_chunk_size > max_tokens, buffered <k tokens flush cleanly before finish_reason and [DONE]."""
    base_url = ephemeral_http_server
    payload = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "max_tokens": 5,
        "stream_chunk_size": 16,
        "temperature": 0.0,
        "seed": 42,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        assert resp.status == 200
        parsed = sse_chunk_collector(resp)

    assert parsed["done_received"] is True
    assert parsed["event_count"] >= 2  # role + content/final chunks
    assert parsed["chunks"][-1]["choices"][0]["finish_reason"] in ("stop", "length")

    # Compare with stream=False parity
    status_ns, body_ns = http_post_json(
        f"{base_url}/v1/chat/completions",
        {**payload, "stream": False},
    )
    assert status_ns == 200
    assert len(parsed["tokens"]) >= 1 and len(parsed["full_text"]) > 0
    assert parsed["full_text"] == body_ns["choices"][0]["message"]["content"]


def test_t2_f3_max_tokens_zero_streaming_emits_role_stop_done(
    ephemeral_http_server, sse_chunk_collector
):
    """max_tokens=0 with stream=True sends role delta + stop chunk + [DONE] without hanging or 500."""
    base_url = ephemeral_http_server
    payload = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        "max_tokens": 0,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        assert resp.status == 200
        parsed = sse_chunk_collector(resp)

    assert parsed["done_received"] is True
    assert parsed["full_text"] == ""
    assert parsed["event_count"] >= 2
    assert parsed["chunks"][0]["choices"][0]["delta"].get("role") == "assistant"
    assert parsed["chunks"][-1]["choices"][0]["finish_reason"] == "stop"


def test_t2_f3_stream_chunk_size_one_matches_nonstream_and_chunked_output(
    ephemeral_http_server, sse_chunk_collector
):
    """stream_chunk_size=1 and stream_chunk_size=4 yield identical concatenated text to stream=False."""
    base_url = ephemeral_http_server
    common = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "1+1"}],
        "max_tokens": 10,
        "temperature": 0.0,
        "seed": 42,
    }
    status_ns, body_ns = http_post_json(
        f"{base_url}/v1/chat/completions",
        {**common, "stream": False},
    )
    assert status_ns == 200
    expected_text = body_ns["choices"][0]["message"]["content"]
    assert len(expected_text) >= 6

    for chunk_sz in (1, 4):
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps({**common, "stream": True, "stream_chunk_size": chunk_sz}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            parsed = sse_chunk_collector(resp)
        assert parsed["done_received"] is True
        assert parsed["full_text"] == expected_text


def test_t2_f3_malformed_json_and_unsupported_method(ephemeral_http_server):
    """Malformed JSON body returns HTTP 400; unsupported HTTP method returns HTTP 405."""
    base_url = ephemeral_http_server

    bad_req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=b"{bad json body",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_bad:
        urllib.request.urlopen(bad_req, timeout=3.0)
    assert exc_bad.value.code == 400

    method_req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        method="GET",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_method:
        urllib.request.urlopen(method_req, timeout=3.0)
    assert exc_method.value.code == 405


# =====================================================================
# Feature F4: SimPO Regularization & Validation Boundaries (6 tests)
# =====================================================================


def test_t2_f4_zero_regularization_matches_v060_simpo_exact():
    """(label_smoothing=0.0, sft_weight=0.0, kl_weight=0.0) matches exact v0.6.0 SimPOLoss values."""
    from mini_transformer.simpo import SimPOLoss

    rng = np.random.RandomState(42)
    c_logits = rng.randn(2, 6, 16)
    r_logits = rng.randn(2, 7, 16)
    c_targets = rng.randint(0, 16, size=(2, 6))
    r_targets = rng.randint(0, 16, size=(2, 7))
    c_mask = np.array([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 0, 0]], dtype=np.float32)
    r_mask = np.array([[0, 0, 1, 1, 1, 1, 1], [0, 1, 1, 0, 0, 0, 0]], dtype=np.float32)

    loss_default = SimPOLoss(beta=2.0, gamma=1.0)
    loss_explicit = SimPOLoss(
        beta=2.0, gamma=1.0, label_smoothing=0.0, sft_weight=0.0, kl_weight=0.0
    )

    val_d = loss_default.forward(c_logits, c_targets, c_mask, r_logits, r_targets, r_mask)
    val_e = loss_explicit.forward(c_logits, c_targets, c_mask, r_logits, r_targets, r_mask)
    assert val_d == val_e
    assert np.array_equal(loss_default.delta_r, loss_explicit.delta_r)

    gc_d, gr_d = loss_default.backward()
    gc_e, gr_e = loss_explicit.backward()
    assert np.array_equal(gc_d, gc_e)
    assert np.array_equal(gr_d, gr_e)


def test_t2_f4_invalid_hyperparams_raise_valueerror():
    """Invalid beta <= 0, eps <= 0, negative sft/kl weights, or out-of-range label_smoothing raise ValueError."""
    from mini_transformer.simpo import SimPOLoss

    for bad_beta in (0.0, -1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            SimPOLoss(beta=bad_beta)

    for bad_eps in (0.0, -1e-6, float("nan")):
        with pytest.raises(ValueError):
            SimPOLoss(eps=bad_eps)

    for bad_ls in (-0.01, 0.5, 0.75, 1.0, float("nan")):
        with pytest.raises(ValueError):
            SimPOLoss(label_smoothing=bad_ls)

    for bad_w in (-0.1, -1.0, float("nan")):
        with pytest.raises(ValueError):
            SimPOLoss(sft_weight=bad_w)
        with pytest.raises(ValueError):
            SimPOLoss(kl_weight=bad_w)


def test_t2_f4_all_zero_response_mask_raises_valueerror():
    """All-zero response mask for any chosen or rejected sample must raise ValueError."""
    from mini_transformer.simpo import SimPOLoss

    loss_fn = SimPOLoss(beta=2.0, gamma=1.0, label_smoothing=0.1, sft_weight=0.1, kl_weight=0.05)
    c_logits = np.zeros((2, 4, 8))
    r_logits = np.zeros((2, 4, 8))
    targets = np.zeros((2, 4), dtype=np.int64)

    # Second sample has zero chosen mask sum
    bad_c_mask = np.array([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=np.float32)
    ok_r_mask = np.ones((2, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        loss_fn.forward(c_logits, targets, bad_c_mask, r_logits, targets, ok_r_mask)

    # First sample has zero rejected mask sum
    ok_c_mask = np.ones((2, 4), dtype=np.float32)
    bad_r_mask = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.float32)
    with pytest.raises(ValueError):
        loss_fn.forward(c_logits, targets, ok_c_mask, r_logits, targets, bad_r_mask)


def test_t2_f4_backward_before_forward_raises_runtimeerror():
    """Calling SimPOLoss.backward() before forward() must raise RuntimeError."""
    from mini_transformer.simpo import SimPOLoss

    loss_fn = SimPOLoss(label_smoothing=0.1, sft_weight=0.1, kl_weight=0.05)
    with pytest.raises(RuntimeError):
        loss_fn.backward()


def test_t2_f4_empty_val_data_vs_none_behavior(
    tiny_transformer_factory, extended_tokenizer, sample_preference_pairs
):
    """val_data=None skips validation cleanly; val_data=[] raises ValueError in train_simpo & evaluate_simpo."""
    from mini_transformer.simpo import SimPOLoss, evaluate_simpo, train_simpo

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=128)
    res_none = train_simpo(
        model,
        extended_tokenizer,
        sample_preference_pairs,
        num_steps=2,
        val_data=None,
        label_smoothing=0.05,
        sft_weight=0.1,
        kl_weight=0.05,
    )
    assert "val_losses" not in res_none or len(res_none.get("val_losses", [])) == 0

    with pytest.raises(ValueError):
        train_simpo(
            model,
            extended_tokenizer,
            sample_preference_pairs,
            num_steps=2,
            val_data=[],
        )

    with pytest.raises(ValueError):
        evaluate_simpo(model, SimPOLoss(), [], extended_tokenizer)


def test_t2_f4_invalid_num_steps_or_eval_every_raises_valueerror(
    tiny_transformer_factory, extended_tokenizer, sample_preference_pairs, val_preference_pairs
):
    """num_steps <= 0 or eval_every <= 0 (with val_data) raise ValueError."""
    from mini_transformer.simpo import train_simpo

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=128)
    with pytest.raises(ValueError):
        train_simpo(model, extended_tokenizer, sample_preference_pairs, num_steps=0)

    with pytest.raises(ValueError):
        train_simpo(
            model,
            extended_tokenizer,
            sample_preference_pairs,
            num_steps=2,
            val_data=val_preference_pairs,
            eval_every=0,
        )


# =====================================================================
# Feature F7: DoRA & QLoRA Boundaries (6 tests)
# =====================================================================


def test_t2_f7_dora_rank_zero_rank_one_and_no_bias():
    """DoRALinear handles r=0 (frozen normalized base), r=1 minimal rank, and bias=False."""
    from mini_transformer.lora import DoRALinear

    np.random.seed(42)
    dora_r0 = DoRALinear(16, 12, r=0, lora_alpha=4.0, bias=False)
    assert "b" not in dora_r0.params
    assert dora_r0.params["lora_A"].shape == (16, 0)
    assert dora_r0.params["lora_B"].shape == (0, 12)
    X = np.random.RandomState(42).randn(2, 3, 16).astype(np.float32)
    out0 = dora_r0.forward(X)
    assert out0.shape == (2, 3, 12) and np.all(np.isfinite(out0))
    grad_x0 = dora_r0.backward(np.ones_like(out0))
    assert grad_x0.shape == X.shape and np.all(np.isfinite(grad_x0))

    dora_r1 = DoRALinear(16, 12, r=1, lora_alpha=2.0, bias=False)
    assert "b" not in dora_r1.params
    assert dora_r1.params["lora_A"].shape == (16, 1)
    assert dora_r1.params["lora_B"].shape == (1, 12)
    assert dora_r1.params["lora_magnitude"].shape == (1, 12) or dora_r1.params["lora_magnitude"].shape == (12,)
    dora_r1.params["lora_B"][:] = 0.05
    out1 = dora_r1.forward(X)
    grad_x1 = dora_r1.backward(np.ones_like(out1))
    assert out1.shape == (2, 3, 12) and np.all(np.isfinite(out1))
    assert grad_x1.shape == X.shape and np.all(np.isfinite(grad_x1))


def test_t2_f7_dora_zero_norm_column_protected_by_eps():
    """DoRALinear protects division by zero-norm weight columns via eps in forward & backward."""
    from mini_transformer.lora import DoRALinear

    np.random.seed(42)
    layer = DoRALinear(8, 6, r=2, lora_alpha=4.0, bias=True, eps=1e-8)
    layer.params["W"][:, 0] = 0.0
    layer.params["W"][:, 1] = 1e-12
    layer.params["lora_B"][:] = 0.0
    if "lora_magnitude" in layer.params:
        layer.params["lora_magnitude"][:] = np.sqrt(
            np.sum(layer.params["W"] ** 2, axis=0, keepdims=True) + 1e-8 ** 2
        ).reshape(layer.params["lora_magnitude"].shape)

    X = np.random.RandomState(42).randn(2, 4, 8).astype(np.float32)
    out = layer.forward(X)
    assert np.all(np.isfinite(out))

    grad_X = layer.backward(np.ones_like(out))
    assert np.all(np.isfinite(grad_X))
    for gname, g in layer.grads.items():
        assert np.all(np.isfinite(g)), f"Non-finite gradient in DoRALinear.{gname}"


def test_t2_f7_dora_backward_merged_and_double_merge_unmerge_raise_runtimeerror():
    """DoRALinear raises RuntimeError on backward() while merged, double merge, and unmerged unmerge."""
    from mini_transformer.lora import DoRALinear

    np.random.seed(42)
    layer = DoRALinear(12, 10, r=2, lora_alpha=4.0)
    layer.params["lora_B"][:] = 0.1
    X = np.random.RandomState(42).randn(2, 3, 12).astype(np.float32)
    out_before = layer.forward(X)

    with pytest.raises(RuntimeError):
        layer.unmerge_weights()

    layer.merge_weights()
    out_merged = layer.forward(X)
    assert np.allclose(out_merged, out_before, atol=1e-5)

    with pytest.raises(RuntimeError):
        layer.merge_weights()
    with pytest.raises(RuntimeError):
        layer.backward(np.ones_like(out_merged))

    layer.unmerge_weights()
    out_after = layer.forward(X)
    assert np.allclose(out_after, out_before, atol=1e-5)


def test_t2_f7_qlora_bits_4_8_double_quant_and_invalid_args():
    """QLoRALinear supports bits=4, bits=8, double_quant=True and rejects invalid bits/group_size/r."""
    from mini_transformer.layers import Linear
    from mini_transformer.lora import QLoRALinear

    np.random.seed(42)
    base = Linear(16, 32, bias=True)
    X = np.random.RandomState(42).randn(2, 4, 16).astype(np.float32)

    for bits, dq in ((4, False), (4, True), (8, False), (8, True)):
        ql = QLoRALinear.from_linear(base, r=2, lora_alpha=4.0, bits=bits, group_size=16, double_quant=dq)
        ql.params["lora_B"][:] = 0.05
        out = ql.forward(X)
        assert out.shape == (2, 4, 32) and np.all(np.isfinite(out))
        gx = ql.backward(np.ones_like(out))
        assert gx.shape == X.shape and np.all(np.isfinite(gx))
        assert np.all(np.isfinite(ql.grads["lora_A"]))
        assert np.all(np.isfinite(ql.grads["lora_B"]))

    for bad_bits in (3, 16, 0, True):
        with pytest.raises(ValueError):
            QLoRALinear(16, 32, r=2, bits=bad_bits)

    for bad_gs in (0, -4, True):
        with pytest.raises(ValueError):
            QLoRALinear(16, 32, r=2, bits=4, group_size=bad_gs)

    with pytest.raises(ValueError):
        QLoRALinear(16, 32, r=-1, bits=4)


def test_t2_f7_apply_dora_and_qlora_tie_weights_skip_lm_head(tiny_transformer_factory):
    """apply_dora and apply_qlora with tie_weights=True must skip lm_head (keep TiedLinear)."""
    from mini_transformer.layers import TiedLinear
    from mini_transformer.lora import DoRALinear, QLoRALinear, apply_dora, apply_qlora

    m_dora = tiny_transformer_factory(seed=42, tie_weights=True)
    apply_dora(m_dora, r=2, lora_alpha=4.0, target_modules=["q_proj", "lm_head"])
    assert isinstance(m_dora.lm_head, TiedLinear)
    assert isinstance(m_dora.blocks[0].attn.q_proj, DoRALinear)

    m_qlora = tiny_transformer_factory(seed=42, tie_weights=True)
    apply_qlora(m_qlora, r=2, lora_alpha=4.0, bits=4, group_size=16, target_modules=["q_proj", "lm_head"])
    assert isinstance(m_qlora.lm_head, TiedLinear)
    assert isinstance(m_qlora.blocks[0].attn.q_proj, QLoRALinear)


def test_t2_f7_qlora_backward_while_merged_raises_runtimeerror():
    """QLoRALinear raises RuntimeError on backward() while merged and on double merge."""
    from mini_transformer.lora import QLoRALinear

    ql = QLoRALinear(16, 16, r=2, lora_alpha=4.0, bits=4, group_size=16)
    ql.params["lora_B"][:] = 0.05
    X = np.random.RandomState(42).randn(1, 3, 16).astype(np.float32)

    ql.merge_weights()
    _ = ql.forward(X)
    with pytest.raises(RuntimeError):
        ql.backward(np.ones((1, 3, 16), dtype=np.float32))
    with pytest.raises(RuntimeError):
        ql.merge_weights()


# =====================================================================
# Feature F8: SimPO Multi-Metric Evaluation Boundaries (5 tests)
# =====================================================================


def test_t2_f8_evaluate_simpo_single_pair_returns_finite_metrics(
    tiny_transformer_factory, extended_tokenizer, val_preference_pairs
):
    """evaluate_simpo on a single preference pair returns all 8 finite metrics."""
    from mini_transformer.simpo import SimPOLoss, evaluate_simpo

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=128)
    metrics = evaluate_simpo(
        model,
        SimPOLoss(beta=2.0, gamma=1.0),
        val_preference_pairs[:1],
        extended_tokenizer,
    )
    expected_keys = {
        "val_loss",
        "val_win_rate",
        "val_margin",
        "val_perplexity",
        "val_avg_chosen_length",
        "val_avg_rejected_length",
        "val_reward_chosen",
        "val_reward_rejected",
    }
    assert expected_keys.issubset(metrics.keys())
    for k in expected_keys:
        assert math.isfinite(metrics[k]), f"{k} is not finite: {metrics[k]}"
    assert 0.0 <= metrics["val_win_rate"] <= 1.0
    assert metrics["val_perplexity"] >= 1.0


def test_t2_f8_equal_chosen_and_rejected_yields_zero_margin(
    tiny_transformer_factory, extended_tokenizer
):
    """Identical chosen & rejected responses yield val_margin ~ 0.0 and finite val_perplexity."""
    from mini_transformer.simpo import SimPOLoss, evaluate_simpo

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=128)
    identical_pair = [
        {
            "prompt": "<|user|>\nwhat is 2+2?<|endoftext|>\n<|assistant|>\n",
            "chosen": "4.<|endoftext|>\n",
            "rejected": "4.<|endoftext|>\n",
        }
    ]
    metrics = evaluate_simpo(model, SimPOLoss(beta=2.0, gamma=1.0), identical_pair, extended_tokenizer)
    assert metrics["val_margin"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["val_reward_chosen"] == pytest.approx(metrics["val_reward_rejected"], abs=1e-6)
    assert metrics["val_win_rate"] == 0.0
    assert math.isfinite(metrics["val_perplexity"]) and metrics["val_perplexity"] >= 1.0


def test_t2_f8_length_normalization_short_chosen_vs_long_rejected(
    tiny_transformer_factory, extended_tokenizer
):
    """Tracks distinct avg_chosen_length vs avg_rejected_length and keeps rewards length-normalized."""
    from mini_transformer.simpo import SimPOLoss, evaluate_simpo

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=128)
    pairs = [
        {
            "prompt": "<|user|>\nsay ok.<|endoftext|>\n<|assistant|>\n",
            "chosen": "ok.<|endoftext|>",
            "rejected": "well maybe it could be ok or perhaps something much longer.<|endoftext|>",
        }
    ]
    metrics = evaluate_simpo(model, SimPOLoss(beta=2.0, gamma=1.0), pairs, extended_tokenizer)
    assert metrics["val_avg_chosen_length"] >= 1.0
    assert metrics["val_avg_rejected_length"] > metrics["val_avg_chosen_length"] * 3.0
    assert math.isfinite(metrics["val_reward_chosen"])
    assert math.isfinite(metrics["val_reward_rejected"])


def test_t2_f8_eval_every_cadence_and_greater_than_num_steps(
    tiny_transformer_factory, extended_tokenizer, sample_preference_pairs, val_preference_pairs
):
    """eval_every=1 records every step; eval_every > num_steps still evaluates at the final step."""
    from mini_transformer.simpo import train_simpo

    m1 = tiny_transformer_factory(seed=42, vocab_size=64, block_size=128)
    r1 = train_simpo(
        m1,
        extended_tokenizer,
        sample_preference_pairs,
        num_steps=4,
        val_data=val_preference_pairs,
        eval_every=1,
    )
    assert r1["val_steps"] == [1, 2, 3, 4]
    assert len(r1["val_losses"]) == 4
    assert len(r1["val_perplexities"]) == 4

    m2 = tiny_transformer_factory(seed=42, vocab_size=64, block_size=128)
    r2 = train_simpo(
        m2,
        extended_tokenizer,
        sample_preference_pairs,
        num_steps=4,
        val_data=val_preference_pairs,
        eval_every=10,
    )
    assert r2["val_steps"] == [4]
    assert len(r2["val_losses"]) == 1


def test_t2_f8_max_length_truncation_in_evaluate_simpo_stays_finite(
    tiny_transformer_factory, extended_tokenizer
):
    """Truncating long preference pairs via max_length in evaluate_simpo stays finite without IndexError."""
    from mini_transformer.simpo import SimPOLoss, evaluate_simpo

    model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=32)
    long_pairs = [
        {
            "prompt": "<|user|>\nhi<|endoftext|>\n<|assistant|>\n",
            "chosen": "good short answer " * 4 + "<|endoftext|>",
            "rejected": "wrong verbose answer " * 6 + "<|endoftext|>",
        }
    ]
    metrics = evaluate_simpo(
        model,
        SimPOLoss(beta=2.0, gamma=1.0),
        long_pairs,
        extended_tokenizer,
        max_length=24,
    )
    assert math.isfinite(metrics["val_loss"])
    assert math.isfinite(metrics["val_perplexity"])
    assert metrics["val_avg_chosen_length"] <= 24.0
    assert metrics["val_avg_rejected_length"] <= 24.0


# =====================================================================
# Feature F10: Concurrent Batching Server Boundaries (5 tests)
# =====================================================================


def test_t2_f10_abrupt_client_disconnect_mid_sse_keeps_server_healthy(http_server_factory):
    """Abrupt TCP socket close mid-SSE does not crash server or corrupt co-batched clients."""
    base_url = http_server_factory(
        enable_batching=True,
        batch_window_ms=10.0,
        max_batch_size=4,
        stream_chunk_size=2,
    )
    host = "127.0.0.1"
    port = int(base_url.split(":")[-1])

    # Abruptly disconnecting raw SSE socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(3.0)
    sock.connect((host, port))
    body = json.dumps(
        {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "abort me"}],
            "stream": True,
            "max_tokens": 20,
            "stream_chunk_size": 2,
        }
    ).encode("utf-8")
    req_bytes = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode("utf-8") + body
    sock.sendall(req_bytes)
    try:
        _ = sock.recv(64)
    except Exception:
        pass
    sock.close()

    # Healthy request immediately afterwards
    h_status, h_body = http_get_json(f"{base_url}/health")
    assert h_status == 200
    assert h_body.get("status") == "ok"

    c_status, c_body = http_post_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "still alive"}],
            "stream": False,
            "max_tokens": 6,
            "temperature": 0.0,
            "seed": 42,
        },
    )
    assert c_status == 200
    assert len(c_body["choices"][0]["message"]["content"]) > 0


def test_t2_f10_max_batch_size_one_serializes_concurrent_requests_cleanly(http_server_factory):
    """max_batch_size=1 processes 4 concurrent requests cleanly with distinct IDs and valid completions."""
    base_url = http_server_factory(
        enable_batching=True,
        batch_window_ms=5.0,
        max_batch_size=1,
    )

    results: List[Tuple[int, Dict]] = []
    lock = threading.Lock()
    barrier = threading.Barrier(4)

    def _worker(idx: int):
        barrier.wait(timeout=3.0)
        st, body = http_post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": f"q{idx}"}],
                "max_tokens": 5,
                "temperature": 0.0,
                "seed": 42 + idx,
                "stream": False,
            },
        )
        with lock:
            results.append((st, body))

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert len(results) == 4
    ids = set()
    for st, body in results:
        assert st == 200
        ids.add(body["id"])
        assert len(body["choices"][0]["message"]["content"]) > 0
    assert len(ids) == 4


def test_t2_f10_invalid_batch_config_rejected():
    """Invalid max_batch_size (<1 or bool) or batch_window_ms (<0, NaN, bool) raises ValueError."""
    from mini_transformer.server import ChatCompletionServer

    for bad_bs in (0, -1, True):
        with pytest.raises(ValueError):
            ChatCompletionServer(model=None, tokenizer=None, host="127.0.0.1", port=0, max_batch_size=bad_bs)

    for bad_win in (-0.1, -10.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            ChatCompletionServer(model=None, tokenizer=None, host="127.0.0.1", port=0, batch_window_ms=bad_win)


def test_t2_f10_unloaded_model_returns_503(free_port):
    """Server started with model=None returns HTTP 503 on POST /v1/chat/completions."""
    from mini_transformer.server import ChatCompletionServer

    srv = ChatCompletionServer(model=None, tokenizer=None, host="127.0.0.1", port=free_port)
    try:
        srv.start(background=True)
        base_url = f"http://127.0.0.1:{srv.port}"

        deadline = time.time() + 3.0
        ready = False
        while time.time() < deadline:
            try:
                st, _ = http_get_json(f"{base_url}/health", timeout=0.5)
                if st in (200, 503):
                    ready = True
                    break
            except Exception:
                time.sleep(0.05)
        assert ready, "Server failed to become reachable"

        st, body = http_post_json(
            f"{base_url}/v1/chat/completions",
            {"model": "mini-transformer", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st == 503
        assert "error" in body
    finally:
        for fn in ("stop", "shutdown", "server_close"):
            m = getattr(srv, fn, None)
            if callable(m):
                try:
                    m()
                except Exception:
                    pass


def test_t2_f10_concurrent_invalid_and_valid_requests_isolated(http_server_factory):
    """Concurrent invalid requests return HTTP 400 without poisoning co-batched valid requests."""
    base_url = http_server_factory(
        enable_batching=True,
        batch_window_ms=15.0,
        max_batch_size=6,
    )
    url = f"{base_url}/v1/chat/completions"

    valid_payload = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "2+2"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "seed": 42,
        "stream": False,
    }
    st_ref, ref_body = http_post_json(url, valid_payload)
    assert st_ref == 200
    ref_text = ref_body["choices"][0]["message"]["content"]
    assert len(ref_text) > 0

    invalid_payloads = [
        {"model": "mini-transformer", "messages": [{"role": "user", "content": "x"}], "max_tokens": -5},
        {"model": "mini-transformer"},
        {"model": "mini-transformer", "messages": [{"role": "user", "content": "x"}], "stream_chunk_size": 0},
    ]

    valid_results: List[Tuple[int, Dict]] = []
    invalid_results: List[Tuple[int, Dict]] = []
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def _run_valid():
        barrier.wait(timeout=3.0)
        res = http_post_json(url, valid_payload)
        with lock:
            valid_results.append(res)

    def _run_invalid(p):
        barrier.wait(timeout=3.0)
        res = http_post_json(url, p)
        with lock:
            invalid_results.append(res)

    threads = [threading.Thread(target=_run_valid) for _ in range(3)] + [
        threading.Thread(target=_run_invalid, args=(p,)) for p in invalid_payloads
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert len(valid_results) == 3 and len(invalid_results) == 3
    for st, body in invalid_results:
        assert st == 400 and "error" in body
    for st, body in valid_results:
        assert st == 200
        assert body["choices"][0]["message"]["content"] == ref_text


# =====================================================================
# Feature F11: Pure NumPy Compliance & v0.7.0 Packaging (5 tests)
# =====================================================================


def test_t2_f11_no_forbidden_imports_in_core_library(repo_root):
    """AST + dynamic import scan confirms zero forbidden frameworks anywhere in mini_transformer/."""
    forbidden = {
        "torch",
        "tensorflow",
        "jax",
        "transformers",
        "peft",
        "trl",
        "safetensors",
        "fastapi",
        "flask",
        "uvicorn",
        "starlette",
        "httpx",
        "aiohttp",
        "scipy",
        "sklearn",
    }
    pkg_dir = repo_root / "mini_transformer"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert len(py_files) >= 15

    violations: List[str] = []
    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        violations.append(f"{py_path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    violations.append(f"{py_path.name}:{node.lineno} from {node.module} import ...")
            elif isinstance(node, ast.Call):
                fn = node.func
                is_dyn = (
                    (isinstance(fn, ast.Name) and fn.id == "__import__")
                    or (
                        isinstance(fn, ast.Attribute)
                        and fn.attr == "import_module"
                        and isinstance(fn.value, ast.Name)
                        and fn.value.id == "importlib"
                    )
                )
                if is_dyn and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    top = node.args[0].value.split(".")[0]
                    if top in forbidden:
                        violations.append(f"{py_path.name}:{node.lineno} dynamic import {node.args[0].value!r}")

    assert not violations, f"Forbidden imports detected in mini_transformer/: {violations}"


def test_t2_f11_all_dunder_all_exports_present_and_non_none():
    """All symbols in mini_transformer.__all__ resolve cleanly and include key v0.7.0 exports."""
    import mini_transformer

    exports = list(mini_transformer.__all__)
    assert len(exports) > 44
    assert len(exports) == len(set(exports)), "Duplicate entries in mini_transformer.__all__"

    for sym in exports:
        assert hasattr(mini_transformer, sym), f"Missing exported symbol: {sym}"
        assert getattr(mini_transformer, sym) is not None, f"Exported symbol {sym} is None"

    required_v070 = {
        "DoRALinear",
        "QLoRALinear",
        "apply_dora",
        "apply_qlora",
        "QuantizedLinear",
        "quantize_model",
        "quantize_weights_int4",
        "dequantize_weights_int4",
        "save_gguf",
        "load_gguf",
        "open_safetensors",
        "save_quantized_safetensors",
        "load_quantized_safetensors",
        "evaluate_simpo",
    }
    missing = required_v070 - set(exports)
    assert not missing, f"Missing expected v0.7.0 exports in __all__: {sorted(missing)}"


def test_t2_f11_version_and_packaging_metadata_v070(repo_root):
    """Package version is 0.7.0 across __init__, pyproject.toml, setup.py, and packaging tests."""
    import mini_transformer

    assert mini_transformer.__version__ == "0.7.0"
    assert importlib.metadata.version("mini-transformer") == "0.7.0"

    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    setup_text = (repo_root / "setup.py").read_text(encoding="utf-8")
    assert 'version = "0.7.0"' in pyproject_text
    assert '0.7.0' in setup_text

    # Existing packaging test module must accept 0.7.0 and pass
    pkg_test_text = (repo_root / "tests" / "test_packaging_and_env.py").read_text(encoding="utf-8")
    assert "0.7.0" in pkg_test_text


def test_t2_f11_no_not_implemented_error_stubs_in_core(repo_root):
    """Delivered core mini_transformer modules/functions must contain zero NotImplementedError stubs."""
    pkg_dir = repo_root / "mini_transformer"
    # Only abstract base interface methods in baseline Module & LRScheduler are permitted
    allowed_abstract = {
        ("layers.py", "Module", "forward"),
        ("layers.py", "Module", "backward"),
        ("optimizer.py", "LRScheduler", "get_lr"),
    }
    stub_hits: List[str] = []

    def _visit(node: ast.AST, fname: str, cls_name: str = "", fn_name: str = "") -> None:
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                _visit(child, fname, node.name, fn_name)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in node.body:
                _visit(child, fname, cls_name, node.name)
            return
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc = node.exc
            if (isinstance(exc, ast.Name) and exc.id == "NotImplementedError") or (
                isinstance(exc, ast.Call)
                and isinstance(exc.func, ast.Name)
                and exc.func.id == "NotImplementedError"
            ):
                if (fname, cls_name, fn_name) not in allowed_abstract:
                    stub_hits.append(f"{fname}:{node.lineno} ({cls_name}.{fn_name})")
                return
        for child in ast.iter_child_nodes(node):
            _visit(child, fname, cls_name, fn_name)

    for py_path in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        _visit(tree, py_path.name)

    assert not stub_hits, f"NotImplementedError stubs found in core modules: {stub_hits}"


def test_t2_f11_v060_baseline_artifacts_untouched(repo_root):
    """v0.6.0 benchmark script, CSVs, figures, and report remain intact on disk."""
    assert (repo_root / "evaluate_and_benchmark_v060.py").is_file()
    for csv_name in (
        "v060_lora_benchmark.csv",
        "v060_simpo_benchmark.csv",
        "v060_swa_benchmark.csv",
        "v060_server_benchmark.csv",
        "v060_safetensors_benchmark.csv",
    ):
        p = repo_root / "data" / csv_name
        assert p.is_file() and p.stat().st_size > 0, f"Missing/empty v0.6.0 CSV: {p}"

    for fig_name in (
        "fig1_lora_efficiency.png",
        "fig2_simpo_alignment.png",
        "fig3_swa_memory_scaling.png",
        "fig4_server_streaming_latency.png",
        "fig5_safetensors_io_fidelity.png",
    ):
        p = repo_root / "reports" / "figures_v060" / fig_name
        assert p.is_file() and p.stat().st_size > 10_000, f"Missing/corrupt v0.6.0 figure: {p}"

    rep = repo_root / "reports" / "DATA_ANALYSIS_V060_REPORT.md"
    assert rep.is_file() and rep.stat().st_size > 3000


# =====================================================================
# Feature F12: Benchmark CSVs, Figures & Report Boundaries (6 tests)
# =====================================================================


def test_t2_f12_v070_csvs_exist_and_zero_nan_inf_nulls(repo_root):
    """All data/v070_*.csv files exist, are non-empty, have uniform row widths, and contain no NaN/Inf/nulls."""
    data_dir = repo_root / "data"
    csv_files = sorted(data_dir.glob("v070_*.csv"))
    assert len(csv_files) >= 5, f"Expected >= 5 v070_*.csv files, found {[p.name for p in csv_files]}"

    invalid_tokens = {"", "nan", "null", "none", "n/a", "inf", "-inf"}
    for csv_path in csv_files:
        assert csv_path.stat().st_size > 0, f"Empty CSV: {csv_path}"
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            headers = list(reader.fieldnames or [])
            rows = list(reader)
        assert len(headers) >= 2, f"{csv_path.name} has too few columns: {headers}"
        assert len(rows) >= 2, f"{csv_path.name} has too few rows: {len(rows)}"
        for idx, row in enumerate(rows):
            assert len(row) == len(headers), f"{csv_path.name} row {idx} width mismatch"
            for col, val in row.items():
                assert val is not None, f"{csv_path.name} row {idx} col {col} is None"
                assert val.strip().lower() not in invalid_tokens, (
                    f"{csv_path.name} row {idx} col {col} contains invalid token {val!r}"
                )


def test_t2_f12_v070_figures_valid_png_resolution_aspect_dpi(repo_root):
    """reports/figures_v070/*.png files have valid PNG magic, >=1200x600, aspect [1.2, 3.0], ~300 DPI."""
    from PIL import Image

    figs_dir = repo_root / "reports" / "figures_v070"
    pngs = sorted(figs_dir.glob("*.png"))
    assert len(pngs) >= 5, f"Expected >= 5 figures in {figs_dir}, found {[p.name for p in pngs]}"

    for fig_path in pngs:
        assert fig_path.stat().st_size > 10_000, f"Figure too small: {fig_path}"
        hdr = fig_path.read_bytes()[:24]
        assert hdr[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic in {fig_path.name}"
        width, height = struct.unpack(">II", hdr[16:24])
        assert width >= 1200, f"{fig_path.name} width {width} < 1200"
        assert height >= 600, f"{fig_path.name} height {height} < 600"
        aspect = width / float(height)
        assert 1.2 <= aspect <= 3.0, f"{fig_path.name} aspect {aspect:.2f} out of [1.2, 3.0]"
        with Image.open(fig_path) as im:
            assert im.size == (width, height)
            dpi = im.info.get("dpi")
            assert dpi is not None, f"{fig_path.name} missing DPI metadata"
            assert abs(dpi[0] - 300.0) <= 2.0 and abs(dpi[1] - 300.0) <= 2.0, (
                f"{fig_path.name} expected ~300 DPI, got {dpi}"
            )


def test_t2_f12_v070_report_structure_stats_and_comparisons(repo_root):
    """reports/DATA_ANALYSIS_V070_REPORT.md satisfies SKILL.md structure, statistics, and v0.6.0 vs v0.7.0 comparisons."""
    rep_path = repo_root / "reports" / "DATA_ANALYSIS_V070_REPORT.md"
    assert rep_path.is_file(), f"Missing {rep_path}"
    assert rep_path.stat().st_size > 3000, "v0.7.0 report too short (<3000 bytes)"

    text = rep_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) >= 100, f"Expected >= 100 lines in report, got {len(lines)}"

    lower = text.lower()
    for required in (
        "dataset overview",
        "statistical summary",
        "mean",
        "median",
        "std dev",
        "min",
        "max",
        "key findings",
        "recommendations",
        "v0.6.0",
        "v0.7.0",
        "peak ram",
        "perplexity",
    ):
        assert required in lower, f"Report missing required section/metric: {required!r}"

    table_seps = re.findall(r"^\|(?:\s*:?-+:?\s*\|)+$", text, flags=re.MULTILINE)
    assert len(table_seps) >= 5, f"Expected >= 5 markdown tables, found {len(table_seps)}"


def test_t2_f12_v060_csvs_and_report_intact_with_baseline_values(repo_root):
    """v0.6.0 baseline CSV numerical records and report remain preserved without mutation."""
    with open(repo_root / "data" / "v060_lora_benchmark.csv", "r", encoding="utf-8", newline="") as f:
        lora_rows = list(csv.DictReader(f))
    step30 = {r["method"]: float(r["loss"]) for r in lora_rows if int(r["step"]) == 30}
    assert step30["lora_r4"] == pytest.approx(1.9113, abs=1e-3)
    assert step30["lora_r8"] == pytest.approx(1.8947, abs=1e-3)

    rep_v060 = (repo_root / "reports" / "DATA_ANALYSIS_V060_REPORT.md").read_text(encoding="utf-8")
    assert "v0.6.0" in rep_v060 and len(rep_v060) > 3000


def test_t2_f12_benchmark_script_quick_deterministic_across_runs(repo_root, tmp_path):
    """evaluate_and_benchmark_v070.py --quick --seed 42 emits identical deterministic CSV metrics across runs."""
    script = repo_root / "evaluate_and_benchmark_v070.py"
    assert script.is_file(), f"Missing {script}"

    run_dirs: List[Path] = []
    for idx in (1, 2):
        out_data = tmp_path / f"run{idx}" / "data"
        out_figs = tmp_path / f"run{idx}" / "figs"
        out_rep = tmp_path / f"run{idx}" / "REPORT.md"
        cmd = [
            sys.executable,
            str(script),
            "--quick",
            "--seed",
            "42",
            "--output-dir",
            str(out_data),
            "--figures-dir",
            str(out_figs),
            "--report-path",
            str(out_rep),
        ]
        proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, (
            f"--quick run {idx} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert out_rep.is_file() and out_rep.stat().st_size > 1000
        run_dirs.append(out_data)

    csvs1 = sorted(p.name for p in run_dirs[0].glob("*.csv"))
    csvs2 = sorted(p.name for p in run_dirs[1].glob("*.csv"))
    assert len(csvs1) >= 5 and csvs1 == csvs2

    nondet_substrings = (
        "time",
        "_ms",
        "_s",
        "throughput",
        "speedup",
        "mb_s",
        "tok_s",
        "tokens_per_sec",
        "ram",
        "rss",
        "ttft",
    )

    for name in csvs1:
        with open(run_dirs[0] / name, "r", encoding="utf-8", newline="") as f1, open(
            run_dirs[1] / name, "r", encoding="utf-8", newline=""
        ) as f2:
            r1 = list(csv.DictReader(f1))
            r2 = list(csv.DictReader(f2))
        assert len(r1) == len(r2), f"{name} row count differs across --seed 42 runs"
        for row1, row2 in zip(r1, r2):
            for col in row1:
                col_l = col.lower()
                if any(tok in col_l for tok in nondet_substrings):
                    continue
                v1, v2 = row1[col], row2[col]
                try:
                    f_1, f_2 = float(v1), float(v2)
                    assert f_1 == pytest.approx(f_2, rel=1e-6, abs=1e-7), (
                        f"{name} col {col} non-deterministic: {v1} vs {v2}"
                    )
                except ValueError:
                    assert v1 == v2, f"{name} col {col} non-deterministic: {v1!r} vs {v2!r}"


def test_t2_f12_v070_benchmark_covers_long_context_peak_ram_and_scale_profiles(repo_root):
    """data/v070_*.csv covers 4096-8192 context, 100M-1B scale profiles, Peak RAM, and Perplexity."""
    csv_files = sorted((repo_root / "data").glob("v070_*.csv"))
    assert len(csv_files) >= 5

    all_headers = set()
    all_text_blobs: List[str] = []
    for p in csv_files:
        txt = p.read_text(encoding="utf-8")
        all_text_blobs.append(txt.lower())
        with open(p, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for h in (reader.fieldnames or []):
                all_headers.add(h.lower())

    combined = "\n".join(all_text_blobs)
    assert "4096" in combined or "8192" in combined, "Missing 4096/8192 long-context rows in v070 CSVs"
    assert any("perplexity" in h or "ppl" in h for h in all_headers), f"Missing perplexity column in {sorted(all_headers)}"
    assert any("ram" in h or "memory" in h for h in all_headers), f"Missing RAM/memory column in {sorted(all_headers)}"
    assert "100m" in combined and ("1b" in combined or "1000m" in combined), (
        "Missing 100M-1B scale profile entries in v070 CSVs"
    )
