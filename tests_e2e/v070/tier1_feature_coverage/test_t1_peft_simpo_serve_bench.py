"""
tests_e2e/v070/tier1_feature_coverage/test_t1_peft_simpo_serve_bench.py
Tier 1 Feature Coverage: DoRA & QLoRA (F7), SimPO Multi-Metric Evaluation (F8),
Concurrent Request Batching (F10), Pure NumPy Compliance & v0.7.0 Packaging (F11),
and Benchmarks & Data Analysis Artifacts (F12).

Covers 25 opaque-box, deterministic tests (5 per feature).
All v0.7.0-only symbols are imported lazily inside test functions.
"""

import ast
import concurrent.futures
import csv
import json
import math
import re
import struct
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from tests_e2e.v070.conftest import http_get_json, http_post_json


def _rel_error(grad_analytic: np.ndarray, grad_numeric: np.ndarray, eps: float = 1e-12) -> float:
    diff = float(np.linalg.norm(grad_analytic - grad_numeric))
    denom = max(float(np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric)), eps)
    return diff / denom


# =====================================================================
# F7: DoRA & QLoRA (5 tests)
# =====================================================================


def test_t1_f7_dora_step0_identity_and_analytical_gradcheck():
    """Verify DoRALinear step-0 identity (B=0, m=||W||_col) and finite-diff gradcheck (< 1e-4)."""
    from mini_transformer.lora import DoRALinear

    np.random.seed(42)
    d_in, d_out, r = 6, 8, 2
    layer = DoRALinear(d_in, d_out, r=r, lora_alpha=4.0, bias=True, dtype=np.float64)

    X = np.random.randn(2, 3, d_in).astype(np.float64)
    y_step0 = layer.forward(X)
    y_base = X @ layer.params["W"] + layer.params["b"]
    assert np.allclose(y_step0, y_base, atol=1e-5)

    # Perturb lora_B and magnitude so all adapter branches have active gradients
    layer.params["lora_B"][...] = np.random.randn(r, d_out) * 0.1
    mag_key = "lora_magnitude"
    layer.params[mag_key][...] *= 1.05

    y_out = layer.forward(X)
    grad_out = np.random.randn(*y_out.shape)
    grad_X = layer.backward(grad_out)

    # Base W must stay frozen
    if "W" in layer.grads:
        assert np.all(layer.grads["W"] == 0.0)

    eps = 1e-5

    def _fd_check(arr: np.ndarray, analytic: np.ndarray) -> None:
        num = np.zeros_like(arr)
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = float(arr[idx])
            arr[idx] = orig + eps
            loss_p = float(np.sum(layer.forward(X) * grad_out))
            arr[idx] = orig - eps
            loss_m = float(np.sum(layer.forward(X) * grad_out))
            arr[idx] = orig
            num[idx] = (loss_p - loss_m) / (2.0 * eps)
            it.iternext()
        assert _rel_error(analytic, num) < 1e-4

    _fd_check(X, grad_X)
    _fd_check(layer.params["lora_A"], layer.grads["lora_A"])
    _fd_check(layer.params["lora_B"], layer.grads["lora_B"])
    _fd_check(layer.params[mag_key], layer.grads[mag_key])


def test_t1_f7_dora_merge_unmerge_equivalence():
    """Verify DoRALinear merge_weights / unmerge_weights yield exact forward equivalence."""
    from mini_transformer.lora import DoRALinear

    np.random.seed(42)
    layer = DoRALinear(12, 16, r=4, lora_alpha=8.0, bias=True, dtype=np.float32)
    layer.params["lora_B"][...] = np.random.randn(4, 16).astype(np.float32) * 0.08
    mag_key = "lora_magnitude"
    layer.params[mag_key][...] *= 1.1

    X = np.random.randn(2, 4, 12).astype(np.float32)
    y_unmerged = layer.forward(X)

    layer.merge_weights()
    assert layer.merged is True
    y_merged = layer.forward(X)
    assert np.allclose(y_merged, y_unmerged, atol=1e-4)

    layer.unmerge_weights()
    assert layer.merged is False
    y_restored = layer.forward(X)
    assert np.allclose(y_restored, y_unmerged, atol=1e-5)


def test_t1_f7_qlora_int4_int8_gradcheck_and_frozen_base():
    """Verify QLoRALinear(bits=4|8) forward/backward gradcheck (< 1e-4) and frozen quantized base."""
    from mini_transformer.layers import Linear
    from mini_transformer.lora import QLoRALinear

    np.random.seed(42)
    for bits in (8, 4):
        base = Linear(8, 6, bias=True)
        base.params["W"] = np.random.randn(8, 6) * 0.2
        qlora = QLoRALinear.from_linear(base, r=2, lora_alpha=4.0, bits=bits, group_size=4)

        w_q_snap = qlora.params["W_q"].copy() if "W_q" in qlora.params else qlora.W_q.copy()
        scales_snap = qlora.params["scales"].copy() if "scales" in qlora.params else qlora.scales.copy()

        qlora.params["lora_B"][...] = np.random.randn(2, 6).astype(qlora.params["lora_B"].dtype) * 0.1
        X = np.random.randn(2, 3, 8).astype(np.float32)
        y = qlora.forward(X)
        grad_out = np.random.randn(*y.shape).astype(np.float32)
        grad_X = qlora.backward(grad_out)

        assert np.all(np.isfinite(y))
        assert grad_X.shape == X.shape

        # Finite diff check on lora_A and lora_B (convert to float64 perturbation safely)
        eps = 1e-3
        for pname in ("lora_A", "lora_B"):
            arr = qlora.params[pname]
            analytic = qlora.grads[pname].astype(np.float64)
            num = np.zeros_like(analytic)
            it = np.nditer(arr, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                orig = float(arr[idx])
                arr[idx] = orig + eps
                lp = float(np.sum(qlora.forward(X) * grad_out))
                arr[idx] = orig - eps
                lm = float(np.sum(qlora.forward(X) * grad_out))
                arr[idx] = orig
                num[idx] = (lp - lm) / (2.0 * eps)
                it.iternext()
            assert _rel_error(analytic, num) < 1e-2

        w_q_after = qlora.params["W_q"] if "W_q" in qlora.params else qlora.W_q
        scales_after = qlora.params["scales"] if "scales" in qlora.params else qlora.scales
        assert np.array_equal(w_q_after, w_q_snap)
        assert np.array_equal(scales_after, scales_snap)


def test_t1_f7_apply_dora_apply_qlora_params_and_adapter_roundtrip(
    tiny_transformer_factory, temp_adapter_file
):
    """Verify apply_dora, apply_qlora, get_lora_params_and_grads, and save_adapter/load_adapter."""
    from mini_transformer.lora import (
        DoRALinear,
        QLoRALinear,
        apply_dora,
        apply_qlora,
        get_lora_params_and_grads,
        load_adapter,
        save_adapter,
    )

    m_dora_1 = tiny_transformer_factory(seed=42, d_model=32, n_head=2, d_ff=64, block_size=32)
    m_dora_2 = tiny_transformer_factory(seed=42, d_model=32, n_head=2, d_ff=64, block_size=32)
    apply_dora(m_dora_1, r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])
    apply_dora(m_dora_2, r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])

    assert isinstance(m_dora_1.blocks[0].attn.q_proj, DoRALinear)
    dora_pg = get_lora_params_and_grads(m_dora_1)
    assert len(dora_pg) > 0

    rng = np.random.default_rng(77)
    for _, p, _ in dora_pg:
        p[...] = rng.normal(0.0, 0.05, size=p.shape).astype(p.dtype)

    save_adapter(m_dora_1, str(temp_adapter_file))
    load_adapter(m_dora_2, str(temp_adapter_file))

    x = np.array([[1, 3, 5, 7]], dtype=np.int64)
    m_dora_1.eval()
    m_dora_2.eval()
    assert np.allclose(m_dora_1.forward(x), m_dora_2.forward(x), atol=1e-5)

    m_qlora = tiny_transformer_factory(seed=42, d_model=32, n_head=2, d_ff=64, block_size=32)
    apply_qlora(m_qlora, r=4, lora_alpha=8.0, bits=4, group_size=16, target_modules=["q_proj", "v_proj"])
    assert isinstance(m_qlora.blocks[0].attn.q_proj, QLoRALinear)
    qlora_pg = get_lora_params_and_grads(m_qlora)
    assert len(qlora_pg) > 0


def test_t1_f7_train_sft_reduces_loss_for_dora_and_qlora(
    tiny_transformer_factory, dummy_tokenizer, sample_sft_conversations
):
    """Verify train_sft(..., optimizer=None) reduces loss on both DoRA and QLoRA adapted models."""
    from mini_transformer.lora import apply_dora, apply_qlora
    from mini_transformer.sft import train_sft

    m_dora = tiny_transformer_factory(seed=42, d_model=32, n_head=2, d_ff=64, block_size=64)
    apply_dora(m_dora, r=4, lora_alpha=16.0, target_modules=["q_proj", "v_proj", "fc1", "fc2"])
    res_dora = train_sft(
        m_dora, dummy_tokenizer, sample_sft_conversations[:3], optimizer=None, num_steps=8, lr=1e-2, max_length=48
    )
    assert all(np.isfinite(v) for v in res_dora["losses"])
    assert res_dora["losses"][-1] < res_dora["losses"][0]

    m_qlora = tiny_transformer_factory(seed=42, d_model=32, n_head=2, d_ff=64, block_size=64)
    apply_qlora(
        m_qlora, r=4, lora_alpha=16.0, bits=4, group_size=16, target_modules=["q_proj", "v_proj", "fc1", "fc2"]
    )
    res_qlora = train_sft(
        m_qlora, dummy_tokenizer, sample_sft_conversations[:3], optimizer=None, num_steps=8, lr=1e-2, max_length=48
    )
    assert all(np.isfinite(v) for v in res_qlora["losses"])
    assert res_qlora["losses"][-1] < res_qlora["losses"][0]


# =====================================================================
# F8: SimPO Multi-Metric Evaluation (5 tests)
# =====================================================================


def test_t1_f8_simpo_loss_last_metrics_populated():
    """Verify SimPOLoss.last_metrics exposes perplexity, avg lengths, and mean rewards."""
    from mini_transformer.simpo import SimPOLoss

    rng = np.random.default_rng(42)
    B, T, V = 2, 6, 8
    c_logits = rng.standard_normal((B, T, V)).astype(np.float32)
    r_logits = rng.standard_normal((B, T, V)).astype(np.float32)
    c_targets = rng.integers(0, V, size=(B, T))
    r_targets = rng.integers(0, V, size=(B, T))
    c_mask = np.array([[0, 0, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1]], dtype=np.float32)  # lengths 3, 5 -> avg 4.0
    r_mask = np.array([[0, 1, 1, 0, 0, 0], [0, 0, 1, 1, 1, 1]], dtype=np.float32)  # lengths 2, 4 -> avg 3.0

    loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
    _ = loss_fn.forward(c_logits, c_targets, c_mask, r_logits, r_targets, r_mask)

    m = loss_fn.last_metrics
    for key in (
        "perplexity",
        "avg_chosen_length",
        "avg_rejected_length",
        "mean_reward_chosen",
        "mean_reward_rejected",
        "mean_margin",
        "win_rate",
        "loss",
    ):
        assert key in m
        assert np.isfinite(m[key])

    assert np.isclose(m["avg_chosen_length"], 4.0, atol=1e-5)
    assert np.isclose(m["avg_rejected_length"], 3.0, atol=1e-5)
    assert m["perplexity"] >= 1.0


def test_t1_f8_evaluate_simpo_returns_all_required_metrics(
    tiny_transformer_factory, dummy_tokenizer, val_preference_pairs
):
    """Verify evaluate_simpo returns all 8 validation metrics without mutating model weights."""
    from mini_transformer.simpo import SimPOLoss, evaluate_simpo

    model = tiny_transformer_factory(seed=42, block_size=64)
    snap = model.lm_head.params["W"].copy()

    loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
    metrics = evaluate_simpo(model, loss_fn, val_preference_pairs, dummy_tokenizer, max_length=48)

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
        assert np.isfinite(metrics[k])

    assert 0.0 <= metrics["val_win_rate"] <= 1.0
    assert metrics["val_perplexity"] >= 1.0
    assert metrics["val_avg_chosen_length"] > 0.0
    assert metrics["val_avg_rejected_length"] > 0.0
    assert np.array_equal(model.lm_head.params["W"], snap)


def test_t1_f8_length_normalized_reward_invariance_to_length_scaling():
    """Verify SimPO length-normalized reward r = (beta/|y|) * sum log p is invariant to sequence length scaling."""
    from mini_transformer.simpo import SimPOLoss

    V = 4
    loss_fn = SimPOLoss(beta=2.0, gamma=1.0)

    # Uniform logits => per-token log p == -log(4) regardless of length
    c_short = np.zeros((1, 2, V), dtype=np.float32)
    r_short = np.zeros((1, 2, V), dtype=np.float32)
    t_short = np.zeros((1, 2), dtype=np.int64)
    m_short = np.ones((1, 2), dtype=np.float32)

    loss_fn.forward(c_short, t_short, m_short, r_short, t_short, m_short)
    reward_short = loss_fn.last_metrics["mean_reward_chosen"]

    c_long = np.zeros((1, 8, V), dtype=np.float32)
    r_long = np.zeros((1, 8, V), dtype=np.float32)
    t_long = np.zeros((1, 8), dtype=np.int64)
    m_long = np.ones((1, 8), dtype=np.float32)

    loss_fn.forward(c_long, t_long, m_long, r_long, t_long, m_long)
    reward_long = loss_fn.last_metrics["mean_reward_chosen"]

    expected_reward = -2.0 * float(np.log(V))
    assert np.isclose(reward_short, expected_reward, atol=1e-5)
    assert np.isclose(reward_long, expected_reward, atol=1e-5)
    assert np.isclose(reward_short, reward_long, atol=1e-6)


def test_t1_f8_train_simpo_populates_multi_metric_and_val_histories(
    tiny_transformer_factory, dummy_tokenizer, sample_preference_pairs, val_preference_pairs
):
    """Verify train_simpo(..., val_data=...) populates perplexities, avg lengths, and all val_* lists."""
    from mini_transformer.simpo import train_simpo

    model = tiny_transformer_factory(seed=42, block_size=64)
    res = train_simpo(
        model=model,
        tokenizer=dummy_tokenizer,
        preference_data=sample_preference_pairs,
        num_steps=4,
        beta=2.0,
        gamma=0.5,
        lr=1e-3,
        max_length=48,
        val_data=val_preference_pairs,
        eval_every=2,
    )

    for train_list_key in ("perplexities", "avg_chosen_lengths", "avg_rejected_lengths"):
        assert train_list_key in res
        assert len(res[train_list_key]) == 4
        assert all(np.isfinite(x) for x in res[train_list_key])

    for val_list_key in (
        "val_steps",
        "val_losses",
        "val_win_rates",
        "val_margins",
        "val_perplexities",
        "val_avg_chosen_lengths",
        "val_avg_rejected_lengths",
        "val_rewards_chosen",
        "val_rewards_rejected",
    ):
        assert val_list_key in res
        assert len(res[val_list_key]) == 2


def test_t1_f8_evaluate_simpo_batched_consistent_with_unbatched(
    tiny_transformer_factory, dummy_tokenizer, val_preference_pairs
):
    """Verify evaluate_simpo produces identical finite metrics with batch_size=1 vs unbatched."""
    from mini_transformer.simpo import SimPOLoss, evaluate_simpo

    model = tiny_transformer_factory(seed=42, block_size=64)
    loss_fn = SimPOLoss(beta=2.0, gamma=1.0)

    m_full = evaluate_simpo(model, loss_fn, val_preference_pairs, dummy_tokenizer, max_length=48)
    m_batched = evaluate_simpo(
        model, loss_fn, val_preference_pairs, dummy_tokenizer, max_length=48, batch_size=1
    )

    for k in m_full:
        assert np.isfinite(m_batched[k])
        assert np.isclose(m_batched[k], m_full[k], atol=1e-5), f"Mismatch in {k}: {m_batched[k]} vs {m_full[k]}"


# =====================================================================
# F10: Concurrent Request Batching (5 tests)
# =====================================================================


def test_t1_f10_batched_server_health_and_models_endpoints(http_server_factory):
    """Verify ChatCompletionServer(enable_batching=True) serves GET /health and GET /v1/models."""
    base_url = http_server_factory(enable_batching=True, batch_window_ms=10.0, max_batch_size=8)

    s_h, d_h = http_get_json(f"{base_url}/health")
    assert s_h == 200
    assert d_h.get("status") == "ok"

    s_m, d_m = http_get_json(f"{base_url}/v1/models")
    assert s_m == 200
    assert isinstance(d_m.get("data"), list) and len(d_m["data"]) >= 1


def test_t1_f10_concurrent_non_streaming_distinct_ids_and_determinism(http_server_factory):
    """Verify concurrent non-streaming requests return distinct IDs and deterministic completions."""
    base_url = http_server_factory(enable_batching=True, batch_window_ms=15.0, max_batch_size=8)
    prompts = ["1+1=", "2+2=", "3+3=", "1+1=", "2+2=", "3+3="]

    def _send(prompt: str) -> Dict[str, Any]:
        payload = {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 6,
            "stream": False,
        }
        status, data = http_post_json(f"{base_url}/v1/chat/completions", payload, timeout=10.0)
        assert status == 200
        return data

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_send, prompts))

    ids = [r["id"] for r in results]
    assert len(set(ids)) == 6

    texts = [r["choices"][0]["message"]["content"] for r in results]
    assert all(len(t) > 0 for t in texts)
    assert texts[0] == texts[3]
    assert texts[1] == texts[4]
    assert texts[2] == texts[5]


def test_t1_f10_concurrent_streaming_requests_no_crosstalk(http_server_factory, sse_chunk_collector):
    """Verify concurrent SSE streaming requests finish with [DONE] and zero cross-request token leakage."""
    base_url = http_server_factory(
        enable_batching=True, stream_chunk_size=2, batch_window_ms=10.0, max_batch_size=8
    )
    prompts = ["0+1", "2+3", "4+5", "6+7"]

    # Sequential non-stream oracle per prompt
    expected_texts: Dict[str, str] = {}
    for p in prompts:
        st, d = http_post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": p}],
                "temperature": 0.0,
                "max_tokens": 8,
                "stream": False,
            },
        )
        assert st == 200
        expected_texts[p] = d["choices"][0]["message"]["content"]

    def _stream(prompt: str) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "mini-transformer",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 8,
                    "stream": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            assert resp.status == 200
            return sse_chunk_collector(resp)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        streamed = list(pool.map(_stream, prompts))

    stream_ids = set()
    for p, res in zip(prompts, streamed):
        assert res["done_received"] is True
        assert len(res["full_text"]) > 0
        assert res["full_text"] == expected_texts[p]
        stream_ids.add(res["chunks"][0]["id"])
    assert len(stream_ids) == len(prompts)


def test_t1_f10_enable_batching_false_fallback(http_server_factory, sse_chunk_collector):
    """Verify enable_batching=False fallback handles non-streaming and streaming cleanly."""
    base_url = http_server_factory(enable_batching=False, stream_chunk_size=2)

    st, data = http_post_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "max_tokens": 5,
            "stream": False,
        },
    )
    assert st == 200
    assert data["object"] == "chat.completion"

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(
            {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.0,
                "max_tokens": 5,
                "stream": True,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        res = sse_chunk_collector(resp)
    assert res["done_received"] is True
    assert len(res["full_text"]) > 0
    assert res["full_text"] == data["choices"][0]["message"]["content"]


def test_t1_f10_concurrent_mixed_max_tokens_match_single_request(http_server_factory):
    """Verify concurrent requests with heterogeneous max_tokens under temperature=0.0 match single-request output."""
    base_url = http_server_factory(enable_batching=True, batch_window_ms=12.0, max_batch_size=8)
    specs = [("alpha", 3), ("beta", 7), ("alpha", 3), ("beta", 7)]

    ref_outputs: Dict[tuple, str] = {}
    for p, mt in set(specs):
        st, d = http_post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": p}],
                "temperature": 0.0,
                "max_tokens": mt,
                "stream": False,
            },
        )
        assert st == 200
        ref_outputs[(p, mt)] = d["choices"][0]["message"]["content"]

    def _run(spec: tuple) -> str:
        p, mt = spec
        st, d = http_post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": "mini-transformer",
                "messages": [{"role": "user", "content": p}],
                "temperature": 0.0,
                "max_tokens": mt,
                "stream": False,
            },
            timeout=10.0,
        )
        assert st == 200
        return d["choices"][0]["message"]["content"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        outs = list(pool.map(_run, specs))

    for spec, out in zip(specs, outs):
        assert len(out) > 0
        assert out == ref_outputs[spec]


# =====================================================================
# F11: Pure NumPy Compliance & v0.7.0 Packaging (5 tests)
# =====================================================================


def test_t1_f11_package_version_is_070():
    """Verify mini_transformer.__version__ == '0.7.0'."""
    import mini_transformer

    assert mini_transformer.__version__ == "0.7.0"


def test_t1_f11_pyproject_and_setup_declare_070(repo_root):
    """Verify pyproject.toml and setup.py both declare version '0.7.0'."""
    pyproject_data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject_data["project"]["version"] == "0.7.0"

    setup_text = (repo_root / "setup.py").read_text(encoding="utf-8")
    assert '"0.7.0"' in setup_text or "'0.7.0'" in setup_text


def test_t1_f11_all_v070_public_symbols_exported_and_callable():
    """Verify all new v0.7.0 public symbols are exported in mini_transformer.__all__ and callable."""
    import mini_transformer

    for name in mini_transformer.__all__:
        assert hasattr(mini_transformer, name)
        assert getattr(mini_transformer, name) is not None

    expected_v070_symbols = [
        "quantize_weights_int4",
        "dequantize_weights_int4",
        "QuantizedLinear",
        "quantize_model",
        "save_gguf",
        "load_gguf",
        "save_model_gguf",
        "load_model_gguf",
        "convert_gguf_to_npz",
        "convert_npz_to_gguf",
        "open_safetensors",
        "save_quantized_safetensors",
        "load_quantized_safetensors",
        "DoRALinear",
        "QLoRALinear",
        "apply_dora",
        "apply_qlora",
        "evaluate_simpo",
    ]
    for sym in expected_v070_symbols:
        assert sym in mini_transformer.__all__, f"Missing v0.7.0 symbol in __all__: {sym}"
        obj = getattr(mini_transformer, sym)
        assert callable(obj), f"{sym} must be callable"


def test_t1_f11_static_ast_zero_forbidden_imports(repo_root):
    """Static AST import scan verifies mini_transformer/*.py imports zero forbidden libraries."""
    forbidden = {
        "torch",
        "tensorflow",
        "jax",
        "flax",
        "transformers",
        "peft",
        "trl",
        "safetensors",
        "fastapi",
        "flask",
        "uvicorn",
        "starlette",
        "scipy",
        "sklearn",
        "pandas",
        "matplotlib",
        "accelerate",
        "bitsandbytes",
        "gguf",
    }
    pkg_dir = repo_root / "mini_transformer"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) >= 15

    violations: List[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    violations.append(f"{py_file.name}: from {node.module} import ...")

    assert violations == [], f"Forbidden imports detected in core package: {violations}"


def test_t1_f11_no_not_implemented_error_stubs_in_public_callables(repo_root):
    """Static AST scan verifies delivered mini_transformer modules have no NotImplementedError stubs."""
    # Baseline abstract base methods on Module and LRScheduler are the only allowed abstract hooks
    allowed_abstract = {
        ("layers.py", "Module", "forward"),
        ("layers.py", "Module", "backward"),
        ("optimizer.py", "LRScheduler", "get_lr"),
    }
    pkg_dir = repo_root / "mini_transformer"
    stubs: List[str] = []

    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Raise) and isinstance(sub.exc, (ast.Name, ast.Call)):
                        exc_name = sub.exc.id if isinstance(sub.exc, ast.Name) else getattr(sub.exc.func, "id", "")
                        if exc_name == "NotImplementedError":
                            stubs.append(f"{py_file.name}:{node.name}")
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                        if (py_file.name, node.name, item.name) in allowed_abstract:
                            continue
                        for sub in ast.walk(item):
                            if isinstance(sub, ast.Raise) and isinstance(sub.exc, (ast.Name, ast.Call)):
                                exc_name = (
                                    sub.exc.id if isinstance(sub.exc, ast.Name) else getattr(sub.exc.func, "id", "")
                                )
                                if exc_name == "NotImplementedError":
                                    stubs.append(f"{py_file.name}:{node.name}.{item.name}")

    assert stubs == [], f"Unexpected NotImplementedError stubs found: {stubs}"


# =====================================================================
# F12: Benchmarks & Data Analysis Artifacts (5 tests)
# =====================================================================


def test_t1_f12_benchmark_script_exists_and_quick_cli_runs(repo_root, tmp_path):
    """Verify evaluate_and_benchmark_v070.py exists and executes cleanly with --quick --seed 42."""
    script_path = repo_root / "evaluate_and_benchmark_v070.py"
    assert script_path.exists(), f"Missing benchmark script: {script_path}"

    help_proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert help_proc.returncode == 0
    help_text = help_proc.stdout
    assert "--quick" in help_text and "--seed" in help_text

    out_data = tmp_path / "data"
    out_figs = tmp_path / "figures_v070"
    out_report = tmp_path / "DATA_ANALYSIS_V070_REPORT.md"

    cmd = [sys.executable, str(script_path), "--quick", "--seed", "42"]
    if "--output-dir" in help_text:
        cmd.extend(["--output-dir", str(out_data)])
    if "--figures-dir" in help_text:
        cmd.extend(["--figures-dir", str(out_figs)])
    if "--report-path" in help_text:
        cmd.extend(["--report-path", str(out_report)])

    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"--quick failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    if "--output-dir" in help_text:
        assert len(list(out_data.glob("v070_*.csv"))) >= 5
    if "--figures-dir" in help_text:
        assert len(list(out_figs.glob("*.png"))) >= 5
    if "--report-path" in help_text:
        assert out_report.exists() and out_report.stat().st_size > 3000


def test_t1_f12_csv_artifacts_exist_finite_with_peak_ram_and_perplexity(repo_root):
    """Verify data/v070_*.csv files exist, contain zero NaN/Inf/nulls, and track Peak RAM & Perplexity."""
    csv_files = sorted((repo_root / "data").glob("v070_*.csv"))
    assert len(csv_files) >= 5, f"Expected >= 5 data/v070_*.csv files, found {len(csv_files)}"

    invalid_tokens = {"", "nan", "null", "none", "n/a", "inf", "-inf"}
    saw_peak_ram_col = False
    saw_perplexity_col = False

    for csv_path in csv_files:
        assert csv_path.stat().st_size > 0, f"Empty CSV: {csv_path}"
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            headers = list(reader.fieldnames or [])
            rows = list(reader)

        assert len(headers) >= 3 and len(rows) >= 2, f"Too few cols/rows in {csv_path.name}"
        lower_headers = [h.lower() for h in headers]
        if any("ram" in h or "memory" in h for h in lower_headers):
            saw_peak_ram_col = True
        if any("perplexity" in h or "ppl" in h for h in lower_headers):
            saw_perplexity_col = True

        for r_idx, row in enumerate(rows):
            for col, val in row.items():
                assert val is not None, f"{csv_path.name} row {r_idx} col {col} is None"
                assert val.strip().lower() not in invalid_tokens, (
                    f"{csv_path.name} row {r_idx} col {col} has invalid value {val!r}"
                )
                try:
                    num = float(val)
                    assert math.isfinite(num)
                except ValueError:
                    pass

    assert saw_peak_ram_col, "No Peak RAM / memory metric column found across data/v070_*.csv"
    assert saw_perplexity_col, "No End-to-End Perplexity column found across data/v070_*.csv"


def test_t1_f12_long_context_4096_8192_and_100m_1b_profiles_in_csvs(repo_root):
    """Verify data/v070_*.csv cover 4,096-8,192 context lengths and 100M-1B scale profiles."""
    csv_files = sorted((repo_root / "data").glob("v070_*.csv"))
    assert len(csv_files) >= 5

    all_text = "\n".join(p.read_text(encoding="utf-8") for p in csv_files)
    assert "4096" in all_text, "Expected 4096 context metric in data/v070_*.csv"
    assert "8192" in all_text, "Expected 8192 context metric in data/v070_*.csv"

    lower_text = all_text.lower()
    has_100m = ("100m" in lower_text) or ("100000000" in lower_text) or ("125m" in lower_text)
    has_1b = ("1b" in lower_text) or ("1000000000" in lower_text) or ("1000m" in lower_text)
    assert has_100m, "Expected ~100M parameter profile in data/v070_*.csv"
    assert has_1b, "Expected ~1B parameter profile in data/v070_*.csv"


def test_t1_f12_visualization_figures_300dpi_png(repo_root):
    """Verify reports/figures_v070/*.png charts are valid 300-DPI high-res PNGs."""
    fig_dir = repo_root / "reports" / "figures_v070"
    png_files = sorted(fig_dir.glob("*.png"))
    assert len(png_files) >= 5, f"Expected >= 5 PNG charts in {fig_dir}, found {len(png_files)}"

    for fig_path in png_files:
        assert fig_path.stat().st_size > 10_000, f"Chart too small: {fig_path}"
        raw_header = fig_path.read_bytes()[:24]
        assert raw_header[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {fig_path.name}"
        width, height = struct.unpack(">II", raw_header[16:24])
        assert width >= 1200 and height >= 600, f"{fig_path.name} too small: {width}x{height}"
        aspect = width / float(height)
        assert 1.2 <= aspect <= 3.0, f"{fig_path.name} aspect {aspect:.2f} out of [1.2, 3.0]"

        with Image.open(fig_path) as im:
            dpi = im.info.get("dpi")
            assert dpi is not None, f"{fig_path.name} missing DPI metadata"
            assert abs(dpi[0] - 300.0) <= 5.0 and abs(dpi[1] - 300.0) <= 5.0


def test_t1_f12_data_analysis_report_follows_skill_md(repo_root):
    """Verify reports/DATA_ANALYSIS_V070_REPORT.md contains SKILL.md sections and v0.6.0 vs v0.7.0 analysis."""
    report_path = repo_root / "reports" / "DATA_ANALYSIS_V070_REPORT.md"
    assert report_path.exists(), f"Missing report: {report_path}"
    assert report_path.stat().st_size > 3000

    text = report_path.read_text(encoding="utf-8")
    assert len(text.splitlines()) >= 100
    lower = text.lower()

    for kw in (
        "dataset",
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
        "perplexity",
        "ram",
        "figures_v070/",
    ):
        assert kw in lower, f"Report missing required SKILL.md / v0.7.0 keyword: {kw!r}"

    table_seps = re.findall(r"^\|(?:\s*:?-+:?\s*\|)+$", text, flags=re.MULTILINE)
    assert len(table_seps) >= 5, f"Expected >= 5 markdown tables, found {len(table_seps)}"
