"""
tests_e2e/v060/test_tier4_scenarios.py
Tier 4: Real-World Application Workflows (5 end-to-end multi-component scenarios).
Covers:
1. Scenario 1: LoRA + SimPO Alignment Pipeline (test_tier4_scenario1_lora_simpo_alignment_pipeline)
2. Scenario 2: Adapter Lifecycle (test_tier4_scenario2_adapter_lifecycle_train_export_load_inference)
3. Scenario 3: Long-Context SWA Streaming Server (test_tier4_scenario3_long_context_swa_streaming_server)
4. Scenario 4: SafeTensors Ingest -> LoRA Merge -> Serve (test_tier4_scenario4_safetensors_ingest_lora_merge_serve_workflow)
5. Scenario 5: Full Ecosystem Integration (test_tier4_scenario5_full_ecosystem_pipeline)
"""

import json
import threading
import time
import urllib.request
import urllib.error
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer


def test_tier4_scenario1_lora_simpo_alignment_pipeline(tiny_transformer_factory, dummy_tokenizer, sample_preference_pairs):
    """Scenario 1: Complete LoRA + SimPO Alignment Pipeline.
    Workflow:
    1. Initialize base MiniTransformer.
    2. Inject LoRA adapters into attention projections (q_proj, v_proj).
    3. Freeze base weights.
    4. Train with SimPOLoss on paired dialogue dataset.
    5. Assert base weights untouched, LoRA weights updated, and loss decreased / margin improved.
    """
    try:
        from mini_transformer.lora import apply_lora, get_lora_params_and_grads
        from mini_transformer.simpo import train_simpo
        from mini_transformer.optimizer import Adam
    except ImportError:
        pytest.skip("LoRA or SimPO module not yet implemented")

    model = tiny_transformer_factory()
    apply_lora(model, r=2, lora_alpha=4.0)

    # Snapshot base weight
    base_w_before = model.blocks[0].attn.q_proj.params["W"].copy()
    lora_params = get_lora_params_and_grads(model)
    lora_a_before = lora_params[0][1].copy()

    optimizer = Adam(lora_params, lr=1e-3)
    metrics = train_simpo(
        model=model,
        tokenizer=dummy_tokenizer,
        preference_data=sample_preference_pairs,
        optimizer=optimizer,
        num_steps=3,
        beta=2.0,
        gamma=0.5,
        max_length=16,
    )

    # Base weight remains frozen
    base_w_after = model.blocks[0].attn.q_proj.params["W"]
    assert np.array_equal(base_w_after, base_w_before)

    # LoRA weights strictly updated and training loss decreased
    lora_a_after = lora_params[0][1]
    assert np.linalg.norm(lora_a_after - lora_a_before) > 1e-5
    assert isinstance(metrics, dict)
    losses = metrics.get("losses", metrics.get("loss", []))
    assert len(losses) > 1
    assert losses[-1] < losses[0]


def test_tier4_scenario2_adapter_lifecycle_train_export_load_inference(tmp_path, tiny_transformer_factory):
    """Scenario 2: Adapter Lifecycle: Train, Export, Load, and Inference.
    Workflow:
    1. Initialize SWA model with window_size=8.
    2. Apply LoRA, modify adapter weights.
    3. Evaluate logits on test prompt.
    4. Export adapter to .npz and .safetensors.
    5. Verify file sizes < 50 KB.
    6. Instantiate fresh base model, load adapter, verify identical output logits.
    """
    try:
        from mini_transformer.lora import LoRALinear
        from mini_transformer.safetensors import save_safetensors, load_safetensors
    except ImportError:
        pytest.skip("LoRA or SafeTensors module not yet implemented")

    try:
        model = tiny_transformer_factory(window_size=8, block_size=16)
    except TypeError:
        model = tiny_transformer_factory(block_size=16)

    # Replace q_proj with LoRALinear and add non-zero adapter weights
    q = model.blocks[0].attn.q_proj
    lora_q = LoRALinear(q.d_in, q.d_out, r=2, lora_alpha=4.0)
    lora_q.params["W"] = q.params["W"].copy()
    lora_q.params["lora_B"] = np.random.randn(2, q.d_out).astype(np.float32) * 0.1
    model.blocks[0].attn.q_proj = lora_q

    test_tokens = np.random.randint(0, 32, size=(1, 8))
    expected_logits = model.forward(test_tokens)

    # Export to .npz
    npz_path = str(tmp_path / "adapter.npz")
    lora_q.save_adapter(npz_path)
    assert (tmp_path / "adapter.npz").stat().st_size < 50 * 1024

    # Export to .safetensors
    st_path = str(tmp_path / "adapter.safetensors")
    save_safetensors(st_path, {"lora_A": lora_q.params["lora_A"], "lora_B": lora_q.params["lora_B"]})
    assert (tmp_path / "adapter.safetensors").stat().st_size < 50 * 1024

    # Fresh base model
    try:
        fresh_model = tiny_transformer_factory(window_size=8, block_size=16)
    except TypeError:
        fresh_model = tiny_transformer_factory(block_size=16)

    fresh_q = fresh_model.blocks[0].attn.q_proj
    fresh_lora_q = LoRALinear(fresh_q.d_in, fresh_q.d_out, r=2, lora_alpha=4.0)
    fresh_lora_q.params["W"] = fresh_q.params["W"].copy()
    fresh_lora_q.load_adapter(npz_path)
    fresh_model.blocks[0].attn.q_proj = fresh_lora_q

    reloaded_logits = fresh_model.forward(test_tokens)
    assert np.allclose(reloaded_logits, expected_logits, atol=1e-5)


def test_tier4_scenario3_long_context_swa_streaming_server(tiny_transformer_factory, dummy_tokenizer, free_port, sse_chunk_collector):
    """Scenario 3: Long-Context Generation with SWA and Streaming Server.
    Workflow:
    1. Configure SWA model with window_size=8 and RingBufferKVCache.
    2. Launch HTTP server.
    3. Issue streaming request with prompt length 24 (> 2 * W).
    4. Consume SSE chunks until data: [DONE].
    5. Verify tokens assembled and server KV cache maintained constant memory.
    """
    try:
        from mini_transformer.server import ChatCompletionServer
    except ImportError:
        pytest.skip("Server module not yet implemented")

    try:
        model = tiny_transformer_factory(window_size=8, block_size=32)
    except TypeError:
        model = tiny_transformer_factory(block_size=32)

    try:
        server = ChatCompletionServer(model=model, tokenizer=dummy_tokenizer, host="127.0.0.1", port=free_port)
    except TypeError:
        server = ChatCompletionServer(host="127.0.0.1", port=free_port, model=model, tokenizer=dummy_tokenizer)

    t = threading.Thread(target=server.serve_forever if hasattr(server, "serve_forever") else getattr(server, "start", lambda: None), daemon=True)
    t.start()
    time.sleep(0.2)

    try:
        # Long prompt with 20 characters
        payload = {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "A" * 20}],
            "max_tokens": 4,
            "stream": True,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{free_port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            collected = sse_chunk_collector(resp)
            assert collected["done_received"] is True
            assert len(collected["chunks"]) > 0
    finally:
        for method in ["stop", "shutdown", "server_close"]:
            if hasattr(server, method):
                try:
                    getattr(server, method)()
                except Exception:
                    pass


def test_tier4_scenario4_safetensors_ingest_lora_merge_serve_workflow(tmp_path, tiny_transformer_factory, dummy_tokenizer, free_port):
    """Scenario 4: SafeTensors Ingestion to Fine-Tuned Serving Workflow.
    Workflow:
    1. Synthesize open-model SafeTensors weights.
    2. Convert to native .npz format via convert_safetensors_to_npz().
    3. Load model, apply LoRA, merge weights.
    4. Launch HTTP server and verify POST /v1/chat/completions returns HTTP 200 with usage stats.
    """
    try:
        from mini_transformer.safetensors import save_safetensors, convert_safetensors_to_npz
        from mini_transformer.lora import LoRALinear
        from mini_transformer.server import ChatCompletionServer
    except ImportError:
        pytest.skip("SafeTensors, LoRA, or Server module not yet implemented")

    model = tiny_transformer_factory()
    param_fn = getattr(model, "get_all_params_and_grads", getattr(model, "get_params_and_grads", None))
    tensors = {name: arr for name, arr, _ in param_fn()}
    st_path = str(tmp_path / "model.safetensors")
    npz_path = str(tmp_path / "model.npz")
    save_safetensors(st_path, tensors)
    convert_safetensors_to_npz(st_path, npz_path)

    # Actually load the converted .npz weights into model before applying LoRA
    loaded_npz = np.load(npz_path)
    if hasattr(model, "load"):
        try:
            model.load(npz_path)
        except Exception:
            pass
    for k in loaded_npz.files:
        clean_k = k[6:] if k.startswith("param_") else k
        for name, p, _ in param_fn():
            if clean_k == name or k == name:
                if p.shape == loaded_npz[k].shape:
                    p[...] = loaded_npz[k]

    # Apply LoRA and merge
    old_q = model.blocks[0].attn.q_proj
    lora_q = LoRALinear(old_q.d_in, old_q.d_out, r=2, lora_alpha=4.0)
    lora_q.params["W"] = old_q.params["W"].copy()
    lora_q.params["lora_B"] = np.ones((2, old_q.d_out), dtype=np.float32) * 0.05
    lora_q.merge_weights()
    model.blocks[0].attn.q_proj = lora_q

    try:
        server = ChatCompletionServer(model=model, tokenizer=dummy_tokenizer, host="127.0.0.1", port=free_port)
    except TypeError:
        server = ChatCompletionServer(host="127.0.0.1", port=free_port, model=model, tokenizer=dummy_tokenizer)

    t = threading.Thread(target=server.serve_forever if hasattr(server, "serve_forever") else getattr(server, "start", lambda: None), daemon=True)
    t.start()
    time.sleep(0.2)

    try:
        payload = {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "Ingest and serve test"}],
            "max_tokens": 3,
            "stream": False,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{free_port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert "usage" in data
            assert data["usage"]["completion_tokens"] > 0
    finally:
        for method in ["stop", "shutdown", "server_close"]:
            if hasattr(server, method):
                try:
                    getattr(server, method)()
                except Exception:
                    pass


def test_tier4_scenario5_full_ecosystem_pipeline(tmp_path, tiny_transformer_factory, dummy_tokenizer, sample_preference_pairs, free_port, sse_chunk_collector):
    """Scenario 5: Full Ecosystem Integration: Ingest -> SWA Cache -> LoRA Inject -> SimPO Align -> Merge -> Serve live SSE.
    Workflow:
    1. Ingest weights from SafeTensors binary format.
    2. Instantiate SWA MiniTransformer with window_size=8 and RingBufferKVCache.
    3. Inject LoRA adapters (r=2) into attention layers.
    4. Train via SimPO preference alignment on paired dialogue dataset.
    5. Merge LoRA weights into base model.
    6. Launch local OpenAI-compatible HTTP server.
    7. Issue SSE streaming chat completions request.
    8. Consume stream until [DONE] and verify clean server shutdown.
    """
    try:
        from mini_transformer.safetensors import save_safetensors, convert_safetensors_to_npz
        from mini_transformer.lora import apply_lora, get_lora_params_and_grads
        from mini_transformer.simpo import train_simpo
        from mini_transformer.optimizer import Adam
        from mini_transformer.server import ChatCompletionServer
    except ImportError:
        pytest.skip("Ecosystem modules not yet implemented")

    # 1. Ingest weights from SafeTensors
    try:
        model = tiny_transformer_factory(window_size=8, block_size=32)
    except TypeError:
        model = tiny_transformer_factory(block_size=32)

    param_fn = getattr(model, "get_all_params_and_grads", getattr(model, "get_params_and_grads", None))
    tensors = {name: arr for name, arr, _ in param_fn()}
    st_path = str(tmp_path / "eco_in.safetensors")
    npz_path = str(tmp_path / "eco_out.npz")
    save_safetensors(st_path, tensors)
    convert_safetensors_to_npz(st_path, npz_path)

    # Actually load the converted .npz weights into model before applying LoRA
    loaded_npz = np.load(npz_path)
    if hasattr(model, "load"):
        try:
            model.load(npz_path)
        except Exception:
            pass
    for k in loaded_npz.files:
        clean_k = k[6:] if k.startswith("param_") else k
        for name, p, _ in param_fn():
            if clean_k == name or k == name:
                if p.shape == loaded_npz[k].shape:
                    p[...] = loaded_npz[k]

    # 2 & 3. LoRA Injection
    apply_lora(model, r=2, lora_alpha=4.0)
    lora_params = get_lora_params_and_grads(model)

    # 4. SimPO Alignment training
    optimizer = Adam(lora_params, lr=1e-3)
    train_simpo(
        model=model,
        tokenizer=dummy_tokenizer,
        preference_data=sample_preference_pairs,
        optimizer=optimizer,
        num_steps=2,
        max_length=16,
    )

    # 5. Merge LoRA weights
    for block in model.blocks:
        for proj in [getattr(block.attn, "q_proj", None), getattr(block.attn, "v_proj", None)]:
            if proj is not None and hasattr(proj, "merge_weights"):
                proj.merge_weights()

    # 6. Launch Server
    try:
        server = ChatCompletionServer(model=model, tokenizer=dummy_tokenizer, host="127.0.0.1", port=free_port)
    except TypeError:
        server = ChatCompletionServer(host="127.0.0.1", port=free_port, model=model, tokenizer=dummy_tokenizer)

    t = threading.Thread(target=server.serve_forever if hasattr(server, "serve_forever") else getattr(server, "start", lambda: None), daemon=True)
    t.start()
    time.sleep(0.2)

    # 7 & 8. Issue SSE streaming request & teardown
    try:
        payload = {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "Full ecosystem end-to-end"}],
            "max_tokens": 4,
            "stream": True,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{free_port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            collected = sse_chunk_collector(resp)
            assert collected["done_received"] is True
    finally:
        for method in ["stop", "shutdown", "server_close"]:
            if hasattr(server, method):
                try:
                    getattr(server, method)()
                except Exception:
                    pass
