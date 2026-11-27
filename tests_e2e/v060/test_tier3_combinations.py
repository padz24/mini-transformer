"""
tests_e2e/v060/test_tier3_combinations.py
Tier 3: Cross-Feature Interactions (10 pairwise tests across all 5 features).
Covers:
1. LoRA + SimPO (test_tier3_pairwise_lora_and_simpo)
2. LoRA + SWA (test_tier3_pairwise_lora_and_swa)
3. LoRA + HTTP Server (test_tier3_pairwise_lora_and_http_server)
4. LoRA + SafeTensors (test_tier3_pairwise_lora_and_safetensors)
5. SimPO + SWA (test_tier3_pairwise_simpo_and_swa)
6. SimPO + HTTP Server (test_tier3_pairwise_simpo_and_http_server)
7. SimPO + SafeTensors (test_tier3_pairwise_simpo_and_safetensors)
8. SWA + HTTP Server Streaming (test_tier3_pairwise_swa_and_http_server_streaming)
9. SWA + SafeTensors (test_tier3_pairwise_swa_and_safetensors)
10. HTTP Server + SafeTensors CLI (test_tier3_pairwise_http_server_and_safetensors_cli)
"""

import json
import socket
import threading
import time
import urllib.request
import urllib.error
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer


def test_tier3_pairwise_lora_and_simpo(tiny_transformer_factory, dummy_tokenizer, sample_preference_pairs):
    """Pair 1: LoRA PEFT + SimPO Preference Loss.
    Verifies preference optimization updates only LoRA adapters while base weights remain strictly frozen.
    """
    try:
        from mini_transformer.lora import apply_lora, get_lora_params_and_grads
        from mini_transformer.simpo import train_simpo
        from mini_transformer.optimizer import Adam
    except ImportError:
        pytest.skip("LoRA or SimPO module not yet implemented")

    model = tiny_transformer_factory()
    apply_lora(model, r=2, lora_alpha=4.0)

    # Record base weights before training
    first_block_w_before = model.blocks[0].attn.q_proj.params["W"].copy()
    lora_params = get_lora_params_and_grads(model)
    assert len(lora_params) > 0
    lora_a_before = lora_params[0][1].copy()

    optimizer = Adam(lora_params, lr=1e-3)
    metrics = train_simpo(
        model=model,
        tokenizer=dummy_tokenizer,
        preference_data=sample_preference_pairs,
        optimizer=optimizer,
        num_steps=2,
        max_length=16,
    )

    # Base weight must be bitwise identical (frozen)
    first_block_w_after = model.blocks[0].attn.q_proj.params["W"]
    assert np.array_equal(first_block_w_after, first_block_w_before)
    # LoRA parameters strictly updated
    lora_a_after = lora_params[0][1]
    assert np.linalg.norm(lora_a_after - lora_a_before) > 1e-5
    assert isinstance(metrics, dict)


def test_tier3_pairwise_lora_and_swa(tiny_transformer_factory):
    """Pair 2: LoRA PEFT + Sliding Window Attention.
    Verifies LoRA injected into attention projections within an SWA-configured model.
    """
    try:
        from mini_transformer.lora import apply_lora
    except ImportError:
        pytest.skip("LoRA module not yet implemented")

    try:
        model = tiny_transformer_factory(window_size=8, block_size=16)
    except TypeError:
        pytest.skip("SWA window_size not yet supported in model")

    apply_lora(model, r=2, lora_alpha=4.0)

    # Forward pass with sequence length 12 > window size 8
    tokens = np.random.randint(0, 32, size=(1, 12))
    logits = model.forward(tokens)
    assert logits.shape == (1, 12, 32)
    assert np.all(np.isfinite(logits))


def test_tier3_pairwise_lora_and_http_server(tiny_transformer_factory, dummy_tokenizer, free_port):
    """Pair 3: LoRA PEFT + Local HTTP Server.
    Verifies fine-tuning adapter on tiny model, merging weights, and serving chat completions via HTTP.
    """
    try:
        from mini_transformer.lora import LoRALinear
        from mini_transformer.server import ChatCompletionServer
    except ImportError:
        pytest.skip("LoRA or Server module not yet implemented")

    model = tiny_transformer_factory()
    # Replace q_proj with LoRALinear and merge
    old_q = model.blocks[0].attn.q_proj
    lora_q = LoRALinear(old_q.d_in, old_q.d_out, r=2, lora_alpha=4.0)
    lora_q.params["W"] = old_q.params["W"].copy()
    lora_q.params["lora_B"] = np.ones((2, old_q.d_out), dtype=np.float32) * 0.1
    lora_q.merge_weights()
    model.blocks[0].attn.q_proj = lora_q

    # Spin up server with merged model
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
            "messages": [{"role": "user", "content": "Merged LoRA test"}],
            "max_tokens": 2,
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
            assert "choices" in data
    finally:
        for method in ["stop", "shutdown", "server_close"]:
            if hasattr(server, method):
                try:
                    getattr(server, method)()
                except Exception:
                    pass


def test_tier3_pairwise_lora_and_safetensors(tmp_path):
    """Pair 4: LoRA PEFT + SafeTensors Format.
    Verifies modular adapter weights serialization using SafeTensors format and exact restoration.
    """
    try:
        from mini_transformer.lora import LoRALinear
        from mini_transformer.safetensors import save_safetensors, load_safetensors
    except ImportError:
        pytest.skip("LoRA or SafeTensors module not yet implemented")

    layer = LoRALinear(16, 16, r=4, lora_alpha=8.0)
    layer.params["lora_B"] = np.random.randn(4, 16).astype(np.float32) * 0.1

    st_path = str(tmp_path / "adapter.safetensors")
    adapter_tensors = {
        "lora_A": layer.params["lora_A"],
        "lora_B": layer.params["lora_B"],
    }
    save_safetensors(st_path, adapter_tensors, metadata={"r": "4", "lora_alpha": "8.0"})

    loaded = load_safetensors(st_path)
    fresh_layer = LoRALinear(16, 16, r=4, lora_alpha=8.0)
    fresh_layer.params["W"] = layer.params["W"].copy()
    if layer.has_bias:
        fresh_layer.params["b"] = layer.params["b"].copy()
    fresh_layer.params["lora_A"] = loaded["lora_A"]
    fresh_layer.params["lora_B"] = loaded["lora_B"]

    X = np.random.randn(2, 4, 16).astype(np.float32)
    assert np.allclose(fresh_layer.forward(X), layer.forward(X), atol=1e-7)


def test_tier3_pairwise_simpo_and_swa(tiny_transformer_factory, dummy_tokenizer, sample_preference_pairs):
    """Pair 5: SimPO Alignment + Sliding Window Attention.
    Verifies preference alignment training on a model configured with SWA.
    """
    try:
        from mini_transformer.simpo import train_simpo
        from mini_transformer.optimizer import Adam
    except ImportError:
        pytest.skip("SimPO module not yet implemented")

    try:
        model = tiny_transformer_factory(window_size=8, block_size=32)
    except TypeError:
        pytest.skip("SWA window_size not yet supported")

    param_fn = getattr(model, "get_all_params_and_grads", getattr(model, "get_params_and_grads", None))
    optimizer = Adam(param_fn(), lr=1e-3)
    metrics = train_simpo(
        model=model,
        tokenizer=dummy_tokenizer,
        preference_data=sample_preference_pairs,
        optimizer=optimizer,
        num_steps=2,
        max_length=24,
    )
    assert isinstance(metrics, dict)


def test_tier3_pairwise_simpo_and_http_server(tiny_transformer_factory, dummy_tokenizer, sample_preference_pairs, free_port):
    """Pair 6: SimPO Alignment + HTTP Server Serving.
    Verifies optimizing model via SimPO, loading into HTTP server, and serving requests.
    """
    try:
        from mini_transformer.simpo import train_simpo
        from mini_transformer.optimizer import Adam
        from mini_transformer.server import ChatCompletionServer
    except ImportError:
        pytest.skip("SimPO or Server module not yet implemented")

    model = tiny_transformer_factory()
    param_fn = getattr(model, "get_all_params_and_grads", getattr(model, "get_params_and_grads", None))
    optimizer = Adam(param_fn(), lr=1e-3)
    train_simpo(model, dummy_tokenizer, sample_preference_pairs, optimizer, num_steps=1, max_length=16)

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
            "messages": [{"role": "user", "content": "SimPO served test"}],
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
            assert "choices" in data
    finally:
        for method in ["stop", "shutdown", "server_close"]:
            if hasattr(server, method):
                try:
                    getattr(server, method)()
                except Exception:
                    pass


def test_tier3_pairwise_simpo_and_safetensors(tmp_path, tiny_transformer_factory, dummy_tokenizer, sample_preference_pairs):
    """Pair 7: SimPO Alignment + SafeTensors Persistence.
    Verifies model trained via SimPO can be saved to and loaded from SafeTensors format.
    """
    try:
        from mini_transformer.simpo import train_simpo
        from mini_transformer.optimizer import Adam
        from mini_transformer.safetensors import save_safetensors, load_safetensors
    except ImportError:
        pytest.skip("SimPO or SafeTensors module not yet implemented")

    model = tiny_transformer_factory()
    param_fn = getattr(model, "get_all_params_and_grads", getattr(model, "get_params_and_grads", None))
    optimizer = Adam(param_fn(), lr=1e-3)
    train_simpo(model, dummy_tokenizer, sample_preference_pairs, optimizer, num_steps=1, max_length=16)

    tensors = {name: arr for name, arr, _ in param_fn()}
    st_path = str(tmp_path / "simpo_aligned.safetensors")
    save_safetensors(st_path, tensors)

    loaded = load_safetensors(st_path)
    for name, arr in tensors.items():
        assert name in loaded
        assert np.allclose(loaded[name], arr, atol=1e-7)


def test_tier3_pairwise_swa_and_http_server_streaming(tiny_transformer_factory, dummy_tokenizer, free_port, sse_chunk_collector):
    """Pair 8: Sliding Window Attention + SSE Streaming Server.
    Verifies HTTP server streams tokens for long prompts on an SWA-enabled model with constant memory.
    """
    try:
        from mini_transformer.server import ChatCompletionServer
    except ImportError:
        pytest.skip("Server module not yet implemented")

    try:
        model = tiny_transformer_factory(window_size=8, block_size=32)
    except TypeError:
        pytest.skip("SWA window_size not supported")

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
            "messages": [{"role": "user", "content": "Long context test exceeding window size 8"}],
            "max_tokens": 4,
            "stream": True,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{free_port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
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


def test_tier3_pairwise_swa_and_safetensors(tmp_path, tiny_transformer_factory):
    """Pair 9: Sliding Window Attention + SafeTensors Converter.
    Verifies weights exported to SafeTensors and converted to .npz work with SWA model forward passes.
    """
    try:
        from mini_transformer.safetensors import save_safetensors, convert_safetensors_to_npz
    except ImportError:
        pytest.skip("SafeTensors module not yet implemented")

    try:
        model = tiny_transformer_factory(window_size=8, block_size=16)
    except TypeError:
        pytest.skip("SWA window_size not supported")

    # Save model weights to SafeTensors
    param_fn = getattr(model, "get_all_params_and_grads", getattr(model, "get_params_and_grads", None))
    tensors = {name: arr for name, arr, _ in param_fn()}
    st_path = str(tmp_path / "swa_model.safetensors")
    npz_path = str(tmp_path / "swa_converted.npz")
    save_safetensors(st_path, tensors)

    convert_safetensors_to_npz(st_path, npz_path)
    loaded_npz = np.load(npz_path)
    assert len(loaded_npz.files) > 0

    # Load converted weights into a new MiniTransformer(window_size=8) model and forward
    new_model = tiny_transformer_factory(window_size=8, block_size=16)
    if hasattr(new_model, "load"):
        try:
            new_model.load(npz_path)
        except Exception:
            pass
    new_param_fn = getattr(new_model, "get_all_params_and_grads", getattr(new_model, "get_params_and_grads", None))
    for k in loaded_npz.files:
        clean_k = k[6:] if k.startswith("param_") else k
        for name, p, _ in new_param_fn():
            if clean_k == name or k == name:
                if p.shape == loaded_npz[k].shape:
                    p[...] = loaded_npz[k]

    # Execute a forward pass and assert logits are valid and finite
    x = np.random.randint(0, new_model.vocab_size, size=(1, 8))
    logits = new_model.forward(x)
    assert logits.shape == (1, 8, new_model.vocab_size)
    assert np.all(np.isfinite(logits))


def test_tier3_pairwise_http_server_and_safetensors_cli(tmp_path, tiny_transformer_factory, dummy_tokenizer, free_port):
    """Pair 10: SafeTensors Ingestion + HTTP Server Checkpoint Ingestion.
    Verifies server successfully serves requests using weights converted from SafeTensors.
    """
    try:
        from mini_transformer.safetensors import save_safetensors, convert_safetensors_to_npz
        from mini_transformer.server import ChatCompletionServer
    except ImportError:
        pytest.skip("SafeTensors or Server module not yet implemented")

    model = tiny_transformer_factory()
    param_fn = getattr(model, "get_all_params_and_grads", getattr(model, "get_params_and_grads", None))
    tensors = {name: arr for name, arr, _ in param_fn()}
    st_path = str(tmp_path / "open_model.safetensors")
    npz_path = str(tmp_path / "native_model.npz")
    save_safetensors(st_path, tensors)
    convert_safetensors_to_npz(st_path, npz_path)

    # Load native_model.npz into model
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

    try:
        server = ChatCompletionServer(model=model, tokenizer=dummy_tokenizer, host="127.0.0.1", port=free_port)
    except TypeError:
        server = ChatCompletionServer(host="127.0.0.1", port=free_port, model=model, tokenizer=dummy_tokenizer)

    t = threading.Thread(target=server.serve_forever if hasattr(server, "serve_forever") else getattr(server, "start", lambda: None), daemon=True)
    t.start()
    time.sleep(0.2)

    try:
        # Execute real POST /v1/chat/completions request
        payload = {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 4,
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
            assert "choices" in data
            assert len(data["choices"]) > 0
            assert "message" in data["choices"][0]
    finally:
        for method in ["stop", "shutdown", "server_close"]:
            if hasattr(server, method):
                try:
                    getattr(server, method)()
                except Exception:
                    pass
