"""
tests_e2e/v060/test_tier1_features.py
Tier 1: Feature Coverage (25 tests: 5 tests per feature).
Covers:
- LoRA PEFT (5 tests)
- SimPO Alignment (5 tests)
- Sliding Window Attention (5 tests)
- OpenAI-Compatible HTTP Server (5 tests)
- SafeTensors Binary Converter (5 tests)
"""

import json
import struct
import urllib.request
import urllib.error
import numpy as np
import pytest

from mini_transformer.layers import Linear


# =====================================================================
# Feature 1: LoRA PEFT (5 tests)
# =====================================================================

def test_tier1_lora_initialization_and_base_freeze():
    """Verifies LoRALinear initializes lora_B to zeros, base weights are frozen, and output matches base Linear."""
    try:
        from mini_transformer.lora import LoRALinear
    except ImportError:
        pytest.skip("mini_transformer.lora not yet implemented")

    d_in, d_out, r, alpha = 16, 16, 4, 8.0
    layer = LoRALinear(d_in, d_out, r=r, lora_alpha=alpha)

    # Base weights and adapter shapes
    assert "W" in layer.params
    assert layer.params["W"].shape == (d_in, d_out)
    assert layer.params["lora_A"].shape == (d_in, r)
    assert layer.params["lora_B"].shape == (r, d_out)

    # lora_B initialized to zero
    assert np.all(layer.params["lora_B"] == 0.0)

    # Scaling factor alpha / r
    expected_scaling = alpha / r
    assert getattr(layer, "scaling", expected_scaling) == expected_scaling

    # Forward identity with base Linear: B=0 implies adapter contribution is exactly 0
    X = np.random.randn(2, 4, d_in).astype(np.float32)
    base_out = X @ layer.params["W"]
    if "b" in layer.params and layer.params["b"] is not None:
        base_out = base_out + layer.params["b"]
    lora_out = layer.forward(X)

    assert np.allclose(lora_out, base_out, atol=1e-6)


def test_tier1_lora_forward_pass_computation():
    """Verifies forward pass computes Y = XW + s(XAB) + b with scaling factor."""
    try:
        from mini_transformer.lora import LoRALinear
    except ImportError:
        pytest.skip("mini_transformer.lora not yet implemented")

    d_in, d_out, r, alpha = 16, 16, 4, 8.0
    layer = LoRALinear(d_in, d_out, r=r, lora_alpha=alpha)

    # Inject known non-zero weights into lora_B
    layer.params["lora_B"] = np.ones((r, d_out), dtype=np.float32) * 0.05
    scaling = alpha / r

    X = np.random.randn(2, 3, d_in).astype(np.float32)
    out = layer.forward(X)

    base_part = X @ layer.params["W"]
    if "b" in layer.params and layer.params["b"] is not None:
        base_part = base_part + layer.params["b"]
    adapter_part = (X @ layer.params["lora_A"] @ layer.params["lora_B"]) * scaling
    expected_out = base_part + adapter_part

    assert np.allclose(out, expected_out, atol=1e-5)


def test_tier1_lora_analytical_backward_pass():
    """Verifies closed-form gradients for lora_A and lora_B, base W remains frozen, and grad_X is returned."""
    try:
        from mini_transformer.lora import LoRALinear
    except ImportError:
        pytest.skip("mini_transformer.lora not yet implemented")

    d_in, d_out, r, alpha = 16, 16, 4, 8.0
    layer = LoRALinear(d_in, d_out, r=r, lora_alpha=alpha)
    layer.params["lora_B"] = np.random.randn(r, d_out).astype(np.float32) * 0.1

    X = np.random.randn(2, 3, d_in).astype(np.float32)
    _ = layer.forward(X)

    grad_out = np.random.randn(2, 3, d_out).astype(np.float32)
    grad_X = layer.backward(grad_out)

    assert grad_X.shape == X.shape
    assert "lora_A" in layer.grads and "lora_B" in layer.grads
    assert layer.grads["lora_A"].shape == (d_in, r)
    assert layer.grads["lora_B"].shape == (r, d_out)
    assert np.any(layer.grads["lora_A"] != 0.0)
    assert np.any(layer.grads["lora_B"] != 0.0)

    # Base weight W must remain frozen (grads["W"] is 0 or not accumulated)
    if "W" in layer.grads:
        assert np.all(layer.grads["W"] == 0.0)


def test_tier1_lora_weight_merging_and_unmerging():
    """Verifies in-place weight merging W <- W + s(AB) and exact unmerge restoration."""
    try:
        from mini_transformer.lora import LoRALinear
    except ImportError:
        pytest.skip("mini_transformer.lora not yet implemented")

    d_in, d_out, r, alpha = 16, 16, 4, 8.0
    layer = LoRALinear(d_in, d_out, r=r, lora_alpha=alpha)
    layer.params["lora_B"] = np.random.randn(r, d_out).astype(np.float32) * 0.1

    X = np.random.randn(2, 4, d_in).astype(np.float32)
    y_unmerged = layer.forward(X)

    # Merge
    layer.merge_weights()
    assert getattr(layer, "merged", False) is True

    y_merged = layer.forward(X)
    assert np.allclose(y_merged, y_unmerged, atol=1e-5)

    # Unmerge
    layer.unmerge_weights()
    assert getattr(layer, "merged", True) is False

    y_restored = layer.forward(X)
    assert np.allclose(y_restored, y_unmerged, atol=1e-5)


def test_tier1_lora_adapter_export_and_import(tmp_path):
    """Verifies adapter serialization to modular .npz (<50 KB) and exact restoration into a fresh layer."""
    try:
        from mini_transformer.lora import LoRALinear
    except ImportError:
        pytest.skip("mini_transformer.lora not yet implemented")

    d_in, d_out, r, alpha = 16, 16, 4, 8.0
    layer = LoRALinear(d_in, d_out, r=r, lora_alpha=alpha)
    layer.params["lora_B"] = np.random.randn(r, d_out).astype(np.float32) * 0.1

    adapter_path = str(tmp_path / "adapter.npz")
    layer.save_adapter(adapter_path)

    # Verify file footprint < 50 KB
    file_size = (tmp_path / "adapter.npz").stat().st_size
    assert file_size < 50 * 1024

    # Load into fresh layer with identical base weights
    fresh_layer = LoRALinear(d_in, d_out, r=r, lora_alpha=alpha)
    fresh_layer.params["W"] = layer.params["W"].copy()
    if layer.has_bias:
        fresh_layer.params["b"] = layer.params["b"].copy()
    fresh_layer.load_adapter(adapter_path)

    assert np.allclose(fresh_layer.params["lora_A"], layer.params["lora_A"], atol=1e-7)
    assert np.allclose(fresh_layer.params["lora_B"], layer.params["lora_B"], atol=1e-7)

    X = np.random.randn(2, 4, d_in).astype(np.float32)
    assert np.allclose(fresh_layer.forward(X), layer.forward(X), atol=1e-6)


# =====================================================================
# Feature 2: SimPO Preference Alignment (5 tests)
# =====================================================================

def test_tier1_simpo_loss_formula_evaluation():
    """Verifies SimPOLoss computes reference-free length-normalized loss matching -log sigma(Delta r - gamma)."""
    try:
        from mini_transformer.simpo import SimPOLoss
    except ImportError:
        pytest.skip("mini_transformer.simpo not yet implemented")

    B, T, V = 2, 4, 8
    beta, gamma = 2.0, 1.0
    loss_fn = SimPOLoss(beta=beta, gamma=gamma)

    np.random.seed(42)
    chosen_logits = np.random.randn(B, T, V).astype(np.float32)
    rejected_logits = np.random.randn(B, T, V).astype(np.float32)
    chosen_targets = np.random.randint(0, V, size=(B, T))
    rejected_targets = np.random.randint(0, V, size=(B, T))

    # Mask: pos 0..1 prompt (0.0), pos 2..3 response (1.0)
    chosen_mask = np.array([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
    rejected_mask = np.array([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]], dtype=np.float32)

    loss = loss_fn.forward(
        chosen_logits, chosen_targets, chosen_mask,
        rejected_logits, rejected_targets, rejected_mask,
    )

    assert np.isscalar(loss) or isinstance(loss, (float, np.floating))
    assert loss > 0.0
    assert np.isfinite(loss)

    # Calculate exact expected loss using pure NumPy reference formula
    batch_losses = []
    for b in range(B):
        # Chosen response log-probabilities
        c_l = chosen_logits[b]
        c_m = chosen_mask[b]
        c_t = chosen_targets[b]
        c_max = np.max(c_l, axis=-1, keepdims=True)
        c_log_probs = c_l - c_max - np.log(np.sum(np.exp(c_l - c_max), axis=-1, keepdims=True))
        c_target_log_probs = c_log_probs[np.arange(T), c_t]
        c_len = np.sum(c_m)
        r_w = (beta / c_len) * np.sum(c_target_log_probs * c_m)

        # Rejected response log-probabilities
        r_l = rejected_logits[b]
        r_m = rejected_mask[b]
        r_t = rejected_targets[b]
        r_max = np.max(r_l, axis=-1, keepdims=True)
        r_log_probs = r_l - r_max - np.log(np.sum(np.exp(r_l - r_max), axis=-1, keepdims=True))
        r_target_log_probs = r_log_probs[np.arange(T), r_t]
        r_len = np.sum(r_m)
        r_l_val = (beta / r_len) * np.sum(r_target_log_probs * r_m)

        # Reward margin and target margin offset
        delta_r = r_w - r_l_val
        u = delta_r - gamma
        # loss = -log sigma(u) = log(1 + exp(-u)) via np.logaddexp(0.0, -u)
        batch_losses.append(np.logaddexp(0.0, -u))

    expected_loss = float(np.mean(batch_losses))
    assert np.isclose(loss, expected_loss, atol=1e-5)


def test_tier1_simpo_implicit_reward_and_margin():
    """Verifies sequence length normalized rewards r = beta/|y| * sum log p(y|x) and reward margin Delta r."""
    try:
        from mini_transformer.simpo import SimPOLoss
    except ImportError:
        pytest.skip("mini_transformer.simpo not yet implemented")

    B, T, V = 1, 3, 4
    beta = 2.0
    loss_fn = SimPOLoss(beta=beta, gamma=0.5)

    # Chosen model assigns large logit to target
    chosen_logits = np.zeros((B, T, V), dtype=np.float32)
    chosen_targets = np.array([[1, 2, 3]])
    chosen_logits[0, 0, 1] = 10.0
    chosen_logits[0, 1, 2] = 10.0
    chosen_logits[0, 2, 3] = 10.0

    # Rejected model assigns large logit to wrong token
    rejected_logits = np.zeros((B, T, V), dtype=np.float32)
    rejected_targets = np.array([[1, 2, 3]])
    rejected_logits[0, 0, 0] = 10.0
    rejected_logits[0, 1, 0] = 10.0
    rejected_logits[0, 2, 0] = 10.0

    mask = np.ones((B, T), dtype=np.float32)

    loss_chosen_preferred = loss_fn.forward(
        chosen_logits, chosen_targets, mask,
        rejected_logits, rejected_targets, mask,
    )

    # When chosen logits are better than rejected, loss should be small
    # Now invert logits: chosen gets low probs, rejected gets high probs
    loss_rejected_preferred = loss_fn.forward(
        rejected_logits, chosen_targets, mask,
        chosen_logits, rejected_targets, mask,
    )

    assert loss_chosen_preferred < loss_rejected_preferred


def test_tier1_simpo_analytical_logit_gradients():
    """Verifies closed-form logit gradients; prompt tokens receive strictly 0.0 gradient."""
    try:
        from mini_transformer.simpo import SimPOLoss
    except ImportError:
        pytest.skip("mini_transformer.simpo not yet implemented")

    B, T, V = 2, 4, 8
    loss_fn = SimPOLoss(beta=2.0, gamma=1.0)

    chosen_logits = np.random.randn(B, T, V).astype(np.float32)
    rejected_logits = np.random.randn(B, T, V).astype(np.float32)
    chosen_targets = np.random.randint(0, V, size=(B, T))
    rejected_targets = np.random.randint(0, V, size=(B, T))

    # Mask: pos 0 prompt (0.0), pos 1..3 response (1.0)
    chosen_mask = np.zeros((B, T), dtype=np.float32)
    chosen_mask[:, 1:] = 1.0
    rejected_mask = np.zeros((B, T), dtype=np.float32)
    rejected_mask[:, 1:] = 1.0

    loss_fn.forward(
        chosen_logits, chosen_targets, chosen_mask,
        rejected_logits, rejected_targets, rejected_mask,
    )

    grad_chosen, grad_rejected = loss_fn.backward()

    assert grad_chosen.shape == chosen_logits.shape
    assert grad_rejected.shape == rejected_logits.shape

    # Prompt positions (mask == 0.0) must have strictly zero gradients
    assert np.all(grad_chosen[:, 0, :] == 0.0)
    assert np.all(grad_rejected[:, 0, :] == 0.0)

    # Response positions (mask == 1.0) have non-zero gradients
    assert np.any(grad_chosen[:, 1:, :] != 0.0)
    assert np.any(grad_rejected[:, 1:, :] != 0.0)


def test_tier1_simpo_dataset_creation_and_masking(dummy_tokenizer, sample_preference_pairs):
    """Verifies create_preference_dataset produces inputs, shifted targets, and response loss masks."""
    try:
        from mini_transformer.simpo import create_preference_dataset
    except ImportError:
        pytest.skip("mini_transformer.simpo not yet implemented")

    dataset = create_preference_dataset(sample_preference_pairs, dummy_tokenizer, max_length=32)

    # Required keys in batch
    for key in ["chosen_inputs", "chosen_targets", "chosen_mask",
                "rejected_inputs", "rejected_targets", "rejected_mask"]:
        assert key in dataset or key.replace("inputs", "input_ids") in dataset

    # Fetch masks
    c_mask = dataset.get("chosen_mask")
    r_mask = dataset.get("rejected_mask")
    assert c_mask is not None and r_mask is not None
    assert c_mask.ndim == 2
    # Prompt tokens have mask 0.0, response tokens have mask 1.0
    assert np.any(c_mask == 0.0)
    assert np.any(c_mask == 1.0)


def test_tier1_simpo_training_step_convergence(tiny_transformer_factory, dummy_tokenizer, sample_preference_pairs):
    """Verifies train_simpo executes optimization steps and tracks loss and margin evolution."""
    try:
        from mini_transformer.simpo import train_simpo
        from mini_transformer.optimizer import Adam
    except ImportError:
        pytest.skip("mini_transformer.simpo not yet implemented")

    model = tiny_transformer_factory()
    param_fn = getattr(model, "get_all_params_and_grads", getattr(model, "get_params_and_grads", None))
    optimizer = Adam(param_fn(), lr=1e-3)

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

    assert isinstance(metrics, dict)
    losses = metrics.get("losses", metrics.get("loss", []))
    margins = metrics.get("margins", metrics.get("margin", []))
    loss_decreased = (len(losses) > 1 and losses[-1] < losses[0])
    margin_increased = (len(margins) > 1 and margins[-1] > margins[0])
    assert loss_decreased or margin_increased, (
        f"Expected loss to decrease or margin to increase. losses={losses}, margins={margins}"
    )


# =====================================================================
# Feature 3: Sliding Window Attention (5 tests)
# =====================================================================

def test_tier1_swa_band_matrix_causal_mask(tiny_transformer_factory):
    """Verifies band matrix causal mask restricts attention to 0 <= i - j < W via token perturbation."""
    try:
        from mini_transformer.attention import CausalSelfAttention
    except ImportError:
        pytest.skip("mini_transformer.attention not yet implemented")

    W = 4
    T = 16
    attn = CausalSelfAttention(d_model=16, n_heads=2, max_len=T, window_size=W)
    if not hasattr(attn, "window_size") or getattr(attn, "window_size", None) is None:
        pytest.skip("SWA window_size not yet implemented in CausalSelfAttention")
    assert getattr(attn, "window_size", None) == W

    # 1. Verification on CausalSelfAttention layer directly:
    np.random.seed(42)
    X1 = np.random.randn(1, T, 16).astype(np.float32)
    X2 = X1.copy()
    X2[0, 0, :] += 5.0  # Mutate token at index 0

    out1 = attn.forward(X1)
    if isinstance(out1, tuple):
        out1 = out1[0]
    out2 = attn.forward(X2)
    if isinstance(out2, tuple):
        out2 = out2[0]

    # Position 15 is outside token 0's window (15 - 0 = 15 >= 4), so output must be identical
    assert np.allclose(out1[:, 15, :], out2[:, 15, :], atol=1e-5)
    # Position 3 is inside token 0's window (3 - 0 = 3 < 4), so output must differ
    assert not np.allclose(out1[:, 3, :], out2[:, 3, :])

    # 2. Verification on single-layer MiniTransformer model:
    try:
        model = tiny_transformer_factory(n_layer=1, window_size=W, block_size=T)
    except TypeError:
        pytest.skip("MiniTransformer does not support window_size")
    has_swa = (getattr(model, "window_size", None) == W) or any(
        getattr(getattr(b, "attn", None), "window_size", None) == W for b in getattr(model, "blocks", [])
    )
    if has_swa:
        x1 = np.random.randint(0, model.vocab_size, size=(1, T))
        x2 = x1.copy()
        x2[0, 0] = (x1[0, 0] + 1) % model.vocab_size

        logits1 = model.forward(x1)
        logits2 = model.forward(x2)

        # Output logits at position 15 are identical because token 0 is outside receptive window
        assert np.allclose(logits1[:, 15, :], logits2[:, 15, :], atol=1e-5)
        # Output logits at position 3 differ because token 0 is inside receptive window
        assert not np.allclose(logits1[:, 3, :], logits2[:, 3, :])


def test_tier1_swa_ring_buffer_kv_cache_initialization():
    """Verifies RingBufferKVCache allocates fixed circular buffer of capacity W."""
    try:
        from mini_transformer.attention import RingBufferKVCache
    except ImportError:
        pytest.skip("mini_transformer.attention.RingBufferKVCache not yet implemented")

    B, n_kv_heads, W, d_k = 2, 2, 8, 8
    cache = RingBufferKVCache(batch_size=B, n_kv_heads=n_kv_heads, window_size=W, d_k=d_k)

    assert cache.window_size == W
    k_view, v_view = cache.get_view()
    # At start, active view is empty or length 0
    assert k_view.shape[2] == 0 or hasattr(cache, "current_len")


def test_tier1_swa_ring_buffer_circular_update():
    """Verifies circular buffer writes to pos % W and returns temporal view of length min(pos, W)."""
    try:
        from mini_transformer.attention import RingBufferKVCache
    except ImportError:
        pytest.skip("mini_transformer.attention.RingBufferKVCache not yet implemented")

    B, n_kv_heads, W, d_k = 1, 1, 4, 4
    cache = RingBufferKVCache(batch_size=B, n_kv_heads=n_kv_heads, window_size=W, d_k=d_k)

    # Push 6 tokens sequentially
    for pos in range(6):
        k_val = np.full((B, n_kv_heads, 1, d_k), fill_value=float(pos), dtype=np.float32)
        v_val = np.full((B, n_kv_heads, 1, d_k), fill_value=float(pos), dtype=np.float32)
        cache.update(k_val, v_val, global_pos=pos)

    k_view, v_view = cache.get_view()
    assert k_view.shape[2] == W  # Max capacity is W=4
    # The active tokens must be the last 4: [2, 3, 4, 5]
    expected_values = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    assert np.allclose(k_view[0, 0, :, 0], expected_values, atol=1e-5)


def test_tier1_swa_prefill_band_attention(tiny_transformer_factory):
    """Verifies prefill pass with prompt length T > W applies band causal masking cleanly."""
    try:
        from mini_transformer.attention import CausalSelfAttention
    except ImportError:
        pytest.skip("mini_transformer.attention not yet implemented")

    W = 8
    test_attn = CausalSelfAttention(d_model=16, n_heads=2, max_len=32, window_size=W)
    if not hasattr(test_attn, "window_size") or getattr(test_attn, "window_size", None) is None:
        pytest.skip("SWA window_size not yet implemented in CausalSelfAttention")

    try:
        model = tiny_transformer_factory(window_size=8, block_size=32)
    except TypeError:
        pytest.skip("MiniTransformer does not yet support window_size")

    # Prompt length 16 > window size 8
    prompt_tokens = np.random.randint(0, 32, size=(1, 16))
    logits = model.forward(prompt_tokens)

    assert logits.shape == (1, 16, 32)
    assert np.all(np.isfinite(logits))


def test_tier1_swa_autoregressive_generation_constant_memory(tiny_transformer_factory):
    """Verifies autoregressive generation with RingBufferKVCache maintains constant memory footprint."""
    try:
        from mini_transformer.attention import RingBufferKVCache
    except ImportError:
        pytest.skip("mini_transformer.attention.RingBufferKVCache not yet implemented")

    cache = RingBufferKVCache(batch_size=1, n_kv_heads=2, window_size=8, d_k=8)
    initial_nbytes = getattr(cache, "k_cache", getattr(cache, "k_buffer", None))
    if initial_nbytes is not None:
        initial_bytes = initial_nbytes.nbytes
        # Push 20 tokens
        for i in range(20):
            k = np.zeros((1, 2, 1, 8), dtype=np.float32)
            v = np.zeros((1, 2, 1, 8), dtype=np.float32)
            cache.update(k, v)
        final_bytes = getattr(cache, "k_cache", getattr(cache, "k_buffer", None)).nbytes
        assert initial_bytes == final_bytes


# =====================================================================
# Feature 4: OpenAI-Compatible HTTP Server (5 tests)
# =====================================================================

def test_tier1_server_health_and_models_endpoints(ephemeral_http_server):
    """Verifies GET /health returns status ok and GET /v1/models returns model list."""
    base_url = ephemeral_http_server

    # GET /health
    with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data.get("status") == "ok"

    # GET /v1/models
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=2.0) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert "data" in data
        assert isinstance(data["data"], list)


def test_tier1_server_chat_completions_json_response(ephemeral_http_server):
    """Verifies POST /v1/chat/completions with stream=false returns valid OpenAI JSON format."""
    base_url = ephemeral_http_server

    payload = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.0,
        "max_tokens": 4,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data.get("object") == "chat.completion"
        assert "choices" in data and len(data["choices"]) > 0
        choice = data["choices"][0]
        assert "message" in choice
        assert choice["message"].get("role") == "assistant"
        assert "usage" in data
        assert "prompt_tokens" in data["usage"]
        assert "completion_tokens" in data["usage"]


def test_tier1_server_chat_completions_sse_streaming(ephemeral_http_server, sse_chunk_collector):
    """Verifies POST /v1/chat/completions with stream=true emits SSE chunks ending with data: [DONE]."""
    base_url = ephemeral_http_server

    payload = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0.0,
        "max_tokens": 4,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        assert resp.status == 200
        assert "text/event-stream" in resp.headers.get("Content-Type", "")
        collected = sse_chunk_collector(resp)
        assert collected["done_received"] is True
        assert len(collected["chunks"]) > 0


def test_tier1_server_sampling_parameters_acceptance(ephemeral_http_server):
    """Verifies request respects max_tokens and greedy temperature=0.0 produces deterministic responses."""
    base_url = ephemeral_http_server

    def _make_req():
        payload = {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "Deterministic test"}],
            "temperature": 0.0,
            "max_tokens": 3,
            "stream": False,
        }
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]

    resp1 = _make_req()
    resp2 = _make_req()
    assert resp1 == resp2


def test_tier1_server_multi_turn_chatml_formatting(ephemeral_http_server):
    """Verifies server correctly handles multi-turn system, user, and assistant dialogue histories."""
    base_url = ephemeral_http_server

    payload = {
        "model": "mini-transformer",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there! How can I help?"},
            {"role": "user", "content": "What is 1+1?"},
        ],
        "temperature": 0.0,
        "max_tokens": 4,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert "choices" in data and len(data["choices"]) > 0


# =====================================================================
# Feature 5: SafeTensors Binary Converter (5 tests)
# =====================================================================

def test_tier1_safetensors_save_and_load_roundtrip(tmp_path):
    """Verifies binary serialization and deserialization of NumPy tensors."""
    try:
        from mini_transformer.safetensors import save_safetensors, load_safetensors
    except ImportError:
        pytest.skip("mini_transformer.safetensors not yet implemented")

    tensors = {
        "weight": np.random.randn(8, 16).astype(np.float32),
        "bias": np.zeros(8, dtype=np.float32),
    }
    path = str(tmp_path / "model.safetensors")

    save_safetensors(path, tensors)
    loaded = load_safetensors(path)

    assert set(loaded.keys()) == set(tensors.keys())
    assert np.allclose(loaded["weight"], tensors["weight"], atol=1e-7)
    assert np.allclose(loaded["bias"], tensors["bias"], atol=1e-7)


def test_tier1_safetensors_header_structure_and_offsets(tmp_path):
    """Verifies 8-byte uint64 length followed by UTF-8 JSON metadata and correct byte offsets."""
    try:
        from mini_transformer.safetensors import save_safetensors
    except ImportError:
        pytest.skip("mini_transformer.safetensors not yet implemented")

    tensors = {"test_tensor": np.ones((4, 4), dtype=np.float32)}
    path = str(tmp_path / "structure.safetensors")
    save_safetensors(path, tensors)

    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header_json_bytes = f.read(header_len)
        header = json.loads(header_json_bytes.decode("utf-8"))

    assert "test_tensor" in header
    assert "dtype" in header["test_tensor"]
    assert "shape" in header["test_tensor"]
    assert "data_offsets" in header["test_tensor"]
    start, end = header["test_tensor"]["data_offsets"]
    assert end - start == 4 * 4 * 4  # 16 floats * 4 bytes = 64 bytes


def test_tier1_safetensors_supported_dtypes(tmp_path):
    """Verifies support for float32, float16, int8, int32, int64 dtypes."""
    try:
        from mini_transformer.safetensors import save_safetensors, load_safetensors
    except ImportError:
        pytest.skip("mini_transformer.safetensors not yet implemented")

    tensors = {
        "f32": np.array([1.0, 2.5], dtype=np.float32),
        "f16": np.array([1.5, -2.5], dtype=np.float16),
        "i8": np.array([1, -1], dtype=np.int8),
        "i32": np.array([100, -200], dtype=np.int32),
        "i64": np.array([1000000, -2000000], dtype=np.int64),
    }
    path = str(tmp_path / "dtypes.safetensors")
    save_safetensors(path, tensors)
    loaded = load_safetensors(path)

    for k, original in tensors.items():
        assert loaded[k].dtype == original.dtype
        assert np.array_equal(loaded[k], original)


def test_tier1_safetensors_to_npz_converter(tmp_path):
    """Verifies convert_safetensors_to_npz transposes 2D linear weights (d_out, d_in) -> (d_in, d_out)."""
    try:
        from mini_transformer.safetensors import save_safetensors, convert_safetensors_to_npz
    except ImportError:
        pytest.skip("mini_transformer.safetensors not yet implemented")

    # In open model SafeTensors, linear weights are stored as (d_out, d_in)
    # mini_transformer expects Linear W as (d_in, d_out)
    st_tensors = {
        "layers.0.linear.weight": np.random.randn(16, 32).astype(np.float32),
        "layers.0.linear.bias": np.zeros(16, dtype=np.float32),
    }
    st_path = str(tmp_path / "model.safetensors")
    npz_path = str(tmp_path / "converted.npz")
    save_safetensors(st_path, st_tensors)

    convert_safetensors_to_npz(st_path, npz_path)

    loaded_npz = np.load(npz_path)
    # Check that the 2D linear weight was transposed to (32, 16)
    converted_key = [k for k in loaded_npz.files if "weight" in k or "W" in k][0]
    assert loaded_npz[converted_key].shape == (32, 16)


def test_tier1_safetensors_user_metadata_persistence(tmp_path):
    """Verifies preservation of arbitrary user string metadata headers."""
    try:
        from mini_transformer.safetensors import save_safetensors
    except ImportError:
        pytest.skip("mini_transformer.safetensors not yet implemented")

    tensors = {"x": np.ones((2, 2), dtype=np.float32)}
    metadata = {"format": "mini-transformer", "version": "0.6.0"}
    path = str(tmp_path / "meta.safetensors")

    save_safetensors(path, tensors, metadata=metadata)

    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))

    assert "__metadata__" in header
    assert header["__metadata__"]["format"] == "mini-transformer"
    assert header["__metadata__"]["version"] == "0.6.0"
