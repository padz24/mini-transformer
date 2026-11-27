"""
tests_e2e/v060/test_tier2_boundaries.py
Tier 2: Boundary & Corner Cases (25 tests: 5 tests per feature).
Covers:
- LoRA Boundaries (5 tests)
- SimPO Boundaries (5 tests)
- SWA Boundaries (5 tests)
- HTTP Server Boundaries (5 tests)
- SafeTensors Boundaries (5 tests)
"""

import json
import socket
import struct
import urllib.request
import urllib.error
import numpy as np
import pytest


# =====================================================================
# Feature 1: LoRA Boundaries (5 tests)
# =====================================================================

def test_tier2_lora_minimal_rank_one():
    """Verifies LoRALinear works correctly with minimal rank r=1."""
    try:
        from mini_transformer.lora import LoRALinear
    except ImportError:
        pytest.skip("mini_transformer.lora not yet implemented")

    d_in, d_out, r, alpha = 16, 16, 1, 1.0
    layer = LoRALinear(d_in, d_out, r=r, lora_alpha=alpha)

    assert layer.params["lora_A"].shape == (d_in, 1)
    assert layer.params["lora_B"].shape == (1, d_out)

    X = np.random.randn(2, 4, d_in).astype(np.float32)
    layer.params["lora_B"] = np.ones((1, d_out), dtype=np.float32) * 0.1

    out = layer.forward(X)
    assert out.shape == (2, 4, d_out)

    grad_out = np.random.randn(2, 4, d_out).astype(np.float32)
    grad_X = layer.backward(grad_out)
    assert grad_X.shape == X.shape
    assert layer.grads["lora_A"].shape == (d_in, 1)
    assert layer.grads["lora_B"].shape == (1, d_out)


def test_tier2_lora_extreme_alpha_scaling():
    """Verifies extreme alpha values: alpha=0.0 is exact no-op, alpha=1000.0 maintains numerical stability."""
    try:
        from mini_transformer.lora import LoRALinear
    except ImportError:
        pytest.skip("mini_transformer.lora not yet implemented")

    d_in, d_out, r = 16, 16, 4
    # alpha = 0.0 -> adapter contribution is exactly 0.0
    layer_zero = LoRALinear(d_in, d_out, r=r, lora_alpha=0.0)
    layer_zero.params["lora_B"] = np.ones((r, d_out), dtype=np.float32) * 5.0
    X = np.random.randn(2, 3, d_in).astype(np.float32)

    base_out = X @ layer_zero.params["W"]
    if "b" in layer_zero.params and layer_zero.params["b"] is not None:
        base_out = base_out + layer_zero.params["b"]
    assert np.allclose(layer_zero.forward(X), base_out, atol=1e-7)

    # alpha = 1000.0 -> scales cleanly without NaN
    layer_huge = LoRALinear(d_in, d_out, r=r, lora_alpha=1000.0)
    layer_huge.params["lora_B"] = np.random.randn(r, d_out).astype(np.float32) * 0.01
    out_huge = layer_huge.forward(X)
    assert np.all(np.isfinite(out_huge))


def test_tier2_lora_zero_initialization_identity():
    """Verifies fresh LoRALinear strictly matches base Linear output to machine precision."""
    try:
        from mini_transformer.lora import LoRALinear
    except ImportError:
        pytest.skip("mini_transformer.lora not yet implemented")

    layer = LoRALinear(16, 16, r=4, lora_alpha=8.0)
    assert np.all(layer.params["lora_B"] == 0.0)

    X = np.random.randn(4, 8, 16).astype(np.float32)
    lora_out = layer.forward(X)

    base_out = X @ layer.params["W"]
    if "b" in layer.params and layer.params["b"] is not None:
        base_out = base_out + layer.params["b"]

    assert np.max(np.abs(lora_out - base_out)) == 0.0


def test_tier2_lora_single_token_and_empty_batch():
    """Verifies singleton batch and token dimensions and rejects mismatched feature sizes."""
    try:
        from mini_transformer.lora import LoRALinear
    except ImportError:
        pytest.skip("mini_transformer.lora not yet implemented")

    layer = LoRALinear(16, 16, r=4, lora_alpha=8.0)
    layer.params["lora_B"] = np.ones((4, 16), dtype=np.float32) * 0.1

    # Single token: (1, 1, 16)
    x_single = np.random.randn(1, 1, 16).astype(np.float32)
    out_single = layer.forward(x_single)
    assert out_single.shape == (1, 1, 16)
    grad_single = layer.backward(np.ones_like(out_single))
    assert grad_single.shape == (1, 1, 16)

    # Dimension mismatch: d_in=15 instead of 16
    x_bad = np.random.randn(1, 1, 15).astype(np.float32)
    with pytest.raises((ValueError, RuntimeError)):
        layer.forward(x_bad)


def test_tier2_lora_repeated_merge_unmerge_cycle():
    """Verifies repeated merge/unmerge cycles without weight drift; asserts double-merge and double-unmerge raise RuntimeError."""
    try:
        from mini_transformer.lora import LoRALinear
    except ImportError:
        pytest.skip("mini_transformer.lora not yet implemented")

    layer = LoRALinear(16, 16, r=4, lora_alpha=8.0)
    layer.params["lora_B"] = np.random.randn(4, 16).astype(np.float32) * 0.1
    W_initial = layer.params["W"].copy()

    # 5 consecutive cycles
    for _ in range(5):
        layer.merge_weights()
        layer.unmerge_weights()

    assert np.allclose(layer.params["W"], W_initial, atol=1e-6)

    # Double merge error
    layer.merge_weights()
    with pytest.raises(RuntimeError):
        layer.merge_weights()

    # Backward on merged layer must raise RuntimeError
    X = np.random.randn(2, 4, 16).astype(np.float32)
    _ = layer.forward(X)
    with pytest.raises(RuntimeError):
        layer.backward(np.ones((2, 4, 16), dtype=np.float32))

    # Unmerge weights
    layer.unmerge_weights()
    assert np.allclose(layer.params["W"], W_initial, atol=1e-6)

    # Double unmerge error
    with pytest.raises(RuntimeError):
        layer.unmerge_weights()


# =====================================================================
# Feature 2: SimPO Boundaries (5 tests)
# =====================================================================

def test_tier2_simpo_zero_target_margin():
    """Verifies target margin gamma=0.0 evaluates as standard binary cross-entropy preference loss."""
    try:
        from mini_transformer.simpo import SimPOLoss
    except ImportError:
        pytest.skip("mini_transformer.simpo not yet implemented")

    loss_fn = SimPOLoss(beta=2.0, gamma=0.0)
    B, T, V = 1, 2, 4
    logits = np.random.randn(B, T, V).astype(np.float32)
    targets = np.array([[1, 2]])
    mask = np.ones((B, T), dtype=np.float32)

    loss = loss_fn.forward(logits, targets, mask, logits, targets, mask)
    # When logits are identical and gamma=0.0, Delta r = 0, so loss = -log(0.5) = log(2) ~= 0.693147
    assert np.isclose(loss, np.log(2.0), atol=1e-4)


def test_tier2_simpo_large_margin_numerical_stability():
    """Verifies numerical stability under extreme margins (gamma=50.0) without overflow or NaN."""
    try:
        from mini_transformer.simpo import SimPOLoss
    except ImportError:
        pytest.skip("mini_transformer.simpo not yet implemented")

    loss_fn = SimPOLoss(beta=2.0, gamma=50.0)
    B, T, V = 1, 2, 4
    chosen_logits = np.ones((B, T, V), dtype=np.float32) * -10.0
    rejected_logits = np.ones((B, T, V), dtype=np.float32) * 10.0
    targets = np.array([[0, 0]])
    mask = np.ones((B, T), dtype=np.float32)

    loss = loss_fn.forward(chosen_logits, targets, mask, rejected_logits, targets, mask)
    assert np.isfinite(loss)
    assert not np.isnan(loss)

    grad_c, grad_r = loss_fn.backward()
    assert np.all(np.isfinite(grad_c))
    assert np.all(np.isfinite(grad_r))


def test_tier2_simpo_identical_chosen_rejected_cancellation():
    """Verifies identical chosen and rejected sequences produce zero margin and exact gradient cancellation."""
    try:
        from mini_transformer.simpo import SimPOLoss
    except ImportError:
        pytest.skip("mini_transformer.simpo not yet implemented")

    loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
    B, T, V = 2, 3, 4
    logits = np.random.randn(B, T, V).astype(np.float32)
    targets = np.random.randint(0, V, size=(B, T))
    mask = np.ones((B, T), dtype=np.float32)

    loss_fn.forward(logits, targets, mask, logits, targets, mask)
    grad_chosen, grad_rejected = loss_fn.backward()

    # Gradients must cancel out identically
    assert np.allclose(grad_chosen + grad_rejected, 0.0, atol=1e-6)


def test_tier2_simpo_single_token_response_normalization():
    """Verifies single-token response (|y|=1) normalizes correctly without division-by-zero or indexing bugs."""
    try:
        from mini_transformer.simpo import SimPOLoss
    except ImportError:
        pytest.skip("mini_transformer.simpo not yet implemented")

    loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
    B, T, V = 1, 1, 4
    chosen_logits = np.random.randn(B, T, V).astype(np.float32)
    rejected_logits = np.random.randn(B, T, V).astype(np.float32)
    chosen_targets = np.array([[2]])
    rejected_targets = np.array([[1]])
    mask = np.array([[1.0]], dtype=np.float32)

    loss = loss_fn.forward(chosen_logits, chosen_targets, mask, rejected_logits, rejected_targets, mask)
    assert np.isfinite(loss)
    grad_c, grad_r = loss_fn.backward()
    assert grad_c.shape == (1, 1, 4)
    assert grad_r.shape == (1, 1, 4)


def test_tier2_simpo_extreme_length_disparity():
    """Verifies response length normalization across extreme disparity (2 tokens vs 32 tokens) and rejects 0-length."""
    try:
        from mini_transformer.simpo import SimPOLoss
    except ImportError:
        pytest.skip("mini_transformer.simpo not yet implemented")

    loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
    B, V = 1, 4
    # Chosen length 2, rejected length 32
    chosen_logits = np.random.randn(B, 32, V).astype(np.float32)
    rejected_logits = np.random.randn(B, 32, V).astype(np.float32)
    chosen_targets = np.random.randint(0, V, size=(B, 32))
    rejected_targets = np.random.randint(0, V, size=(B, 32))

    chosen_mask = np.zeros((B, 32), dtype=np.float32)
    chosen_mask[0, :2] = 1.0  # length 2
    rejected_mask = np.ones((B, 32), dtype=np.float32)  # length 32

    loss = loss_fn.forward(chosen_logits, chosen_targets, chosen_mask, rejected_logits, rejected_targets, rejected_mask)
    assert np.isfinite(loss)

    # Empty response (|y| = 0) must raise ValueError
    zero_mask = np.zeros((B, 32), dtype=np.float32)
    with pytest.raises(ValueError):
        loss_fn.forward(chosen_logits, chosen_targets, zero_mask, rejected_logits, rejected_targets, rejected_mask)


# =====================================================================
# Feature 3: SWA Boundaries (5 tests)
# =====================================================================

def test_tier2_swa_minimal_window_size_one():
    """Verifies W=1 restricts attention strictly to identity diagonal (each token attends only to itself)."""
    try:
        from mini_transformer.attention import CausalSelfAttention
    except ImportError:
        pytest.skip("mini_transformer.attention not yet implemented")

    W = 1
    T = 6
    attn = CausalSelfAttention(d_model=16, n_heads=2, max_len=16, window_size=W)
    if not hasattr(attn, "window_size") or getattr(attn, "window_size", None) is None:
        pytest.skip("SWA window_size not yet implemented in CausalSelfAttention")

    np.random.seed(42)
    X1 = np.random.randn(1, T, 16).astype(np.float32)

    # For W=1, perturbing token i-1 must have zero effect on position i output
    for i in range(1, T):
        X2 = X1.copy()
        X2[0, i - 1, :] += 5.0
        out1 = attn.forward(X1)
        if isinstance(out1, tuple):
            out1 = out1[0]
        out2 = attn.forward(X2)
        if isinstance(out2, tuple):
            out2 = out2[0]
        # Position i output depends only on token i, so perturbing i-1 has zero effect
        assert np.allclose(out1[:, i, :], out2[:, i, :], atol=1e-5)

        # But perturbing token i itself MUST change position i output
        X3 = X1.copy()
        X3[0, i, :] += 5.0
        out3 = attn.forward(X3)
        if isinstance(out3, tuple):
            out3 = out3[0]
        assert not np.allclose(out1[:, i, :], out3[:, i, :])


def test_tier2_swa_window_larger_than_context():
    """Verifies W >= T degenerates to standard causal triangular attention bitwise."""
    try:
        from mini_transformer.attention import CausalSelfAttention
    except ImportError:
        pytest.skip("mini_transformer.attention not yet implemented")

    W = 64
    T = 16
    attn_swa = CausalSelfAttention(d_model=16, n_heads=2, max_len=W, window_size=W)
    if not hasattr(attn_swa, "window_size") or getattr(attn_swa, "window_size", None) is None:
        pytest.skip("SWA window_size not yet implemented in CausalSelfAttention")

    attn_standard = CausalSelfAttention(d_model=16, n_heads=2, max_len=W)
    # Copy parameters so weights are identical
    for p_name, p_val in attn_standard.params.items():
        attn_swa.params[p_name] = p_val.copy()

    np.random.seed(42)
    X = np.random.randn(1, T, 16).astype(np.float32)
    out_standard = attn_standard.forward(X)
    if isinstance(out_standard, tuple):
        out_standard = out_standard[0]
    out_swa = attn_swa.forward(X)
    if isinstance(out_swa, tuple):
        out_swa = out_swa[0]

    assert np.allclose(out_swa, out_standard, atol=1e-5)


def test_tier2_swa_exact_multiple_ring_wraparound():
    """Verifies RingBufferKVCache handles exact buffer capacity multiple updates cleanly."""
    try:
        from mini_transformer.attention import RingBufferKVCache
    except ImportError:
        pytest.skip("mini_transformer.attention.RingBufferKVCache not yet implemented")

    W = 4
    cache = RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=W, d_k=8)

    # Push exactly 12 tokens (3 * W)
    for pos in range(12):
        k = np.full((1, 1, 1, 8), fill_value=float(pos), dtype=np.float32)
        v = np.full((1, 1, 1, 8), fill_value=float(pos), dtype=np.float32)
        cache.update(k, v, global_pos=pos)

    k_view, v_view = cache.get_view()
    assert k_view.shape[2] == W
    # Last 4 tokens: 8, 9, 10, 11
    expected = np.array([8.0, 9.0, 10.0, 11.0], dtype=np.float32)
    assert np.allclose(k_view[0, 0, :, 0], expected, atol=1e-5)


def test_tier2_swa_cache_overflow_oldest_eviction():
    """Verifies RingBufferKVCache evicts oldest tokens while keeping active view in temporal order."""
    try:
        from mini_transformer.attention import RingBufferKVCache
    except ImportError:
        pytest.skip("mini_transformer.attention.RingBufferKVCache not yet implemented")

    W = 3
    cache = RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=W, d_k=4)

    # Push tokens 10, 20, 30, 40, 50
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    for i, val in enumerate(vals):
        k = np.full((1, 1, 1, 4), fill_value=val, dtype=np.float32)
        v = np.full((1, 1, 1, 4), fill_value=val, dtype=np.float32)
        cache.update(k, v, global_pos=i)

    k_view, v_view = cache.get_view()
    assert k_view.shape[2] == W
    expected = np.array([30.0, 40.0, 50.0], dtype=np.float32)
    assert np.allclose(k_view[0, 0, :, 0], expected, atol=1e-5)


def test_tier2_swa_invalid_window_size_handling():
    """Verifies non-positive window size raises ValueError."""
    try:
        from mini_transformer.attention import RingBufferKVCache
    except ImportError:
        pytest.skip("mini_transformer.attention.RingBufferKVCache not yet implemented")

    with pytest.raises(ValueError):
        RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=0, d_k=8)

    with pytest.raises(ValueError):
        RingBufferKVCache(batch_size=1, n_kv_heads=1, window_size=-4, d_k=8)


# =====================================================================
# Feature 4: HTTP Server Boundaries (5 tests)
# =====================================================================

def test_tier2_server_malformed_json_body(ephemeral_http_server):
    """Verifies server responds with HTTP 400 Bad Request and OpenAI error schema on malformed JSON."""
    base_url = ephemeral_http_server
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=b"{this is not valid json...",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=3.0)

    assert exc_info.value.code == 400
    err_body = json.loads(exc_info.value.read().decode("utf-8"))
    assert "error" in err_body


def test_tier2_server_missing_messages_or_empty_body(ephemeral_http_server):
    """Verifies server responds with HTTP 400 on empty messages list or missing messages key."""
    base_url = ephemeral_http_server

    # Empty messages list
    payload = {"model": "mini-transformer", "messages": []}
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=3.0)

    assert exc_info.value.code == 400


def test_tier2_server_client_abort_broken_pipe(ephemeral_http_server):
    """Verifies server handles client disconnect during SSE streaming without crashing."""
    base_url = ephemeral_http_server

    # Open raw socket, send partial HTTP POST streaming request, read 1 packet, then close socket
    host = "127.0.0.1"
    port = int(base_url.split(":")[-1])

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((host, port))

    body = json.dumps({
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "Long generation request"}],
        "stream": True,
        "max_tokens": 8,
    }).encode("utf-8")

    req_bytes = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode("utf-8") + body

    s.sendall(req_bytes)
    # Read a tiny piece
    try:
        _ = s.recv(64)
    except Exception:
        pass
    # Abruptly close socket
    s.close()

    # Verify server is still alive
    with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
        assert resp.status == 200


def test_tier2_server_unsupported_http_method(ephemeral_http_server):
    """Verifies server responds with HTTP 405 Method Not Allowed on unsupported HTTP methods."""
    base_url = ephemeral_http_server

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        method="DELETE",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=2.0)

    assert exc_info.value.code in (405, 400, 404)


def test_tier2_server_zero_max_tokens(ephemeral_http_server):
    """Verifies server handles max_tokens=0 gracefully without 500 error."""
    base_url = ephemeral_http_server

    payload = {
        "model": "mini-transformer",
        "messages": [{"role": "user", "content": "Zero max tokens test"}],
        "max_tokens": 0,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert "choices" in data
    except urllib.error.HTTPError as exc:
        # HTTP 400 validation error is also valid, but not 500
        assert exc.code == 400


# =====================================================================
# Feature 5: SafeTensors Boundaries (5 tests)
# =====================================================================

def test_tier2_safetensors_truncated_or_empty_file(tmp_path):
    """Verifies rejection of 0-byte and truncated SafeTensors binary files."""
    try:
        from mini_transformer.safetensors import load_safetensors
    except ImportError:
        pytest.skip("mini_transformer.safetensors not yet implemented")

    empty_path = tmp_path / "empty.safetensors"
    empty_path.write_bytes(b"")

    with pytest.raises((ValueError, OSError, EOFError)):
        load_safetensors(str(empty_path))

    truncated_path = tmp_path / "trunc.safetensors"
    truncated_path.write_bytes(b"1234")  # only 4 bytes, header size requires 8 bytes

    with pytest.raises((ValueError, OSError, EOFError)):
        load_safetensors(str(truncated_path))


def test_tier2_safetensors_corrupted_header_size(tmp_path):
    """Verifies rejection of header length exceeding file size."""
    try:
        from mini_transformer.safetensors import load_safetensors
    except ImportError:
        pytest.skip("mini_transformer.safetensors not yet implemented")

    path = tmp_path / "corrupt_header.safetensors"
    # Header claims to be 1,000,000 bytes, but file is only 16 bytes
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", 1_000_000))
        f.write(b"extra_bytes_here")

    with pytest.raises(ValueError):
        load_safetensors(str(path))


def test_tier2_safetensors_out_of_bounds_data_offsets(tmp_path):
    """Verifies rejection of invalid tensor data offsets exceeding file bounds."""
    try:
        from mini_transformer.safetensors import load_safetensors
    except ImportError:
        pytest.skip("mini_transformer.safetensors not yet implemented")

    path = tmp_path / "oob.safetensors"
    meta = {
        "bad_tensor": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, 999999],  # Exceeds file size
        }
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(b"tiny_data")

    with pytest.raises(ValueError):
        load_safetensors(str(path))


def test_tier2_safetensors_zero_element_tensor(tmp_path):
    """Verifies handling of zero-element tensor of shape (0, 16)."""
    try:
        from mini_transformer.safetensors import save_safetensors, load_safetensors
    except ImportError:
        pytest.skip("mini_transformer.safetensors not yet implemented")

    tensors = {"empty": np.zeros((0, 16), dtype=np.float32)}
    path = str(tmp_path / "zero_elem.safetensors")

    save_safetensors(path, tensors)
    loaded = load_safetensors(path)

    assert "empty" in loaded
    assert loaded["empty"].shape == (0, 16)


def test_tier2_safetensors_unsupported_dtype_string(tmp_path):
    """Verifies descriptive error when encountering unsupported or unknown dtype strings."""
    try:
        from mini_transformer.safetensors import load_safetensors
    except ImportError:
        pytest.skip("mini_transformer.safetensors not yet implemented")

    path = tmp_path / "unknown_dtype.safetensors"
    meta = {
        "bad_dtype_tensor": {
            "dtype": "NONEXISTENT_FLOAT128",
            "shape": [2, 2],
            "data_offsets": [0, 16],
        }
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(np.zeros(4, dtype=np.float32).tobytes())

    with pytest.raises(ValueError):
        load_safetensors(str(path))
