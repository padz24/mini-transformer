"""
Tier 2 Boundary & Corner Cases: Features 1-5 (ChatML & SFT).

Covers edge cases, extreme inputs, and error handling for:
- Feature 1: ChatML Special Tokens (empty strings, idempotency, prefix collisions, save/load, unk interaction)
- Feature 2: Special Token Regex Splitting (regex metachars, catastrophic backtracking, malformed tokens, whitespace preservation)
- Feature 3: ChatML Formatting Helper (empty message list, invalid roles, missing keys, empty content, whitespace)
- Feature 4: SFT Loss Masking (all-zero mask, single active token, bool dtype, shape mismatches, gradcheck)
- Feature 5: SFT Instruction Tuning Demo Loop (variable padding, truncation, zero-assistant dialogues, convergence, scheduler)

Total tests: 29 tests (>= 5 per feature).
Pure NumPy only.
"""

import inspect
import json
import os
import re
import tempfile
import numpy as np
import pytest


# ============================================================================
# Helpers & Fixtures
# ============================================================================

def _get_tokenizer():
    """Helper to instantiate BPETokenizer with special tokens if supported."""
    from mini_transformer.tokenizer import BPETokenizer

    vocab_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "data", "vocab_bpe.json"
    )
    if os.path.exists(vocab_path):
        tok = BPETokenizer.load(vocab_path)
    else:
        tok = BPETokenizer()
    if hasattr(tok, "add_special_tokens"):
        tok.add_special_tokens(
            ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]
        )
    return tok


# ============================================================================
# Feature 1: ChatML Special Tokens (BPETokenizer)
# ============================================================================

def test_special_tokens_empty_string_encode_decode():
    """Boundary: Encoding empty string with special tokens allowed returns empty array; decoding empty array returns empty string."""
    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    encoded = tok.encode("", allowed_special="all")
    assert isinstance(encoded, np.ndarray), "Encoded output should be a numpy ndarray"
    assert len(encoded) == 0, f"Expected 0 tokens for empty string, got {len(encoded)}"

    decoded = tok.decode(np.array([], dtype=int))
    assert decoded == "", f"Expected empty string from empty array decoding, got '{decoded}'"


def test_special_tokens_idempotent_registration():
    """Boundary: Calling add_special_tokens multiple times with duplicate tokens is idempotent and preserves IDs."""
    from mini_transformer.tokenizer import BPETokenizer

    tok = BPETokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    tokens = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]
    tok.add_special_tokens(tokens)
    initial_ids = [tok.special_tokens[t] for t in tokens]

    # Re-register identical tokens
    tok.add_special_tokens(tokens)
    second_ids = [tok.special_tokens[t] for t in tokens]
    assert initial_ids == second_ids, "Special token IDs must remain invariant upon re-registration"

    # Re-register with partial overlap and subset
    tok.add_special_tokens(["<|user|>", "<|system|>"])
    third_ids = [tok.special_tokens[t] for t in tokens]
    assert initial_ids == third_ids, "Partial re-registration must not alter existing token IDs"


def test_special_tokens_substring_prefix_collision():
    """Boundary: Substrings and partial prefixes of special tokens must NOT trigger special token IDs."""
    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    special_ids = {tok.special_tokens[t] for t in ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]}

    deceptive_strings = [
        "user",
        "system",
        "assistant",
        "endoftext",
        "<|user",
        "user|>",
        "<|assistant",
        "<|endoftext",
    ]

    for s in deceptive_strings:
        enc = tok.encode(s, allowed_special="all")
        assert not any(token_id in special_ids for token_id in enc), (
            f"Plain substring '{s}' incorrectly encoded to a special token ID in {enc}"
        )


def test_special_tokens_allowed_special_none_or_set():
    """Boundary: allowed_special parameter controls whether special tokens are parsed atomically or treated as ordinary text."""
    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    user_token = "<|user|>"
    user_id = tok.special_tokens[user_token]

    # Allowed: should encode to single special token ID
    enc_all = tok.encode(user_token, allowed_special="all")
    assert len(enc_all) == 1 and enc_all[0] == user_id

    # Disallowed / plain: either raises ValueError or encodes without special token ID
    sig = inspect.signature(tok.encode)
    if "allowed_special" in sig.parameters:
        try:
            enc_none = tok.encode(user_token, allowed_special=set())
            assert user_id not in enc_none, "Special token was recognized despite allowed_special=set()"
        except ValueError:
            pass


def test_special_tokens_persistence_save_load():
    """Boundary: Saving and loading tokenizer preserves special tokens, their exact IDs, and inverse vocab."""
    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    special_tokens = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]
    expected_ids = {t: tok.special_tokens[t] for t in special_tokens}

    # Test dictionary serialization roundtrip
    if hasattr(tok, "to_dict") and hasattr(tok, "from_dict"):
        d = tok.to_dict()
        loaded_tok = tok.from_dict(d)
        for t, expected_id in expected_ids.items():
            assert t in loaded_tok.special_tokens, f"Special token {t} missing from loaded special_tokens"
            assert loaded_tok.special_tokens[t] == expected_id, f"Token ID mismatch for {t}"
            assert loaded_tok.decode([expected_id]) == t

    # Test file serialization roundtrip
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        tok.save(tmp_path)
        from mini_transformer.tokenizer import BPETokenizer
        loaded_tok = BPETokenizer.load(tmp_path)
        for t, expected_id in expected_ids.items():
            assert t in loaded_tok.special_tokens, f"Special token {t} missing from loaded special_tokens"
            assert loaded_tok.special_tokens[t] == expected_id, f"Token ID mismatch for {t}"
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_special_tokens_unicode_adjacent_boundaries():
    """Boundary: Special tokens directly adjacent to text decode cleanly without corrupting the special tokens."""
    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    # In-vocab dialogue text
    text_in_vocab = "<|system|>\nFair Verona.<|endoftext|>\n<|user|>\nSpeak more.<|assistant|>\nRomeo!"
    enc_in = tok.encode(text_in_vocab, allowed_special="all")
    dec_in = tok.decode(enc_in)
    assert dec_in == text_in_vocab, f"In-vocab roundtrip failed: expected '{text_in_vocab}', got '{dec_in}'"

    # Adjacent text containing unknown characters: special tokens must remain intact
    text_with_unk = "<|system|>：你好！<|endoftext|>"
    enc_unk = tok.encode(text_with_unk, allowed_special="all")
    dec_unk = tok.decode(enc_unk)
    assert dec_unk.startswith("<|system|>")
    assert dec_unk.endswith("<|endoftext|>")


# ============================================================================
# Feature 2: Special Token Regex Splitting
# ============================================================================

def test_regex_metacharacters_in_surrounding_text():
    """Boundary: Text containing regex metacharacters adjacent to special tokens does not cause regex errors or mis-splitting."""
    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    # String with regex metacharacters: ? . , : ! -
    safe_punct_text = "Regex test: (.*+?^${}|[]) <|user|> \\d+\\s* <|assistant|> [a-z]? <|endoftext|>"
    try:
        enc = tok.encode(safe_punct_text, allowed_special="all")
        assert len(enc) > 0
        # Ensure special tokens are present in the encoded array
        special_ids = {tok.special_tokens[t] for t in ["<|user|>", "<|assistant|>", "<|endoftext|>"]}
        assert any(t in special_ids for t in enc)
    except re.error as e:
        pytest.fail(f"Regex error triggered on text with metacharacters: {e}")


def test_regex_catastrophic_backtracking_boundary():
    """Boundary: String with 100 consecutive special tokens splits without catastrophic regex backtracking (< 0.2s)."""
    import time

    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    repeats = 100
    token_str = "<|endoftext|>" * repeats

    start = time.perf_counter()
    enc = tok.encode(token_str, allowed_special="all")
    elapsed = time.perf_counter() - start

    assert elapsed < 0.20, f"Regex splitting took too long ({elapsed:.3f}s), possible catastrophic backtracking"
    assert len(enc) == repeats, f"Expected {repeats} tokens, got {len(enc)}"
    assert all(t == tok.special_tokens["<|endoftext|>"] for t in enc)


def test_regex_malformed_bracketed_tokens():
    """Boundary: Malformed bracketed strings do not falsely trigger special tokens."""
    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    user_id = tok.special_tokens["<|user|>"]
    assistant_id = tok.special_tokens["<|assistant|>"]

    # Incomplete brackets should not match atomic special tokens
    enc_partial_1 = tok.encode("<|user", allowed_special="all")
    assert user_id not in enc_partial_1

    enc_partial_2 = tok.encode("user|>", allowed_special="all")
    assert user_id not in enc_partial_2

    enc_partial_3 = tok.encode("<|nonexistent_token|>", allowed_special="all")
    assert user_id not in enc_partial_3 and assistant_id not in enc_partial_3


def test_regex_whitespace_preservation_boundary():
    """Boundary: Special tokens surrounded by diverse whitespaces (spaces, newlines) decode with exact whitespace fidelity."""
    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    text = "\n   \n<|system|>\nSystem prompt.\n<|endoftext|>\n<|user|>\nHello?\n<|assistant|>\n\nHi!"
    enc = tok.encode(text, allowed_special="all")
    dec = tok.decode(enc)
    assert dec == text, f"Whitespace fidelity lost:\nExpected:\n{repr(text)}\nGot:\n{repr(dec)}"


def test_regex_special_token_at_boundaries():
    """Boundary: Special token isolated at index 0, end of string, or occupying the entire string."""
    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    # Only the special token
    enc = tok.encode("<|system|>", allowed_special="all")
    assert len(enc) == 1 and enc[0] == tok.special_tokens["<|system|>"]
    assert tok.decode(enc) == "<|system|>"

    # Special token at start
    enc_start = tok.encode("<|user|>Hello", allowed_special="all")
    assert enc_start[0] == tok.special_tokens["<|user|>"]
    assert tok.decode(enc_start) == "<|user|>Hello"

    # Special token at end
    enc_end = tok.encode("Hello<|endoftext|>", allowed_special="all")
    assert enc_end[-1] == tok.special_tokens["<|endoftext|>"]
    assert tok.decode(enc_end) == "Hello<|endoftext|>"


# ============================================================================
# Feature 3: ChatML Formatting Helper (format_chatml)
# ============================================================================

def test_format_chatml_empty_message_list():
    """Boundary: format_chatml with empty message list returns an empty string."""
    try:
        from mini_transformer.sft import format_chatml
    except ImportError:
        pytest.skip("mini_transformer.sft not yet implemented")

    result = format_chatml([])
    assert result == "", f"Expected empty string for empty list, got '{result}'"


def test_format_chatml_invalid_role_raises_value_error():
    """Boundary: format_chatml with an unrecognized role raises ValueError."""
    try:
        from mini_transformer.sft import format_chatml
    except ImportError:
        pytest.skip("mini_transformer.sft not yet implemented")

    invalid_messages = [{"role": "administrator", "content": "Hello"}]
    with pytest.raises(ValueError):
        format_chatml(invalid_messages)

    empty_role = [{"role": "", "content": "Hello"}]
    with pytest.raises(ValueError):
        format_chatml(empty_role)


def test_format_chatml_missing_role_key_raises_key_error():
    """Boundary: format_chatml with dictionary missing 'role' raises KeyError or ValueError."""
    try:
        from mini_transformer.sft import format_chatml
    except ImportError:
        pytest.skip("mini_transformer.sft not yet implemented")

    with pytest.raises((KeyError, ValueError)):
        format_chatml([{"content": "Missing role key"}])


def test_format_chatml_missing_content_key_raises_key_error():
    """Boundary: format_chatml with dictionary missing 'content' raises KeyError or ValueError."""
    try:
        from mini_transformer.sft import format_chatml
    except ImportError:
        pytest.skip("mini_transformer.sft not yet implemented")

    with pytest.raises((KeyError, ValueError)):
        format_chatml([{"role": "user"}])


def test_format_chatml_empty_content_string():
    """Boundary: format_chatml with content='' formats cleanly without throwing."""
    try:
        from mini_transformer.sft import format_chatml
    except ImportError:
        pytest.skip("mini_transformer.sft not yet implemented")

    messages = [{"role": "user", "content": ""}]
    formatted = format_chatml(messages)
    assert "<|user|>" in formatted
    assert "<|endoftext|>" in formatted


def test_format_chatml_embedded_special_tokens_in_content():
    """Boundary: format_chatml handles message content that includes special token strings."""
    try:
        from mini_transformer.sft import format_chatml
    except ImportError:
        pytest.skip("mini_transformer.sft not yet implemented")

    messages = [
        {"role": "user", "content": "Can you explain what <|assistant|> does?"},
        {"role": "assistant", "content": "The token <|assistant|> separates roles."},
    ]
    formatted = format_chatml(messages)
    assert "Can you explain what <|assistant|> does?" in formatted
    assert "The token <|assistant|> separates roles." in formatted


def test_format_chatml_whitespace_content():
    """Boundary: format_chatml preserves user content containing only whitespace."""
    try:
        from mini_transformer.sft import format_chatml
    except ImportError:
        pytest.skip("mini_transformer.sft not yet implemented")

    ws_content = "   \n\t  "
    messages = [{"role": "user", "content": ws_content}]
    formatted = format_chatml(messages)
    assert ws_content in formatted


# ============================================================================
# Feature 4: SFT Loss Masking (CrossEntropyLoss)
# ============================================================================

def test_loss_mask_all_zeros_returns_zero():
    """Boundary: When mask is all zeros, loss returns 0.0 and backward grad is all zeros without ZeroDivisionError."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    sig = inspect.signature(loss_fn.forward)
    if "mask" not in sig.parameters:
        pytest.skip("CrossEntropyLoss mask not yet implemented")

    B, T, V = 2, 4, 8
    logits = np.random.randn(B, T, V).astype(np.float32)
    targets = np.random.randint(0, V, size=(B, T))
    mask = np.zeros((B, T), dtype=np.float32)

    loss = loss_fn.forward(logits, targets, mask=mask)
    assert loss == 0.0 or np.isclose(loss, 0.0), f"Expected loss 0.0 for all-zero mask, got {loss}"

    grad = loss_fn.backward()
    assert grad.shape == logits.shape, f"Grad shape {grad.shape} mismatch with logits {logits.shape}"
    assert np.all(grad == 0.0), "Grad with all-zero mask must be strictly 0.0 everywhere"
    assert not np.any(np.isnan(grad)), "Grad contains NaN"


def test_loss_mask_single_active_token():
    """Boundary: With a single active token in a large sequence, loss normalizes by 1.0 and gradient is non-zero only at that token."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    sig = inspect.signature(loss_fn.forward)
    if "mask" not in sig.parameters:
        pytest.skip("CrossEntropyLoss mask not yet implemented")

    B, T, V = 1, 10, 4
    logits = np.random.randn(B, T, V).astype(np.float32)
    targets = np.random.randint(0, V, size=(B, T))
    mask = np.zeros((B, T), dtype=np.float32)

    active_idx = 7
    mask[0, active_idx] = 1.0

    loss = loss_fn.forward(logits, targets, mask=mask)

    # Compute expected loss manually for the active token
    active_logits = logits[0, active_idx]
    max_l = np.max(active_logits)
    probs = np.exp(active_logits - max_l) / np.sum(np.exp(active_logits - max_l))
    expected_loss = -np.log(probs[targets[0, active_idx]])

    assert np.isclose(loss, expected_loss, atol=1e-5), f"Expected loss {expected_loss}, got {loss}"

    grad = loss_fn.backward()
    # At all indices != active_idx, grad must be strictly zero
    assert np.all(grad[0, :active_idx] == 0.0)
    assert np.all(grad[0, active_idx + 1 :] == 0.0)
    # At active_idx, grad must be non-zero
    assert np.any(grad[0, active_idx] != 0.0)


def test_loss_mask_boolean_dtype():
    """Boundary: Passing mask as boolean ndarray produces identical loss and gradient as float mask."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn_float = CrossEntropyLoss()
    loss_fn_bool = CrossEntropyLoss()
    sig = inspect.signature(loss_fn_float.forward)
    if "mask" not in sig.parameters:
        pytest.skip("CrossEntropyLoss mask not yet implemented")

    B, T, V = 2, 6, 8
    logits = np.random.randn(B, T, V).astype(np.float32)
    targets = np.random.randint(0, V, size=(B, T))

    mask_bool = np.random.rand(B, T) > 0.5
    mask_float = mask_bool.astype(np.float32)

    loss_f = loss_fn_float.forward(logits, targets, mask=mask_float)
    grad_f = loss_fn_float.backward()

    loss_b = loss_fn_bool.forward(logits, targets, mask=mask_bool)
    grad_b = loss_fn_bool.backward()

    assert np.isclose(loss_f, loss_b, atol=1e-6), f"Bool mask loss {loss_b} != float mask loss {loss_f}"
    assert np.allclose(grad_f, grad_b, atol=1e-6), "Bool mask grad != float mask grad"


def test_loss_mask_shape_mismatch_raises_error():
    """Boundary: Passing mask with mismatched shape raises ValueError or AssertionError."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    sig = inspect.signature(loss_fn.forward)
    if "mask" not in sig.parameters:
        pytest.skip("CrossEntropyLoss mask not yet implemented")

    B, T, V = 2, 4, 8
    logits = np.random.randn(B, T, V).astype(np.float32)
    targets = np.random.randint(0, V, size=(B, T))

    # Mismatched sequence length
    bad_mask = np.ones((B, T + 2), dtype=np.float32)
    with pytest.raises((ValueError, AssertionError)):
        loss_fn.forward(logits, targets, mask=bad_mask)


def test_loss_mask_2d_and_3d_logits():
    """Boundary: CrossEntropyLoss handles both 3D logits (B, T, V) with (B, T) mask and 2D logits (N, V) with (N,) mask."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    sig = inspect.signature(loss_fn.forward)
    if "mask" not in sig.parameters:
        pytest.skip("CrossEntropyLoss mask not yet implemented")

    # 3D
    B, T, V = 2, 3, 5
    logits_3d = np.random.randn(B, T, V).astype(np.float32)
    targets_2d = np.random.randint(0, V, size=(B, T))
    mask_2d = np.ones((B, T), dtype=np.float32)
    l_3d = loss_fn.forward(logits_3d, targets_2d, mask=mask_2d)
    g_3d = loss_fn.backward()
    assert g_3d.shape == (B, T, V)

    # 2D (flattened)
    N = B * T
    logits_2d = logits_3d.reshape(N, V)
    targets_1d = targets_2d.reshape(N)
    mask_1d = mask_2d.reshape(N)
    l_2d = loss_fn.forward(logits_2d, targets_1d, mask=mask_1d)
    g_2d = loss_fn.backward()
    assert np.isclose(l_3d, l_2d, atol=1e-5)
    assert np.allclose(g_3d.reshape(N, V), g_2d, atol=1e-5)


def test_loss_mask_finite_difference_gradcheck():
    """Boundary: Finite-difference numerical gradient check matches analytical masked gradient within 1e-4."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    sig = inspect.signature(loss_fn.forward)
    if "mask" not in sig.parameters:
        pytest.skip("CrossEntropyLoss mask not yet implemented")

    B, T, V = 1, 3, 4
    logits = np.random.randn(B, T, V).astype(np.float64)
    targets = np.random.randint(0, V, size=(B, T))
    mask = np.array([[1.0, 0.0, 1.0]], dtype=np.float64)

    loss_fn.forward(logits, targets, mask=mask)
    analytical_grad = loss_fn.backward()

    eps = 1e-5
    num_grad = np.zeros_like(logits)
    for b in range(B):
        for t in range(T):
            for v in range(V):
                l_plus = logits.copy()
                l_minus = logits.copy()
                l_plus[b, t, v] += eps
                l_minus[b, t, v] -= eps

                loss_plus = CrossEntropyLoss().forward(l_plus, targets, mask=mask)
                loss_minus = CrossEntropyLoss().forward(l_minus, targets, mask=mask)
                num_grad[b, t, v] = (loss_plus - loss_minus) / (2.0 * eps)

    diff = np.max(np.abs(analytical_grad - num_grad))
    assert diff < 1e-4, f"Analytical vs numerical gradient mismatch: max diff {diff}"


# ============================================================================
# Feature 5: SFT Instruction Tuning Demo Loop
# ============================================================================

def test_sft_dataset_variable_length_padding_mask():
    """Boundary: SFT dataset builder pads dialogues of different lengths with mask=0 on padding."""
    try:
        from mini_transformer.sft import create_sft_dataset
    except ImportError:
        pytest.skip("mini_transformer.sft not yet implemented")

    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    dialogues = [
        [
            {"role": "user", "content": "Short"},
            {"role": "assistant", "content": "Hi"},
        ],
        [
            {"role": "user", "content": "A much longer query asking for information"},
            {"role": "assistant", "content": "Here is an extensive and detailed explanation."},
        ],
    ]

    X, Y, mask = create_sft_dataset(dialogues, tok, max_length=64)

    assert X.shape[0] == 2
    assert mask.shape == X.shape
    assert mask[0, -1] == 0.0, "Padded position should have mask 0.0"


def test_sft_sequence_longer_than_block_size_truncated():
    """Boundary: Dialogues exceeding max_length are truncated safely without shape mismatch or error."""
    try:
        from mini_transformer.sft import create_sft_dataset
    except ImportError:
        pytest.skip("mini_transformer.sft not yet implemented")

    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    long_dialogue = [
        {"role": "user", "content": "Word " * 200},
        {"role": "assistant", "content": "Reply " * 200},
    ]

    max_len = 32
    X, Y, mask = create_sft_dataset([long_dialogue], tok, max_length=max_len)

    assert X.shape[1] == max_len, f"Expected sequence length {max_len}, got {X.shape[1]}"
    assert mask.shape[1] == max_len


def test_sft_batch_with_zero_assistant_tokens():
    """Boundary: Dialogue with no assistant tokens produces an all-zero loss mask without error."""
    try:
        from mini_transformer.sft import create_sft_dataset
    except ImportError:
        pytest.skip("mini_transformer.sft not yet implemented")

    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    prompt_only_dialogue = [{"role": "user", "content": "Just a question?"}]
    X, Y, mask = create_sft_dataset([prompt_only_dialogue], tok, max_length=16)

    assert np.all(mask == 0.0), f"Expected all-zero mask when assistant tokens are absent, got sum={np.sum(mask)}"


def test_sft_overfitting_single_dialogue_convergence():
    """Boundary: Running SFT training steps on a single dialogue consistently reduces masked loss."""
    try:
        from mini_transformer.sft import train_sft
    except ImportError:
        pytest.skip("mini_transformer.sft not yet implemented")

    from mini_transformer.model import MiniTransformer

    tok = _get_tokenizer()
    if not hasattr(tok, "add_special_tokens"):
        pytest.skip("BPETokenizer.add_special_tokens not yet implemented")

    model = MiniTransformer(vocab_size=tok.vocab_size, d_model=16, n_heads=2, n_layers=1, max_len=32)

    dialogue = [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Greetings friend!"},
    ]

    res = train_sft(model, tok, [dialogue], num_steps=6, lr=0.01)
    assert res["loss_decreased"], f"Loss did not decrease: initial {res['initial_loss']}, final {res['final_loss']}"


def test_sft_step_with_cosine_scheduler():
    """Boundary: SFT training step integrates with optimizer and CosineAnnealingWarmupLR without negative or NaN learning rates."""
    from mini_transformer.loss import CrossEntropyLoss
    from mini_transformer.model import MiniTransformer
    from mini_transformer.optimizer import Adam, CosineAnnealingWarmupLR

    model = MiniTransformer(vocab_size=32, d_model=16, n_heads=2, n_layers=1, max_len=16)
    optimizer = Adam(model.get_all_params_and_grads(), lr=0.01)
    scheduler = CosineAnnealingWarmupLR(optimizer, total_steps=10, warmup_steps=2, min_lr=1e-5)

    loss_fn = CrossEntropyLoss()
    X = np.random.randint(0, 32, size=(1, 8))
    Y = np.random.randint(0, 32, size=(1, 8))
    mask = np.array([[0, 0, 1, 1, 1, 1, 0, 0]], dtype=np.float32)

    for step in range(5):
        logits = model.forward(X)
        loss = loss_fn.forward(logits, Y, mask=mask)
        grad = loss_fn.backward()
        model.zero_grad()
        model.backward(grad)
        optimizer.step()
        scheduler.step()
        assert optimizer.lr > 0.0, f"Learning rate should be positive, got {optimizer.lr}"
        assert not np.isnan(loss), "Loss became NaN"
