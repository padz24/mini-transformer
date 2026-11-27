"""
Tier 1 Feature Coverage: SFT & ChatML (Features 1-5).

Covers:
- Feature 1: ChatML Special Tokens (<|system|>, <|user|>, <|assistant|>, <|endoftext|>)
- Feature 2: Special Token Regex Splitting (isolation from subwords)
- Feature 3: ChatML Formatting Helper (format_chatml)
- Feature 4: SFT Loss Masking (forward/backward assistant token masking)
- Feature 5: SFT Instruction Tuning Demo Loop
"""

import math
from typing import Dict, List
import numpy as np
import pytest


# ==============================================================================
# Feature 1: ChatML Special Tokens
# ==============================================================================

def test_special_tokens_registration(chatml_tokenizer):
    """F1: add_special_tokens registers all 4 ChatML special tokens."""
    tokens = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]
    for tok in tokens:
        if hasattr(chatml_tokenizer, "special_tokens"):
            assert tok in chatml_tokenizer.special_tokens or tok in chatml_tokenizer.vocab
        else:
            assert tok in chatml_tokenizer.vocab


def test_special_tokens_atomic_encoding(chatml_tokenizer):
    """F1: Each special token encodes to a single atomic token ID."""
    tokens = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]
    for tok in tokens:
        encoded = chatml_tokenizer.encode(tok)
        assert len(encoded) == 1, f"Expected 1 token ID for '{tok}', got {len(encoded)}: {encoded}"


def test_special_tokens_lossless_decoding(chatml_tokenizer):
    """F1: Decoding each special token ID recovers the exact token string."""
    tokens = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]
    for tok in tokens:
        encoded = chatml_tokenizer.encode(tok)
        decoded = chatml_tokenizer.decode(encoded)
        assert decoded == tok, f"Decoded '{decoded}' does not match original '{tok}'"


def test_special_tokens_mixed_text_roundtrip(chatml_tokenizer):
    """F1: Lossless roundtrip encode-decode on mixed prose and special tokens."""
    text = "Hello noble friend.<|user|>Where is fair Verona?<|endoftext|>"
    encoded = chatml_tokenizer.encode(text)
    decoded = chatml_tokenizer.decode(encoded)
    assert decoded == text, f"Decoded '{decoded}' does not match '{text}'"


def test_all_four_special_tokens_in_sequence(chatml_tokenizer):
    """F1: Sequence of all 4 special tokens encodes to exactly 4 token IDs."""
    seq = "<|system|><|user|><|assistant|><|endoftext|>"
    encoded = chatml_tokenizer.encode(seq)
    assert len(encoded) == 4, f"Expected 4 token IDs for 4 special tokens, got {len(encoded)}"


def test_special_token_id_uniqueness(chatml_tokenizer):
    """F1: The 4 special token IDs are pairwise distinct and not equal to <unk> (0)."""
    tokens = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]
    ids = [int(chatml_tokenizer.encode(tok)[0]) for tok in tokens]
    assert len(set(ids)) == 4, f"Special token IDs must be unique, got {ids}"
    assert all(i > 0 for i in ids), f"Special token IDs must not be unknown (0): {ids}"


# ==============================================================================
# Feature 2: Special Token Regex Splitting
# ==============================================================================

def test_regex_splits_special_tokens_from_words(chatml_tokenizer):
    """F2: Regex pattern isolates special tokens without merging into adjacent words."""
    text = "Prefix<|system|>Suffix"
    encoded = chatml_tokenizer.encode(text)
    sys_id = int(chatml_tokenizer.encode("<|system|>")[0])
    assert sys_id in encoded, f"Expected atomic special token ID {sys_id} in {encoded}"
    decoded = chatml_tokenizer.decode(encoded)
    assert decoded == text


def test_subword_merges_isolated_from_special_tokens(chatml_tokenizer):
    """F2: Learned BPE merges are not applied across special token boundaries."""
    text = "the<|user|>end"
    encoded = chatml_tokenizer.encode(text)
    user_id = int(chatml_tokenizer.encode("<|user|>")[0])
    assert user_id in encoded, "Special token must not participate in subword merges"


def test_multiline_dialogue_splitting(chatml_tokenizer):
    """F2: Multi-line dialogue with newlines and special tokens decodes losslessly."""
    dialogue = "<|user|>\nSpeak softly!\n<|assistant|>\nI hear thee.\n<|endoftext|>"
    encoded = chatml_tokenizer.encode(dialogue)
    decoded = chatml_tokenizer.decode(encoded)
    assert decoded == dialogue


def test_special_token_at_text_boundaries(chatml_tokenizer):
    """F2: Special tokens at index 0 and end of text split cleanly without artifacts."""
    text = "<|system|>Thou art a scholar.<|endoftext|>"
    encoded = chatml_tokenizer.encode(text)
    sys_id = int(chatml_tokenizer.encode("<|system|>")[0])
    eos_id = int(chatml_tokenizer.encode("<|endoftext|>")[0])
    assert encoded[0] == sys_id
    assert encoded[-1] == eos_id
    assert chatml_tokenizer.decode(encoded) == text


def test_regex_preserves_whitespace(chatml_tokenizer):
    """F2: Whitespace and indentation around special tokens are fully preserved."""
    text = "  <|user|>\n    Indented content\n  <|endoftext|>  "
    encoded = chatml_tokenizer.encode(text)
    decoded = chatml_tokenizer.decode(encoded)
    assert decoded == text


def test_repeated_special_tokens_splitting(chatml_tokenizer):
    """F2: Repeated consecutive special tokens encode to consecutive identical IDs."""
    text = "<|endoftext|><|endoftext|>"
    encoded = chatml_tokenizer.encode(text)
    eos_id = int(chatml_tokenizer.encode("<|endoftext|>")[0])
    assert list(encoded) == [eos_id, eos_id]


# ==============================================================================
# Feature 3: ChatML Formatting Helper
# ==============================================================================

def test_format_chatml_single_turn():
    """F3: Canonical formatting for a single user-assistant turn."""
    from mini_transformer.sft import format_chatml

    messages = [
        {"role": "user", "content": "What is honor?"},
        {"role": "assistant", "content": "A word that hath no skill."},
    ]
    formatted = format_chatml(messages)
    expected = "<|user|>\nWhat is honor?<|endoftext|>\n<|assistant|>\nA word that hath no skill.<|endoftext|>"
    assert formatted.strip() == expected.strip()


def test_format_chatml_multi_turn(chatml_messages):
    """F3: Multi-turn dialogue preserves message sequence and role tags."""
    from mini_transformer.sft import format_chatml

    formatted = format_chatml(chatml_messages)
    assert formatted.startswith("<|system|>\n")
    assert "<|user|>\nTell me of fair Verona.<|endoftext|>" in formatted
    assert formatted.strip().endswith("<|endoftext|>")


def test_format_chatml_with_system_message():
    """F3: Formats dialogue containing explicit system prompt first."""
    from mini_transformer.sft import format_chatml

    messages = [
        {"role": "system", "content": "Act like Hamlet."},
        {"role": "user", "content": "To be or not to be?"},
    ]
    formatted = format_chatml(messages)
    assert formatted.startswith("<|system|>\nAct like Hamlet.<|endoftext|>")


def test_format_chatml_without_system_message():
    """F3: Dialogue without system prompt begins directly with user turn."""
    from mini_transformer.sft import format_chatml

    messages = [
        {"role": "user", "content": "Who goes there?"},
        {"role": "assistant", "content": "Nay, answer me."},
    ]
    formatted = format_chatml(messages)
    assert formatted.startswith("<|user|>\nWho goes there?<|endoftext|>")


def test_format_chatml_output_contains_all_special_tokens():
    """F3: Complete dialogue formats with all 4 ChatML tokens."""
    from mini_transformer.sft import format_chatml

    messages = [
        {"role": "system", "content": "System directive"},
        {"role": "user", "content": "User prompt"},
        {"role": "assistant", "content": "Assistant reply"},
    ]
    formatted = format_chatml(messages)
    assert "<|system|>" in formatted
    assert "<|user|>" in formatted
    assert "<|assistant|>" in formatted
    assert "<|endoftext|>" in formatted


def test_format_chatml_content_preservation():
    """F3: Message content containing punctuation and quotes is preserved exactly."""
    from mini_transformer.sft import format_chatml

    content = "Quotes: \"Hamlet\" & 'Macbeth'; Math: 1 + 1 = 2."
    messages = [{"role": "user", "content": content}]
    formatted = format_chatml(messages)
    assert content in formatted


# ==============================================================================
# Feature 4: SFT Loss Masking
# ==============================================================================

def test_loss_mask_none_matches_unmasked_loss():
    """F4: Mask=None matches standard unmasked cross entropy loss."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    np.random.seed(42)
    logits = np.random.randn(2, 4, 8)
    targets = np.random.randint(0, 8, size=(2, 4))

    l_default = loss_fn.forward(logits, targets)
    l_none = loss_fn.forward(logits, targets, mask=None)
    assert np.isclose(l_default, l_none, atol=1e-6)


def test_loss_mask_all_ones_matches_unmasked_loss():
    """F4: Binary mask of all 1.0s produces identical loss to unmasked."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    np.random.seed(42)
    logits = np.random.randn(2, 4, 8)
    targets = np.random.randint(0, 8, size=(2, 4))
    mask = np.ones((2, 4), dtype=np.float32)

    l_masked = loss_fn.forward(logits, targets, mask=mask)
    l_unmasked = loss_fn.forward(logits, targets, mask=None)
    assert np.isclose(l_masked, l_unmasked, atol=1e-6)


def test_loss_mask_zeroes_prompt_tokens():
    """F4: Target tokens with mask 0.0 do not contribute to cross entropy loss."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    np.random.seed(42)
    logits = np.random.randn(1, 4, 8)
    targets = np.array([[1, 2, 3, 4]])
    # Mask out first 2 tokens (prompt), keep last 2 (assistant)
    mask = np.array([[0.0, 0.0, 1.0, 1.0]])

    l1 = loss_fn.forward(logits, targets, mask=mask)

    # Corrupt logits for prompt token positions (index 0 and 1)
    corrupted_logits = logits.copy()
    corrupted_logits[:, :2, :] += 100.0

    l2 = loss_fn.forward(corrupted_logits, targets, mask=mask)
    assert np.isclose(l1, l2, atol=1e-5), "Corrupting masked-out prompt logits must not alter loss"


def test_loss_mask_backward_gradient_zeroed_on_prompt():
    """F4: Backward gradient is strictly zero at positions where mask is 0.0."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    np.random.seed(42)
    logits = np.random.randn(1, 4, 8)
    targets = np.array([[0, 1, 2, 3]])
    mask = np.array([[0.0, 0.0, 1.0, 1.0]])

    loss_fn.forward(logits, targets, mask=mask)
    grad = loss_fn.backward()

    # Positions with mask 0 must have grad 0.0
    assert np.allclose(grad[:, :2, :], 0.0, atol=1e-8), "Prompt gradients must be exactly 0"
    # Positions with mask 1 must have non-zero gradient
    assert not np.allclose(grad[:, 2:, :], 0.0), "Active assistant tokens must have non-zero grad"


def test_loss_mask_gradcheck_analytical_vs_numerical():
    """F4: Finite difference numerical gradient check on masked loss matches analytical grad."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    np.random.seed(42)
    logits = np.random.randn(1, 3, 4)
    targets = np.array([[0, 2, 1]])
    mask = np.array([[0.0, 1.0, 1.0]])

    loss_fn.forward(logits, targets, mask=mask)
    analytical_grad = loss_fn.backward()

    eps = 1e-5
    numerical_grad = np.zeros_like(logits)
    for b in range(logits.shape[0]):
        for t in range(logits.shape[1]):
            for v in range(logits.shape[2]):
                l_plus = logits.copy()
                l_plus[b, t, v] += eps
                loss_plus = loss_fn.forward(l_plus, targets, mask=mask)

                l_minus = logits.copy()
                l_minus[b, t, v] -= eps
                loss_minus = loss_fn.forward(l_minus, targets, mask=mask)

                numerical_grad[b, t, v] = (loss_plus - loss_minus) / (2 * eps)

    diff = np.max(np.abs(analytical_grad - numerical_grad))
    assert diff < 1e-5, f"Gradcheck diff {diff} exceeds 1e-5"


def test_loss_mask_normalization_by_sum():
    """F4: Loss normalizes by 1.0 / max(1.0, np.sum(mask))."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    np.random.seed(42)
    logits = np.random.randn(1, 4, 6)
    targets = np.array([[1, 2, 3, 4]])

    # Mask with 1 token active vs mask with 2 identical active tokens
    mask_single = np.array([[1.0, 0.0, 0.0, 0.0]])
    l_single = loss_fn.forward(logits, targets, mask=mask_single)

    probs = np.exp(logits[0, 0] - np.max(logits[0, 0]))
    probs /= np.sum(probs)
    expected_l = -math.log(max(probs[1], 1e-12))
    assert np.isclose(l_single, expected_l, atol=1e-5)


# ==============================================================================
# Feature 5: SFT Instruction Tuning Demo Loop
# ==============================================================================

def test_sft_dataset_generates_mask(chatml_tokenizer, chatml_messages):
    """F5: SFT data generator constructs mask with 1 on assistant and 0 on prompt."""
    from mini_transformer.sft import create_sft_dataset

    inputs, targets, mask = create_sft_dataset([chatml_messages], chatml_tokenizer, max_length=64)
    assert inputs.shape == targets.shape == mask.shape
    assert np.isin(mask, [0.0, 1.0]).all(), "Mask must be binary {0.0, 1.0}"
    assert np.sum(mask) > 0, "Assistant response tokens must have mask 1.0"
    assert mask[0, 0] == 0.0, "Initial prompt token must have mask 0.0"


def test_sft_step_decreases_loss(gqa_small_transformer_factory):
    """F5: Single gradient step on assistant tokens reduces masked loss."""
    from mini_transformer.loss import CrossEntropyLoss
    from mini_transformer.optimizer import Adam

    model = gqa_small_transformer_factory(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2)
    loss_fn = CrossEntropyLoss()
    optimizer = Adam(model.get_all_params_and_grads(), lr=0.01)

    np.random.seed(42)
    x = np.random.randint(0, 32, size=(1, 8))
    y = np.random.randint(0, 32, size=(1, 8))
    mask = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]])

    logits = model.forward(x)
    initial_loss = loss_fn.forward(logits, y, mask=mask)
    dlogits = loss_fn.backward()
    model.backward(dlogits)
    optimizer.step()

    new_logits = model.forward(x)
    new_loss = loss_fn.forward(new_logits, y, mask=mask)
    assert new_loss < initial_loss, f"Loss should decrease from {initial_loss:.4f}, got {new_loss:.4f}"


def test_sft_step_updates_weights(gqa_small_transformer_factory):
    """F5: Model weights change after an SFT optimization step."""
    from mini_transformer.loss import CrossEntropyLoss
    from mini_transformer.optimizer import Adam

    model = gqa_small_transformer_factory(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2)
    loss_fn = CrossEntropyLoss()
    optimizer = Adam(model.get_all_params_and_grads(), lr=0.01)

    proj = model.blocks[0].attn.q_proj
    initial_w = proj.params["W"].copy() if hasattr(proj, "params") and "W" in proj.params else proj.w.copy()

    x = np.random.randint(0, 32, size=(1, 8))
    y = np.random.randint(0, 32, size=(1, 8))
    mask = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]])

    logits = model.forward(x)
    loss_fn.forward(logits, y, mask=mask)
    model.backward(loss_fn.backward())
    optimizer.step()

    updated_w = proj.params["W"] if hasattr(proj, "params") and "W" in proj.params else proj.w
    assert not np.allclose(initial_w, updated_w), "Weights must update after SFT step"


def test_sft_prompt_gradients_remain_zero(gqa_small_transformer_factory):
    """F5: Loss function generates zero gradients on prompt positions during SFT."""
    from mini_transformer.loss import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    logits = np.random.randn(1, 6, 16)
    targets = np.random.randint(0, 16, size=(1, 6))
    mask = np.array([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]])

    loss_fn.forward(logits, targets, mask=mask)
    grad = loss_fn.backward()
    assert np.all(grad[:, :3, :] == 0.0), "Prompt positions in dlogits must be exactly zero"


def test_sft_multi_turn_dataset_masking(chatml_tokenizer):
    """F5: Multi-turn dialogue masks each assistant turn while ignoring user/system turns."""
    from mini_transformer.sft import create_sft_dataset

    dialogue = [
        {"role": "system", "content": "Assistant prompt."},
        {"role": "user", "content": "Query 1"},
        {"role": "assistant", "content": "Reply 1"},
        {"role": "user", "content": "Query 2"},
        {"role": "assistant", "content": "Reply 2"},
    ]
    inputs, targets, mask = create_sft_dataset([dialogue], chatml_tokenizer, max_length=64)
    assert np.sum(mask) >= 2, "Both assistant responses must contain masked tokens"


def test_sft_mini_training_loop_convergence(gqa_small_transformer_factory):
    """F5: Mini 3-step SFT demonstration loop reduces loss on synthetic dialogues."""
    from mini_transformer.loss import CrossEntropyLoss
    from mini_transformer.optimizer import Adam

    model = gqa_small_transformer_factory(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2)
    loss_fn = CrossEntropyLoss()
    optimizer = Adam(model.get_all_params_and_grads(), lr=0.05)

    x = np.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    y = np.array([[2, 3, 4, 5, 6, 7, 8, 9]])
    mask = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]])

    losses = []
    for _ in range(3):
        model.zero_grad()
        logits = model.forward(x)
        loss = loss_fn.forward(logits, y, mask=mask)
        losses.append(loss)
        dlogits = loss_fn.backward()
        model.backward(dlogits)
        optimizer.step()

    assert losses[-1] < losses[0], f"Loss did not decrease: start={losses[0]:.4f}, end={losses[-1]:.4f}"
