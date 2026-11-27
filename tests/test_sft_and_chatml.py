"""
Comprehensive unit and integration tests for Milestone 1 (ChatML Tokenization & SFT).
Validates:
1. Special token registration, ID properties, atomic encoding without subword fragmentation,
   lossless roundtrip, and JSON serialization.
2. Regex splitting options (allowed_special, disallowed_special) and whitespace preservation.
3. Masked CrossEntropyLoss manual computation, numerical gradient check (< 1e-7),
   all-zero mask edge case, unmasked equivalence, and 2D/3D shapes.
4. ChatML formatting and role validation.
5. SFT dataset construction with shifted targets, assistant-only loss masking, and batch padding.
6. SFT instruction-tuning demonstration execution with verified loss decrease.
"""

import os
import string
import tempfile
import numpy as np
import pytest

from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.model import MiniTransformer
from mini_transformer.optimizer import Adam
from mini_transformer.sft import (
    DEFAULT_CHATML_SPECIAL_TOKENS,
    create_sft_dataset,
    format_chatml,
    train_sft,
)
from mini_transformer.tokenizer import BPETokenizer


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture
def trained_bpe_with_specials():
    corpus = (
        string.printable +
        "system\nuser\nassistant\nhello\nworld\nFrance\nParis\nmath\n2+2\n4\n"
        "You are a tutor.\n"
        "What is the capital of France?\nParis is the capital of France.\n"
        "What is 2 + 2?\nThe answer is 4.\n"
    )
    tok = BPETokenizer(vocab_size=256)
    tok.train(corpus)
    tok.add_special_tokens(DEFAULT_CHATML_SPECIAL_TOKENS)
    return tok


# ==============================================================================
# 1. Special Tokens & Regex Splitting Tests
# ==============================================================================

class TestSpecialTokensAndRegexSplitting:
    def test_special_tokens_registered(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        for s in DEFAULT_CHATML_SPECIAL_TOKENS:
            assert s in tok.inverse_vocab
            idx = tok.inverse_vocab[s]
            assert tok.vocab[idx] == s
            assert tok.special_tokens[s] == idx

    def test_special_token_id_properties(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        assert tok.system_token_id == tok.inverse_vocab["<|system|>"]
        assert tok.user_token_id == tok.inverse_vocab["<|user|>"]
        assert tok.assistant_token_id == tok.inverse_vocab["<|assistant|>"]
        assert tok.endoftext_token_id == tok.inverse_vocab["<|endoftext|>"]

    def test_special_tokens_lossless_roundtrip(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        text = "<|system|>\nYou are a tutor.<|endoftext|>\n<|user|>\n2+2?<|endoftext|>\n<|assistant|>\n4<|endoftext|>\n"
        ids = tok.encode(text, allowed_special="all")
        assert len(ids) > 0
        decoded = tok.decode(ids)
        assert decoded == text

    def test_special_tokens_atomic_encoding(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        for s in DEFAULT_CHATML_SPECIAL_TOKENS:
            ids = tok.encode(s, allowed_special="all")
            assert len(ids) == 1, f"Special token {s} was fragmented into {len(ids)} tokens"
            assert ids[0] == tok.inverse_vocab[s]

    def test_whitespace_and_punctuation_preserved(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        text = "  Hello,  \t<|user|>\n\n world! \n  <|assistant|>\n4"
        decoded = tok.decode(tok.encode(text, allowed_special="all"))
        assert decoded == text

    def test_allowed_special_options(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        text = "<|system|> hello <|user|>"

        # allowed_special="all"
        ids_all = tok.encode(text, allowed_special="all")
        assert ids_all[0] == tok.system_token_id

        # allowed_special={"<|system|>"} only
        ids_sys_only = tok.encode(text, allowed_special={"<|system|>"})
        assert ids_sys_only[0] == tok.system_token_id
        # <|user|> should not be encoded as a single special token
        assert tok.user_token_id not in ids_sys_only

        # allowed_special="none"
        ids_none = tok.encode(text, allowed_special="none")
        assert tok.system_token_id not in ids_none
        assert tok.user_token_id not in ids_none

    def test_disallowed_special_raises(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        text = "<|system|> hello <|user|>"

        # disallowed_special="all" with allowed_special={"<|system|>"}
        with pytest.raises(ValueError, match="disallowed special token"):
            tok.encode(text, allowed_special={"<|system|>"}, disallowed_special="all")

        # explicitly disallowed token
        with pytest.raises(ValueError, match="disallowed special token"):
            tok.encode(text, allowed_special="all", disallowed_special={"<|user|>"})

    def test_bpe_serialization_with_special_tokens(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        data = tok.to_dict()
        assert "special_tokens" in data
        assert data["special_tokens"]["<|system|>"] == tok.system_token_id

        loaded = BPETokenizer.from_dict(data)
        assert loaded.vocab_size == tok.vocab_size
        assert loaded.system_token_id == tok.system_token_id
        assert loaded.endoftext_token_id == tok.endoftext_token_id

        text = "<|system|>\nHello<|endoftext|>"
        np.testing.assert_array_equal(
            tok.encode(text, allowed_special="all"),
            loaded.encode(text, allowed_special="all"),
        )

    def test_backward_compatible_dict_loading(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        data = tok.to_dict()
        del data["special_tokens"]  # Simulate legacy dictionary

        loaded = BPETokenizer.from_dict(data)
        assert loaded.special_tokens == {}
        assert loaded.system_token_id is None


# ==============================================================================
# 2. Masked CrossEntropyLoss Tests
# ==============================================================================

class TestMaskedCrossEntropyLoss:
    def test_forward_manual_computation(self):
        loss_fn = CrossEntropyLoss()
        logits = np.array([
            [[2.0, 1.0, 0.0], [0.5, 2.0, 0.1]],
            [[1.0, 0.0, 3.0], [2.0, 0.5, 1.0]],
        ], dtype=np.float64)  # (2, 2, 3)
        targets = np.array([[0, 1], [2, 0]], dtype=np.int64)  # (2, 2)
        mask = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)  # (2, 2)

        # Manual computation
        # Position (0, 0): target 0
        p00 = np.exp(2.0) / (np.exp(2.0) + np.exp(1.0) + np.exp(0.0))
        nll00 = -np.log(p00 + 1e-12)

        # Position (1, 1): target 0
        p11 = np.exp(2.0) / (np.exp(2.0) + np.exp(0.5) + np.exp(1.0))
        nll11 = -np.log(p11 + 1e-12)

        expected_loss = (nll00 + nll11) / 2.0
        loss = loss_fn.forward(logits, targets, mask=mask)
        np.testing.assert_allclose(loss, expected_loss, atol=1e-10)

    def test_finite_difference_gradient_check(self):
        """Relative error between analytical and central numerical gradient must be < 1e-7."""
        np.random.seed(42)
        B, T, V = 2, 4, 6
        logits = np.random.randn(B, T, V).astype(np.float64)
        targets = np.random.randint(0, V, size=(B, T))
        mask = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]], dtype=np.float64)

        loss_fn = CrossEntropyLoss()
        _ = loss_fn.forward(logits, targets, mask=mask)
        grad_analytic = loss_fn.backward()

        h = 1e-6
        grad_numeric = np.zeros_like(logits)
        for b in range(B):
            for t in range(T):
                for v in range(V):
                    orig = logits[b, t, v]
                    logits[b, t, v] = orig + h
                    lp = loss_fn.forward(logits, targets, mask=mask)
                    logits[b, t, v] = orig - h
                    lm = loss_fn.forward(logits, targets, mask=mask)
                    logits[b, t, v] = orig
                    grad_numeric[b, t, v] = (lp - lm) / (2 * h)

        diff = np.linalg.norm(grad_analytic - grad_numeric)
        denom = max(np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric), 1e-12)
        rel_err = diff / denom
        assert rel_err < 1e-7, f"Masked loss gradient check failed: rel_err={rel_err}"

    def test_all_zero_mask_edge_case(self):
        loss_fn = CrossEntropyLoss()
        logits = np.random.randn(2, 3, 5).astype(np.float64)
        targets = np.random.randint(0, 5, size=(2, 3))
        mask = np.zeros((2, 3), dtype=np.float64)

        loss = loss_fn.forward(logits, targets, mask=mask)
        assert loss == 0.0, "Loss with all-zero mask must be 0.0"

        grad = loss_fn.backward()
        assert np.all(grad == 0.0), "Gradient with all-zero mask must be identically 0.0"

    def test_unmasked_backward_equivalence(self):
        np.random.seed(42)
        logits = np.random.randn(2, 3, 5).astype(np.float64)
        targets = np.random.randint(0, 5, size=(2, 3))

        loss_fn1 = CrossEntropyLoss()
        l1 = loss_fn1.forward(logits, targets)
        g1 = loss_fn1.backward()

        loss_fn2 = CrossEntropyLoss()
        mask_ones = np.ones((2, 3), dtype=np.float64)
        l2 = loss_fn2.forward(logits, targets, mask=mask_ones)
        g2 = loss_fn2.backward()

        np.testing.assert_allclose(l1, l2, atol=1e-12)
        np.testing.assert_allclose(g1, g2, atol=1e-12)

    def test_masked_positions_zero_gradient(self):
        np.random.seed(42)
        logits = np.random.randn(2, 3, 5).astype(np.float64)
        targets = np.random.randint(0, 5, size=(2, 3))
        mask = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        loss_fn = CrossEntropyLoss()
        _ = loss_fn.forward(logits, targets, mask=mask)
        grad = loss_fn.backward()

        for b in range(2):
            for t in range(3):
                if mask[b, t] == 0.0:
                    assert np.all(grad[b, t] == 0.0), f"Gradient at ({b}, {t}) must be zero"
                else:
                    assert not np.all(grad[b, t] == 0.0), f"Gradient at ({b}, {t}) should be nonzero"

    def test_2d_logits_support(self):
        logits = np.random.randn(4, 5).astype(np.float64)
        targets = np.array([0, 1, 2, 3])
        mask = np.array([1.0, 0.0, 1.0, 0.0])

        loss_fn = CrossEntropyLoss()
        loss = loss_fn.forward(logits, targets, mask=mask)
        grad = loss_fn.backward()

        assert isinstance(loss, float)
        assert grad.shape == (4, 5)

    def test_mismatched_mask_shape_raises(self):
        loss_fn = CrossEntropyLoss()
        logits = np.random.randn(2, 3, 5)
        targets = np.zeros((2, 3), dtype=np.int64)
        mask_bad = np.zeros((2, 4))
        with pytest.raises(ValueError, match="Mask shape"):
            loss_fn.forward(logits, targets, mask=mask_bad)


# ==============================================================================
# 3. ChatML Formatting Tests
# ==============================================================================

class TestChatMLFormatting:
    def test_format_chatml_single_turn(self):
        msgs = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        res = format_chatml(msgs)
        expected = "<|user|>\nHello!<|endoftext|>\n<|assistant|>\nHi there!<|endoftext|>\n"
        assert res == expected

    def test_format_chatml_multi_turn_with_system(self):
        msgs = [
            {"role": "system", "content": "You are a tutor."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
        ]
        res = format_chatml(msgs)
        expected = "<|system|>\nYou are a tutor.<|endoftext|>\n<|user|>\nWhat is 2+2?<|endoftext|>\n<|assistant|>\n4<|endoftext|>\n"
        assert res == expected

    def test_format_chatml_add_generation_prompt(self):
        msgs = [{"role": "user", "content": "Hello!"}]
        res = format_chatml(msgs, add_generation_prompt=True)
        assert res.endswith("<|assistant|>\n")

    def test_format_chatml_invalid_role_raises(self):
        msgs = [{"role": "admin", "content": "Fail"}]
        with pytest.raises(ValueError, match="Invalid role"):
            format_chatml(msgs)

    def test_format_chatml_missing_keys_raises(self):
        with pytest.raises(KeyError, match="must contain 'role' and 'content'"):
            format_chatml([{"role": "user"}])


# ==============================================================================
# 4. SFT Dataset Creation Tests
# ==============================================================================

class TestSFTDatasetCreation:
    def test_dataset_targets_and_mask_alignment(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        dialogue = [
            {"role": "system", "content": "You are a math tutor."},
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "The answer is 4."},
        ]
        inputs, targets, mask = create_sft_dataset(dialogue, tok)
        assert inputs.shape == targets.shape == mask.shape
        assert inputs.shape[0] == 1

        # Decoded masked target tokens must contain only the assistant response + <|endoftext|>
        masked_tokens = targets[0][mask[0] == 1.0]
        decoded_masked = tok.decode(masked_tokens)
        assert "The answer is 4.<|endoftext|>" in decoded_masked
        assert "What is 2 + 2?" not in decoded_masked
        assert "math tutor" not in decoded_masked

    def test_dataset_batch_padding(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        d1 = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        d2 = [
            {"role": "system", "content": "Tutor"},
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "4"},
        ]
        inputs, targets, mask = create_sft_dataset([d1, d2], tok)
        assert inputs.shape[0] == 2
        # Verify padding positions in shorter sequence have mask == 0
        pad_positions = (inputs[0] == tok.inverse_vocab["<|endoftext|>"]) & (mask[0] == 0.0)
        assert np.any(pad_positions)

    def test_dataset_max_length_truncation(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        dialogue = [
            {"role": "user", "content": "Hello world!"},
            {"role": "assistant", "content": "Paris is the capital of France."},
        ]
        inputs, targets, mask = create_sft_dataset(dialogue, tok, max_length=5)
        assert inputs.shape[1] == 5
        assert targets.shape[1] == 5
        assert mask.shape[1] == 5


# ==============================================================================
# 5. SFT Training Demonstration Execution & Loss Decrease
# ==============================================================================

class TestSFTTrainingDemonstration:
    def test_sft_train_demo_loss_decreases(self, trained_bpe_with_specials):
        tok = trained_bpe_with_specials
        dialogues = [
            [
                {"role": "system", "content": "You are a math tutor."},
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4"},
            ],
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the capital of France?"},
                {"role": "assistant", "content": "Paris"},
            ],
        ]

        np.random.seed(42)
        model = MiniTransformer(
            vocab_size=tok.vocab_size,
            block_size=64,
            n_layer=1,
            n_head=2,
            d_model=32,
            activation="relu",
        )

        res = train_sft(
            model=model,
            tokenizer=tok,
            conversations=dialogues,
            num_steps=25,
            lr=5e-3,
        )

        assert res["loss_decreased"] is True
        assert res["final_loss"] < res["initial_loss"] * 0.5
        assert len(res["losses"]) == 25
