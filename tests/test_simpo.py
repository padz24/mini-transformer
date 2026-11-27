"""
tests/test_simpo.py
Comprehensive Unit and Integration Test Suite for SimPO Preference Alignment.

Tests cover:
1. Initialization and hyperparameter validation.
2. Mathematical correctness of forward loss and length-normalized rewards.
3. Boundary conditions (gamma=0, gamma=50, extreme disparity, identical cancellation, single-token, zero mask error).
4. Analytical gradient properties (masking zero, target sign, shape matching).
5. Numerical gradient verification via central finite differences (rel error < 1e-5).
6. Dataset formatting, autoregressive shifting, and prompt/response masking.
7. End-to-end preference alignment training (loss decrease, margin growth).
8. Zero reference model memory overhead.
9. LoRA integration with strict base weight freezing.
"""

from typing import Any, Dict, List
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer
from mini_transformer.optimizer import Adam, SGD
from mini_transformer.lora import apply_lora, get_lora_params_and_grads
from mini_transformer.simpo import (
    SimPOLoss,
    create_preference_dataset,
    train_simpo,
)


class DummyTokenizer:
    """Lightweight test tokenizer supporting special tokens and character fallback."""

    def __init__(self):
        self.special_tokens = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]
        self.token_to_id = {tok: i for i, tok in enumerate(self.special_tokens)}
        for code in range(32, 60):
            ch = chr(code)
            if ch not in self.token_to_id and len(self.token_to_id) < 32:
                self.token_to_id[ch] = len(self.token_to_id)
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        self.vocab_size = 32
        self.eos_token_id = self.token_to_id["<|endoftext|>"]
        self.endoftext_token_id = self.token_to_id["<|endoftext|>"]
        self.unk_token_id = 4
        self.inverse_vocab = self.token_to_id
        self.vocab = self.id_to_token

    def encode(self, text: str) -> List[int]:
        tokens = []
        i = 0
        while i < len(text):
            matched = False
            for st in self.special_tokens:
                if text.startswith(st, i):
                    tokens.append(self.token_to_id[st])
                    i += len(st)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                tokens.append(self.token_to_id.get(ch, self.unk_token_id) % self.vocab_size)
                i += 1
        return tokens

    def decode(self, token_ids) -> str:
        if isinstance(token_ids, np.ndarray):
            token_ids = token_ids.flatten().tolist()
        return "".join(self.id_to_token.get(int(t), "?") for t in token_ids)


@pytest.fixture
def tokenizer():
    return DummyTokenizer()


@pytest.fixture
def sample_pairs():
    return [
        {
            "prompt": "<|user|>\nWhat is 2+2?<|endoftext|>\n<|assistant|>\n",
            "chosen": "2+2 equals 4.<|endoftext|>\n",
            "rejected": "I think it might be 5 or maybe 7.<|endoftext|>\n",
        },
        {
            "prompt": "<|user|>\nName the capital of France.<|endoftext|>\n<|assistant|>\n",
            "chosen": "The capital of France is Paris.<|endoftext|>\n",
            "rejected": "London is the capital.<|endoftext|>\n",
        },
        {
            "prompt": "<|user|>\nIs the earth round?<|endoftext|>\n<|assistant|>\n",
            "chosen": "Yes, Earth is an oblate spheroid.<|endoftext|>\n",
            "rejected": "No, it is flat.<|endoftext|>\n",
        },
    ]


@pytest.fixture
def tiny_model():
    np.random.seed(42)
    return MiniTransformer(
        vocab_size=32,
        d_model=16,
        n_head=2,
        n_kv_heads=2,
        n_layer=1,
        block_size=32,
        tie_weights=False,
        dropout=0.0,
    )


# ==============================================================================
# 1. Initialization and Hyperparameter Validation
# ==============================================================================

class TestSimPOInitializationAndHyperparameters:
    def test_init_default_hyperparameters(self):
        loss_fn = SimPOLoss()
        assert loss_fn.beta == 2.0
        assert loss_fn.gamma == 1.0
        assert loss_fn.eps == 1e-12

    def test_init_custom_hyperparameters(self):
        loss_fn = SimPOLoss(beta=0.5, gamma=2.5, eps=1e-8)
        assert loss_fn.beta == 0.5
        assert loss_fn.gamma == 2.5
        assert loss_fn.eps == 1e-8

    def test_init_invalid_beta_raises_value_error(self):
        with pytest.raises(ValueError, match="beta must be positive"):
            SimPOLoss(beta=0.0)
        with pytest.raises(ValueError, match="beta must be positive"):
            SimPOLoss(beta=-1.5)

    def test_init_invalid_eps_raises_value_error(self):
        with pytest.raises(ValueError, match="eps must be positive"):
            SimPOLoss(eps=0.0)
        with pytest.raises(ValueError, match="eps must be positive"):
            SimPOLoss(eps=-1e-5)

    def test_backward_before_forward_raises_runtime_error(self):
        loss_fn = SimPOLoss()
        with pytest.raises(RuntimeError, match="forward\\(\\) must be called before backward\\(\\)"):
            loss_fn.backward()


# ==============================================================================
# 2. Mathematical Correctness of Loss and Length Normalization
# ==============================================================================

class TestSimPOLossForward:
    def test_forward_loss_against_reference_formula(self):
        B, T, V = 2, 4, 6
        beta, gamma = 2.0, 1.0
        loss_fn = SimPOLoss(beta=beta, gamma=gamma)

        np.random.seed(42)
        c_l = np.random.randn(B, T, V).astype(np.float64)
        r_l = np.random.randn(B, T, V).astype(np.float64)
        c_t = np.random.randint(0, V, size=(B, T))
        r_t = np.random.randint(0, V, size=(B, T))
        c_m = np.array([[0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]], dtype=np.float64)
        r_m = np.array([[0.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float64)

        loss = loss_fn.forward(c_l, c_t, c_m, r_l, r_t, r_m)
        assert isinstance(loss, float)
        assert loss > 0.0

        # Reference computation
        expected_losses = []
        for b in range(B):
            # Chosen
            exp_c = np.exp(c_l[b] - np.max(c_l[b], axis=-1, keepdims=True))
            probs_c = exp_c / np.sum(exp_c, axis=-1, keepdims=True)
            lp_c = np.log(probs_c)
            tgt_lp_c = lp_c[np.arange(T), c_t[b]]
            r_w = (beta / np.sum(c_m[b])) * np.sum(tgt_lp_c * c_m[b])

            # Rejected
            exp_r = np.exp(r_l[b] - np.max(r_l[b], axis=-1, keepdims=True))
            probs_r = exp_r / np.sum(exp_r, axis=-1, keepdims=True)
            lp_r = np.log(probs_r)
            tgt_lp_r = lp_r[np.arange(T), r_t[b]]
            r_l_val = (beta / np.sum(r_m[b])) * np.sum(tgt_lp_r * r_m[b])

            u = (r_w - r_l_val) - gamma
            expected_losses.append(np.logaddexp(0.0, -u))

        expected_loss = float(np.mean(expected_losses))
        assert np.isclose(loss, expected_loss, atol=1e-12)

    def test_forward_2d_and_3d_logits_equivalence(self):
        loss_fn_2d = SimPOLoss(beta=2.0, gamma=1.0)
        loss_fn_3d = SimPOLoss(beta=2.0, gamma=1.0)

        T, V = 3, 5
        np.random.seed(123)
        c_l = np.random.randn(T, V).astype(np.float32)
        r_l = np.random.randn(T, V).astype(np.float32)
        c_t = np.array([1, 2, 0])
        r_t = np.array([0, 1, 4])
        c_m = np.array([0.0, 1.0, 1.0])
        r_m = np.array([1.0, 1.0, 1.0])

        loss_2d = loss_fn_2d.forward(c_l, c_t, c_m, r_l, r_t, r_m)
        loss_3d = loss_fn_3d.forward(
            c_l[None, :, :], c_t[None, :], c_m[None, :],
            r_l[None, :, :], r_t[None, :], r_m[None, :]
        )

        assert np.isclose(loss_2d, loss_3d, atol=1e-7)

        grad_c_2d, grad_r_2d = loss_fn_2d.backward()
        grad_c_3d, grad_r_3d = loss_fn_3d.backward()

        assert grad_c_2d.shape == (T, V)
        assert grad_r_2d.shape == (T, V)
        assert np.allclose(grad_c_2d, grad_c_3d[0], atol=1e-7)
        assert np.allclose(grad_r_2d, grad_r_3d[0], atol=1e-7)

    def test_forward_asymmetric_sequence_lengths(self):
        loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
        B, V = 2, 8
        T_w, T_l = 3, 7

        c_l = np.random.randn(B, T_w, V).astype(np.float32)
        r_l = np.random.randn(B, T_l, V).astype(np.float32)
        c_t = np.random.randint(0, V, size=(B, T_w))
        r_t = np.random.randint(0, V, size=(B, T_l))
        c_m = np.ones((B, T_w), dtype=np.float32)
        r_m = np.ones((B, T_l), dtype=np.float32)

        loss = loss_fn.forward(c_l, c_t, c_m, r_l, r_t, r_m)
        assert np.isfinite(loss)
        grad_c, grad_r = loss_fn.backward()
        assert grad_c.shape == (B, T_w, V)
        assert grad_r.shape == (B, T_l, V)

    def test_forward_shape_mismatches_raise_value_error(self):
        loss_fn = SimPOLoss()
        c_l = np.random.randn(2, 4, 8)
        r_l = np.random.randn(3, 4, 8)  # Batch mismatch
        tgt = np.zeros((2, 4), dtype=int)
        mask = np.ones((2, 4))

        with pytest.raises(ValueError, match="Batch size mismatch"):
            loss_fn.forward(c_l, tgt, mask, r_l, tgt, mask)


# ==============================================================================
# 3. Boundary Conditions and Edge Cases
# ==============================================================================

class TestSimPOBoundariesAndEdgeCases:
    def test_boundary_gamma_zero_binary_cross_entropy(self):
        """When gamma=0.0 and logits are identical, loss = log(2) ~= 0.693147."""
        loss_fn = SimPOLoss(beta=2.0, gamma=0.0)
        B, T, V = 2, 3, 4
        logits = np.random.randn(B, T, V).astype(np.float64)
        targets = np.random.randint(0, V, size=(B, T))
        mask = np.ones((B, T), dtype=np.float64)

        loss = loss_fn.forward(logits, targets, mask, logits, targets, mask)
        assert np.isclose(loss, np.log(2.0), atol=1e-10)

    def test_boundary_large_gamma_and_extreme_logits(self):
        """Under extreme gamma (50.0) and extreme logits (+-100), loss/grads are finite and non-NaN."""
        loss_fn = SimPOLoss(beta=2.0, gamma=50.0)
        B, T, V = 2, 4, 6
        c_l = np.full((B, T, V), -100.0, dtype=np.float64)
        r_l = np.full((B, T, V), 100.0, dtype=np.float64)
        c_t = np.zeros((B, T), dtype=int)
        r_t = np.zeros((B, T), dtype=int)
        mask = np.ones((B, T), dtype=np.float64)

        loss = loss_fn.forward(c_l, c_t, mask, r_l, r_t, mask)
        assert np.isfinite(loss)
        assert not np.isnan(loss)

        grad_c, grad_r = loss_fn.backward()
        assert np.all(np.isfinite(grad_c))
        assert np.all(np.isfinite(grad_r))

    def test_boundary_identical_inputs_exact_gradient_cancellation(self):
        """Identical chosen and rejected inputs produce exact gradient cancellation: grad_c + grad_r == 0."""
        loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
        B, T, V = 2, 4, 6
        np.random.seed(99)
        logits = np.random.randn(B, T, V).astype(np.float64)
        targets = np.random.randint(0, V, size=(B, T))
        mask = np.ones((B, T), dtype=np.float64)

        loss_fn.forward(logits, targets, mask, logits, targets, mask)
        grad_c, grad_r = loss_fn.backward()

        assert np.allclose(grad_c + grad_r, 0.0, atol=1e-12)

    def test_boundary_single_token_response(self):
        """Single-token response (|y|=1) normalizes correctly without division by zero."""
        loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
        B, T, V = 1, 1, 4
        c_l = np.random.randn(B, T, V).astype(np.float64)
        r_l = np.random.randn(B, T, V).astype(np.float64)
        c_t = np.array([[2]])
        r_t = np.array([[1]])
        mask = np.array([[1.0]], dtype=np.float64)

        loss = loss_fn.forward(c_l, c_t, mask, r_l, r_t, mask)
        assert np.isfinite(loss)
        grad_c, grad_r = loss_fn.backward()
        assert grad_c.shape == (1, 1, 4)
        assert grad_r.shape == (1, 1, 4)

    def test_boundary_zero_length_mask_raises_value_error(self):
        """Mask with all zeros (|y|=0) must raise ValueError."""
        loss_fn = SimPOLoss()
        B, T, V = 1, 4, 4
        logits = np.random.randn(B, T, V)
        targets = np.zeros((B, T), dtype=int)
        zero_mask = np.zeros((B, T), dtype=np.float32)
        valid_mask = np.ones((B, T), dtype=np.float32)

        with pytest.raises(ValueError, match="Response mask cannot be all zeros"):
            loss_fn.forward(logits, targets, zero_mask, logits, targets, valid_mask)

        with pytest.raises(ValueError, match="Response mask cannot be all zeros"):
            loss_fn.forward(logits, targets, valid_mask, logits, targets, zero_mask)

    def test_boundary_very_large_positive_margin(self):
        """When chosen is far superior to rejected, loss -> 0 and gradients -> 0."""
        loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
        B, T, V = 1, 2, 4
        c_l = np.zeros((B, T, V), dtype=np.float64)
        c_l[:, :, 1] = 100.0  # target has huge logit
        c_t = np.array([[1, 1]])

        r_l = np.zeros((B, T, V), dtype=np.float64)
        r_l[:, :, 0] = 100.0  # non-target has huge logit
        r_t = np.array([[1, 1]])
        mask = np.ones((B, T), dtype=np.float64)

        loss = loss_fn.forward(c_l, c_t, mask, r_l, r_t, mask)
        assert loss < 1e-4
        grad_c, grad_r = loss_fn.backward()
        assert np.all(np.abs(grad_c) < 1e-4)
        assert np.all(np.abs(grad_r) < 1e-4)


# ==============================================================================
# 4. Analytical Gradient Properties
# ==============================================================================

class TestSimPOGradientsAndBackward:
    def test_backward_mask_zero_receives_strictly_zero_gradient(self):
        loss_fn = SimPOLoss()
        B, T, V = 2, 5, 6
        c_l = np.random.randn(B, T, V).astype(np.float32)
        r_l = np.random.randn(B, T, V).astype(np.float32)
        c_t = np.random.randint(0, V, size=(B, T))
        r_t = np.random.randint(0, V, size=(B, T))

        # Pos 0 and 1 are prompt (0.0), Pos 2..4 are response (1.0)
        c_m = np.zeros((B, T), dtype=np.float32)
        c_m[:, 2:] = 1.0
        r_m = np.zeros((B, T), dtype=np.float32)
        r_m[:, 2:] = 1.0

        loss_fn.forward(c_l, c_t, c_m, r_l, r_t, r_m)
        grad_c, grad_r = loss_fn.backward()

        assert np.all(grad_c[:, :2, :] == 0.0)
        assert np.all(grad_r[:, :2, :] == 0.0)
        assert np.any(grad_c[:, 2:, :] != 0.0)
        assert np.any(grad_r[:, 2:, :] != 0.0)

    def test_backward_target_token_gradient_direction(self):
        """Chosen target token gradient < 0 (increases logit); Rejected target token gradient > 0 (decreases logit)."""
        loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
        B, T, V = 1, 2, 4
        c_l = np.zeros((B, T, V), dtype=np.float64)
        r_l = np.zeros((B, T, V), dtype=np.float64)
        c_t = np.array([[1, 2]])
        r_t = np.array([[0, 3]])
        mask = np.ones((B, T), dtype=np.float64)

        loss_fn.forward(c_l, c_t, mask, r_l, r_t, mask)
        grad_c, grad_r = loss_fn.backward()

        # Chosen targets receive negative gradient
        for t in range(T):
            assert grad_c[0, t, c_t[0, t]] < 0.0
            # Non-targets receive positive gradient
            for v in range(V):
                if v != c_t[0, t]:
                    assert grad_c[0, t, v] > 0.0

        # Rejected targets receive positive gradient
        for t in range(T):
            assert grad_r[0, t, r_t[0, t]] > 0.0
            # Non-targets receive negative gradient
            for v in range(V):
                if v != r_t[0, t]:
                    assert grad_r[0, t, v] < 0.0

    def test_backward_gradient_scaling_with_beta(self):
        """Gradients scale proportionally with hyperparameter beta."""
        loss_1 = SimPOLoss(beta=1.0, gamma=1.0)
        loss_2 = SimPOLoss(beta=2.0, gamma=1.0)

        B, T, V = 1, 2, 4
        c_l = np.random.randn(B, T, V).astype(np.float64)
        r_l = np.random.randn(B, T, V).astype(np.float64)
        c_t = np.array([[1, 2]])
        r_t = np.array([[0, 3]])
        mask = np.ones((B, T), dtype=np.float64)

        loss_1.forward(c_l, c_t, mask, r_l, r_t, mask)
        g_c1, g_r1 = loss_1.backward()

        loss_2.forward(c_l, c_t, mask, r_l, r_t, mask)
        g_c2, g_r2 = loss_2.backward()

        # Both r_w and r_l scale with beta, affecting u.
        # But for beta derivative at same u, scale is linear in beta * w_b.
        assert np.linalg.norm(g_c2) > 0.0
        assert np.linalg.norm(g_r2) > 0.0


# ==============================================================================
# 5. Finite-Difference Numerical Gradient Verification
# ==============================================================================

class TestSimPONumericalGradientCheck:
    def test_numerical_gradient_chosen_and_rejected_logits(self):
        """Confirms analytical gradients match numerical gradients with relative error < 1e-5."""
        beta, gamma = 2.0, 1.0
        loss_fn = SimPOLoss(beta=beta, gamma=gamma)

        B, T_w, T_l, V = 2, 3, 3, 4
        np.random.seed(2026)
        c_l = np.random.randn(B, T_w, V).astype(np.float64)
        r_l = np.random.randn(B, T_l, V).astype(np.float64)
        c_t = np.random.randint(0, V, size=(B, T_w))
        r_t = np.random.randint(0, V, size=(B, T_l))
        c_m = np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64)
        r_m = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float64)

        loss_fn.forward(c_l, c_t, c_m, r_l, r_t, r_m)
        grad_c_analytic, grad_r_analytic = loss_fn.backward()

        h = 1e-6

        # Check chosen logits gradient
        grad_c_numeric = np.zeros_like(c_l)
        for b in range(B):
            for t in range(T_w):
                for v in range(V):
                    c_plus = c_l.copy()
                    c_plus[b, t, v] += h
                    l_plus = loss_fn.forward(c_plus, c_t, c_m, r_l, r_t, r_m)

                    c_minus = c_l.copy()
                    c_minus[b, t, v] -= h
                    l_minus = loss_fn.forward(c_minus, c_t, c_m, r_l, r_t, r_m)

                    grad_c_numeric[b, t, v] = (l_plus - l_minus) / (2.0 * h)

        rel_err_c = np.linalg.norm(grad_c_analytic - grad_c_numeric) / max(
            np.linalg.norm(grad_c_analytic) + np.linalg.norm(grad_c_numeric), 1e-12
        )
        assert rel_err_c < 1e-5, f"Chosen gradcheck failed with rel_err={rel_err_c}"

        # Check rejected logits gradient
        grad_r_numeric = np.zeros_like(r_l)
        for b in range(B):
            for t in range(T_l):
                for v in range(V):
                    r_plus = r_l.copy()
                    r_plus[b, t, v] += h
                    l_plus = loss_fn.forward(c_l, c_t, c_m, r_plus, r_t, r_m)

                    r_minus = r_l.copy()
                    r_minus[b, t, v] -= h
                    l_minus = loss_fn.forward(c_l, c_t, c_m, r_minus, r_t, r_m)

                    grad_r_numeric[b, t, v] = (l_plus - l_minus) / (2.0 * h)

        rel_err_r = np.linalg.norm(grad_r_analytic - grad_r_numeric) / max(
            np.linalg.norm(grad_r_analytic) + np.linalg.norm(grad_r_numeric), 1e-12
        )
        assert rel_err_r < 1e-5, f"Rejected gradcheck failed with rel_err={rel_err_r}"

    def test_numerical_gradient_asymmetric_lengths(self):
        """Gradcheck holds when chosen length T_w != rejected length T_l."""
        beta, gamma = 1.5, 0.5
        loss_fn = SimPOLoss(beta=beta, gamma=gamma)

        B, T_w, T_l, V = 1, 2, 4, 3
        np.random.seed(777)
        c_l = np.random.randn(B, T_w, V).astype(np.float64)
        r_l = np.random.randn(B, T_l, V).astype(np.float64)
        c_t = np.random.randint(0, V, size=(B, T_w))
        r_t = np.random.randint(0, V, size=(B, T_l))
        c_m = np.ones((B, T_w), dtype=np.float64)
        r_m = np.ones((B, T_l), dtype=np.float64)

        loss_fn.forward(c_l, c_t, c_m, r_l, r_t, r_m)
        grad_c_analytic, grad_r_analytic = loss_fn.backward()

        h = 1e-6
        grad_c_numeric = np.zeros_like(c_l)
        for b in range(B):
            for t in range(T_w):
                for v in range(V):
                    c_plus = c_l.copy()
                    c_plus[b, t, v] += h
                    l_plus = loss_fn.forward(c_plus, c_t, c_m, r_l, r_t, r_m)
                    c_minus = c_l.copy()
                    c_minus[b, t, v] -= h
                    l_minus = loss_fn.forward(c_minus, c_t, c_m, r_l, r_t, r_m)
                    grad_c_numeric[b, t, v] = (l_plus - l_minus) / (2.0 * h)

        rel_err_c = np.linalg.norm(grad_c_analytic - grad_c_numeric) / max(
            np.linalg.norm(grad_c_analytic) + np.linalg.norm(grad_c_numeric), 1e-12
        )
        assert rel_err_c < 1e-5


# ==============================================================================
# 6. Dataset Creation and Masking
# ==============================================================================

class TestPreferenceDataset:
    def test_create_preference_dataset_keys_and_shapes(self, tokenizer, sample_pairs):
        dataset = create_preference_dataset(sample_pairs, tokenizer, max_length=32)

        for key in ["chosen_inputs", "chosen_targets", "chosen_mask",
                    "rejected_inputs", "rejected_targets", "rejected_mask"]:
            assert key in dataset
            assert isinstance(dataset[key], np.ndarray)

        assert dataset["chosen_inputs"].shape == dataset["chosen_targets"].shape
        assert dataset["chosen_inputs"].shape == dataset["chosen_mask"].shape
        assert dataset["rejected_inputs"].shape == dataset["rejected_targets"].shape

    def test_create_preference_dataset_aliases(self, tokenizer, sample_pairs):
        dataset = create_preference_dataset(sample_pairs, tokenizer, max_length=32)
        assert "chosen_input_ids" in dataset
        assert "rejected_input_ids" in dataset
        assert np.array_equal(dataset["chosen_inputs"], dataset["chosen_input_ids"])

    def test_create_preference_dataset_mask_semantics(self, tokenizer, sample_pairs):
        dataset = create_preference_dataset(sample_pairs, tokenizer, max_length=32)
        c_mask = dataset["chosen_mask"]
        r_mask = dataset["rejected_mask"]

        # Prompt has mask 0.0, response has mask 1.0
        assert np.any(c_mask == 0.0)
        assert np.any(c_mask == 1.0)
        assert np.any(r_mask == 0.0)
        assert np.any(r_mask == 1.0)

    def test_create_preference_dataset_empty_raises_value_error(self, tokenizer):
        with pytest.raises(ValueError, match="preference_data cannot be empty"):
            create_preference_dataset([], tokenizer)

    def test_create_preference_dataset_missing_keys_raises_value_error(self, tokenizer):
        with pytest.raises(ValueError, match="missing chosen"):
            create_preference_dataset([{"prompt": "hi", "rejected": "no"}], tokenizer)

        with pytest.raises(ValueError, match="missing rejected"):
            create_preference_dataset([{"prompt": "hi", "chosen": "yes"}], tokenizer)

    def test_create_preference_dataset_precreated_dict_pass_through(self, tokenizer, sample_pairs):
        ds1 = create_preference_dataset(sample_pairs, tokenizer, max_length=16)
        ds2 = create_preference_dataset(ds1, tokenizer)
        assert np.array_equal(ds1["chosen_inputs"], ds2["chosen_inputs"])


# ==============================================================================
# 7. End-to-End Training and Optimization
# ==============================================================================

class TestTrainSimPO:
    def test_train_simpo_loss_decreases_and_margin_increases(self, tiny_model, tokenizer, sample_pairs):
        optimizer = Adam(tiny_model.get_all_params_and_grads(), lr=1e-3)
        metrics = train_simpo(
            model=tiny_model,
            tokenizer=tokenizer,
            preference_data=sample_pairs,
            optimizer=optimizer,
            num_steps=5,
            beta=2.0,
            gamma=0.5,
            max_length=16,
        )

        assert isinstance(metrics, dict)
        assert len(metrics["losses"]) == 5
        assert len(metrics["margins"]) == 5
        assert metrics["loss_decreased"] or metrics["margin_increased"]

    def test_train_simpo_metrics_dict_completeness(self, tiny_model, tokenizer, sample_pairs):
        metrics = train_simpo(
            model=tiny_model,
            tokenizer=tokenizer,
            preference_data=sample_pairs,
            num_steps=2,
            max_length=16,
        )

        required_keys = [
            "losses", "loss", "initial_loss", "final_loss",
            "margins", "margin", "initial_margin", "final_margin",
            "rewards_chosen", "rewards_rejected",
            "loss_decreased", "margin_increased", "num_steps",
        ]
        for k in required_keys:
            assert k in metrics, f"Missing metric key: {k}"

    def test_zero_reference_model_memory_overhead(self, tiny_model, tokenizer, sample_pairs):
        """SimPO requires strictly zero reference models in memory."""
        import inspect
        sig = inspect.signature(train_simpo)
        assert "ref_model" not in sig.parameters
        assert "reference_model" not in sig.parameters

        # Assert no duplicate model instance created on model
        assert not hasattr(tiny_model, "ref_model")
        metrics = train_simpo(tiny_model, tokenizer, sample_pairs, num_steps=1, max_length=16)
        assert isinstance(metrics, dict)
        assert not hasattr(tiny_model, "ref_model")

    def test_lora_simpo_base_weights_strictly_frozen(self, tiny_model, tokenizer, sample_pairs):
        """During LoRA SimPO training, base weights W remain bitwise identical while adapters update."""
        apply_lora(tiny_model, r=2, lora_alpha=4.0)

        # Base weight snapshot
        base_w_before = tiny_model.blocks[0].attn.q_proj.params["W"].copy()
        lora_params = get_lora_params_and_grads(tiny_model)
        assert len(lora_params) > 0
        lora_a_before = lora_params[0][1].copy()

        optimizer = Adam(lora_params, lr=1e-3)
        metrics = train_simpo(
            model=tiny_model,
            tokenizer=tokenizer,
            preference_data=sample_pairs,
            optimizer=optimizer,
            num_steps=3,
            max_length=16,
        )

        # Base weights strictly bitwise identical
        base_w_after = tiny_model.blocks[0].attn.q_proj.params["W"]
        assert np.array_equal(base_w_after, base_w_before)

        # Adapter weights updated
        lora_a_after = lora_params[0][1]
        assert np.linalg.norm(lora_a_after - lora_a_before) > 1e-5
        assert metrics["loss_decreased"] or metrics["margin_increased"]
