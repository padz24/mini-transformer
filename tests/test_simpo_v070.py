"""
tests/test_simpo_v070.py
Comprehensive v0.7.0 Unit & Integration Test Suite for SimPO Regularization,
Anti-Verbosity Length Normalization, Mode-Safe Evaluation, and Multi-Metric Training.
"""

import inspect
from typing import Any, Dict, List, Tuple
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer
from mini_transformer.optimizer import Adam
from mini_transformer.simpo import (
    SimPOLoss,
    create_preference_dataset,
    evaluate_simpo,
    train_simpo,
)


class DummyTokenizer:
    """Lightweight deterministic test tokenizer."""

    def __init__(self):
        self.special_tokens = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]
        self.token_to_id = {tok: i for i, tok in enumerate(self.special_tokens)}
        for code in range(32, 127):
            ch = chr(code)
            if ch not in self.token_to_id and len(self.token_to_id) < 48:
                self.token_to_id[ch] = len(self.token_to_id)
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        self.vocab_size = 48
        self.eos_token_id = self.token_to_id["<|endoftext|>"]
        self.endoftext_token_id = self.token_to_id["<|endoftext|>"]
        self.unk_token_id = 4
        self.inverse_vocab = self.token_to_id
        self.vocab = self.id_to_token

    def encode(self, text: str) -> List[int]:
        tokens: List[int] = []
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
def train_pairs():
    return [
        {
            "prompt": "<|user|>What is 2+2?<|assistant|>",
            "chosen": "4.<|endoftext|>",
            "rejected": "Maybe 5 or 7.<|endoftext|>",
        },
        {
            "prompt": "<|user|>Capital of France?<|assistant|>",
            "chosen": "Paris.<|endoftext|>",
            "rejected": "London.<|endoftext|>",
        },
        {
            "prompt": "<|user|>Is Earth round?<|assistant|>",
            "chosen": "Yes, spherical.<|endoftext|>",
            "rejected": "No, flat.<|endoftext|>",
        },
        {
            "prompt": "<|user|>Sky color?<|assistant|>",
            "chosen": "Blue.<|endoftext|>",
            "rejected": "Green.<|endoftext|>",
        },
    ]


@pytest.fixture
def val_pairs():
    return [
        {
            "prompt": "<|user|>Water formula?<|assistant|>",
            "chosen": "H2O.<|endoftext|>",
            "rejected": "CO2.<|endoftext|>",
        },
        {
            "prompt": "<|user|>3+5?<|assistant|>",
            "chosen": "8.<|endoftext|>",
            "rejected": "9.<|endoftext|>",
        },
    ]


def _make_tiny_model(seed: int = 42, dropout: float = 0.0, vocab_size: int = 48) -> MiniTransformer:
    np.random.seed(seed)
    return MiniTransformer(
        vocab_size=vocab_size,
        d_model=16,
        n_head=2,
        n_kv_heads=2,
        n_layer=1,
        block_size=48,
        tie_weights=False,
        dropout=dropout,
    )


def _central_finite_diff_gradcheck(
    loss_fn: SimPOLoss,
    c_l: np.ndarray,
    c_t: np.ndarray,
    c_m: np.ndarray,
    r_l: np.ndarray,
    r_t: np.ndarray,
    r_m: np.ndarray,
    h: float = 1e-6,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    loss_fn.forward(c_l, c_t, c_m, r_l, r_t, r_m)
    grad_c_analytic, grad_r_analytic = loss_fn.backward()

    grad_c_numeric = np.zeros_like(c_l, dtype=np.float64)
    it_c = np.ndindex(*c_l.shape)
    for idx in it_c:
        c_plus = c_l.copy()
        c_plus[idx] += h
        l_plus = loss_fn.forward(c_plus, c_t, c_m, r_l, r_t, r_m)

        c_minus = c_l.copy()
        c_minus[idx] -= h
        l_minus = loss_fn.forward(c_minus, c_t, c_m, r_l, r_t, r_m)

        grad_c_numeric[idx] = (l_plus - l_minus) / (2.0 * h)

    grad_r_numeric = np.zeros_like(r_l, dtype=np.float64)
    it_r = np.ndindex(*r_l.shape)
    for idx in it_r:
        r_plus = r_l.copy()
        r_plus[idx] += h
        l_plus = loss_fn.forward(c_l, c_t, c_m, r_plus, r_t, r_m)

        r_minus = r_l.copy()
        r_minus[idx] -= h
        l_minus = loss_fn.forward(c_l, c_t, c_m, r_minus, r_t, r_m)

        grad_r_numeric[idx] = (l_plus - l_minus) / (2.0 * h)

    rel_err_c = np.linalg.norm(grad_c_analytic - grad_c_numeric) / max(
        np.linalg.norm(grad_c_analytic) + np.linalg.norm(grad_c_numeric), 1e-12
    )
    rel_err_r = np.linalg.norm(grad_r_analytic - grad_r_numeric) / max(
        np.linalg.norm(grad_r_analytic) + np.linalg.norm(grad_r_numeric), 1e-12
    )
    return float(rel_err_c), float(rel_err_r), grad_c_analytic, grad_r_analytic


# ==============================================================================
# 1. Backward Compatibility
# ==============================================================================

class TestSimPOV070BackwardCompatibility:
    def test_defaults_exact_forward_backward_parity(self):
        rng = np.random.RandomState(42)
        B, T_w, T_l, V = 3, 4, 6, 8
        c_l = rng.randn(B, T_w, V).astype(np.float64)
        r_l = rng.randn(B, T_l, V).astype(np.float64)
        c_t = rng.randint(0, V, size=(B, T_w))
        r_t = rng.randint(0, V, size=(B, T_l))
        c_m = np.array(
            [
                [0.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        r_m = np.array(
            [
                [0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )

        loss_default = SimPOLoss(beta=2.0, gamma=1.0)
        loss_explicit = SimPOLoss(
            beta=2.0, gamma=1.0, label_smoothing=0.0, sft_weight=0.0, kl_weight=0.0
        )

        val_def = loss_default.forward(c_l, c_t, c_m, r_l, r_t, r_m)
        val_exp = loss_explicit.forward(c_l, c_t, c_m, r_l, r_t, r_m)
        gc_def, gr_def = loss_default.backward()
        gc_exp, gr_exp = loss_explicit.backward()

        # Pure NumPy reference formula
        beta, gamma = 2.0, 1.0
        ref_losses = []
        ref_rw = []
        ref_rl = []
        for b in range(B):
            ec = np.exp(c_l[b] - np.max(c_l[b], axis=-1, keepdims=True))
            pc = ec / np.sum(ec, axis=-1, keepdims=True)
            lpc = np.log(pc)[np.arange(T_w), c_t[b]]
            rw = (beta / np.sum(c_m[b])) * np.sum(lpc * c_m[b])

            er = np.exp(r_l[b] - np.max(r_l[b], axis=-1, keepdims=True))
            pr = er / np.sum(er, axis=-1, keepdims=True)
            lpr = np.log(pr)[np.arange(T_l), r_t[b]]
            rl = (beta / np.sum(r_m[b])) * np.sum(lpr * r_m[b])

            ref_rw.append(rw)
            ref_rl.append(rl)
            ref_losses.append(np.logaddexp(0.0, -(rw - rl - gamma)))

        ref_loss = float(np.mean(ref_losses))
        assert np.isclose(val_def, ref_loss, atol=1e-12)
        assert np.isclose(val_exp, ref_loss, atol=1e-12)
        assert np.allclose(gc_def, gc_exp, atol=1e-12)
        assert np.allclose(gr_def, gr_exp, atol=1e-12)
        assert np.allclose(loss_default.r_w, np.array(ref_rw), atol=1e-12)
        assert np.allclose(loss_default.r_l, np.array(ref_rl), atol=1e-12)
        assert set(loss_default.last_metrics.keys()) == {
            "loss",
            "win_rate",
            "mean_margin",
            "mean_reward_chosen",
            "mean_reward_rejected",
            "perplexity",
            "avg_chosen_length",
            "avg_rejected_length",
        }

        # 2D parity
        l2d = SimPOLoss(beta=2.0, gamma=1.0)
        val_2d = l2d.forward(c_l[0], c_t[0], c_m[0], r_l[0], r_t[0], r_m[0])
        gc_2d, gr_2d = l2d.backward()
        assert np.isclose(val_2d, ref_losses[0], atol=1e-12)
        assert gc_2d.shape == (T_w, V)
        assert gr_2d.shape == (T_l, V)

    def test_train_simpo_default_trajectory_parity(self, tokenizer, train_pairs):
        sig = inspect.signature(train_simpo)
        assert "ref_model" not in sig.parameters
        assert "reference_model" not in sig.parameters
        assert list(sig.parameters.keys())[:10] == [
            "model",
            "tokenizer",
            "preference_data",
            "optimizer",
            "num_steps",
            "beta",
            "gamma",
            "lr",
            "max_length",
            "verbose",
        ]

        m1 = _make_tiny_model(seed=42)
        m2 = _make_tiny_model(seed=42)

        res1 = train_simpo(m1, tokenizer, train_pairs, num_steps=4, max_length=24)
        res2 = train_simpo(
            m2,
            tokenizer,
            train_pairs,
            num_steps=4,
            max_length=24,
            label_smoothing=0.0,
            sft_weight=0.0,
            kl_weight=0.0,
            val_data=None,
        )

        baseline_keys = [
            "losses",
            "loss",
            "initial_loss",
            "final_loss",
            "margins",
            "margin",
            "initial_margin",
            "final_margin",
            "rewards_chosen",
            "rewards_rejected",
            "loss_decreased",
            "margin_increased",
            "num_steps",
        ]
        for k in baseline_keys:
            assert k in res1
        assert np.allclose(res1["losses"], res2["losses"], atol=1e-12)
        assert np.allclose(res1["margins"], res2["margins"], atol=1e-12)


# ==============================================================================
# 2. Validation Errors
# ==============================================================================

class TestSimPOV070ValidationErrors:
    @pytest.mark.parametrize("bad_beta", [0.0, -0.1, -5.0, float("nan"), float("inf")])
    def test_invalid_beta_raises_value_error(self, bad_beta):
        with pytest.raises(ValueError, match="beta must be positive"):
            SimPOLoss(beta=bad_beta)

    @pytest.mark.parametrize("bad_eps", [0.0, -1e-8, float("nan"), float("inf")])
    def test_invalid_eps_raises_value_error(self, bad_eps):
        with pytest.raises(ValueError, match="eps must be positive"):
            SimPOLoss(eps=bad_eps)

    @pytest.mark.parametrize("bad_ls", [-0.01, -1.0, 0.5, 0.5001, 1.0, float("nan"), float("inf")])
    def test_invalid_label_smoothing_range(self, bad_ls):
        with pytest.raises(ValueError, match="label_smoothing"):
            SimPOLoss(label_smoothing=bad_ls)

    def test_valid_label_smoothing_boundaries(self):
        l0 = SimPOLoss(label_smoothing=0.0)
        l_high = SimPOLoss(label_smoothing=0.499)
        assert l0.label_smoothing == 0.0
        assert l_high.label_smoothing == 0.499

    @pytest.mark.parametrize("bad_w", [-1e-6, -0.5, float("nan"), float("inf")])
    def test_negative_sft_and_kl_weights(self, bad_w):
        with pytest.raises(ValueError, match="sft_weight"):
            SimPOLoss(sft_weight=bad_w)
        with pytest.raises(ValueError, match="kl_weight"):
            SimPOLoss(kl_weight=bad_w)

    def test_zero_length_masks_and_shape_mismatches_with_regularization(self):
        loss_fn = SimPOLoss(beta=2.0, gamma=1.0, label_smoothing=0.1, sft_weight=0.2, kl_weight=0.1)
        B, T, V = 2, 4, 5
        c_l = np.zeros((B, T, V))
        r_l = np.zeros((B, T, V))
        c_t = np.zeros((B, T), dtype=int)
        r_t = np.zeros((B, T), dtype=int)
        valid_m = np.ones((B, T), dtype=np.float64)

        bad_c_m = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        with pytest.raises(ValueError, match="Response mask cannot be all zeros"):
            loss_fn.forward(c_l, c_t, bad_c_m, r_l, r_t, valid_m)

        bad_r_m = np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
        with pytest.raises(ValueError, match="Response mask cannot be all zeros"):
            loss_fn.forward(c_l, c_t, valid_m, r_l, r_t, bad_r_m)

        with pytest.raises(ValueError, match="Batch size mismatch"):
            loss_fn.forward(c_l, c_t, valid_m, r_l[:1], r_t[:1], valid_m[:1])

        with pytest.raises(ValueError, match="chosen_targets shape"):
            loss_fn.forward(c_l, c_t[:, :2], valid_m, r_l, r_t, valid_m)

        with pytest.raises(ValueError, match="rejected_mask shape"):
            loss_fn.forward(c_l, c_t, valid_m, r_l, r_t, valid_m[:, :2])


# ==============================================================================
# 3. Numerical Finite-Difference Gradcheck
# ==============================================================================

class TestSimPOV070NumericalGradcheck:
    def test_gradcheck_label_smoothing_only(self):
        rng = np.random.RandomState(101)
        B, T_w, T_l, V = 2, 3, 5, 4
        c_l = rng.randn(B, T_w, V).astype(np.float64)
        r_l = rng.randn(B, T_l, V).astype(np.float64)
        c_t = rng.randint(0, V, size=(B, T_w))
        r_t = rng.randint(0, V, size=(B, T_l))
        c_m = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        r_m = np.array([[0.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0, 0.0]], dtype=np.float64)

        loss_fn = SimPOLoss(beta=2.0, gamma=1.0, label_smoothing=0.15)
        err_c, err_r, gc, gr = _central_finite_diff_gradcheck(loss_fn, c_l, c_t, c_m, r_l, r_t, r_m)
        assert err_c < 1e-5
        assert err_r < 1e-5
        assert np.all(gc[0, :1, :] == 0.0)
        assert np.all(gc[1, :2, :] == 0.0)
        assert np.all(gr[0, :1, :] == 0.0)
        assert np.all(gr[1, 3:, :] == 0.0)

    def test_gradcheck_sft_weight_only(self):
        rng = np.random.RandomState(202)
        B, T_w, T_l, V = 2, 4, 2, 4
        c_l = rng.randn(B, T_w, V).astype(np.float64)
        r_l = rng.randn(B, T_l, V).astype(np.float64)
        c_t = rng.randint(0, V, size=(B, T_w))
        r_t = rng.randint(0, V, size=(B, T_l))
        c_m = np.array([[0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]], dtype=np.float64)
        r_m = np.array([[0.0, 1.0], [1.0, 1.0]], dtype=np.float64)

        loss_fn = SimPOLoss(beta=1.5, gamma=0.8, sft_weight=0.35)
        err_c, err_r, gc, gr = _central_finite_diff_gradcheck(loss_fn, c_l, c_t, c_m, r_l, r_t, r_m)
        assert err_c < 1e-5
        assert err_r < 1e-5
        assert np.all(gc[0, :1, :] == 0.0)
        assert np.all(gr[0, :1, :] == 0.0)

    def test_gradcheck_kl_weight_only(self):
        rng = np.random.RandomState(303)
        B, T_w, T_l, V = 2, 3, 3, 4
        c_l = rng.randn(B, T_w, V).astype(np.float64)
        r_l = rng.randn(B, T_l, V).astype(np.float64)
        c_t = rng.randint(0, V, size=(B, T_w))
        r_t = rng.randint(0, V, size=(B, T_l))
        c_m = np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64)
        r_m = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float64)

        loss_fn = SimPOLoss(beta=2.0, gamma=1.0, kl_weight=0.25)
        err_c, err_r, gc, gr = _central_finite_diff_gradcheck(loss_fn, c_l, c_t, c_m, r_l, r_t, r_m)
        assert err_c < 1e-5
        assert err_r < 1e-5
        assert np.all(gc[0, :1, :] == 0.0)
        assert np.all(gr[1, :1, :] == 0.0)

    @pytest.mark.parametrize(
        "ls,sft_w,kl_w",
        [
            (0.1, 0.2, 0.0),
            (0.1, 0.0, 0.15),
            (0.0, 0.25, 0.15),
            (0.12, 0.3, 0.2),
        ],
    )
    def test_gradcheck_all_regularizers_combined(self, ls, sft_w, kl_w):
        rng = np.random.RandomState(404)
        B, T_w, T_l, V = 2, 4, 5, 4
        c_l = rng.randn(B, T_w, V).astype(np.float64)
        r_l = rng.randn(B, T_l, V).astype(np.float64)
        c_t = rng.randint(0, V, size=(B, T_w))
        r_t = rng.randint(0, V, size=(B, T_l))
        # Varying lengths: c_lens=[1, 3], r_lens=[4, 2]
        c_m = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 1.0]], dtype=np.float64)
        r_m = np.array([[0.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0, 1.0]], dtype=np.float64)

        loss_fn = SimPOLoss(
            beta=2.0, gamma=1.0, label_smoothing=ls, sft_weight=sft_w, kl_weight=kl_w
        )
        err_c, err_r, _, _ = _central_finite_diff_gradcheck(loss_fn, c_l, c_t, c_m, r_l, r_t, r_m)
        assert err_c < 1e-5
        assert err_r < 1e-5

        # 2D input check vs 3D[0]
        loss_fn_2d = SimPOLoss(
            beta=2.0, gamma=1.0, label_smoothing=ls, sft_weight=sft_w, kl_weight=kl_w
        )
        loss_fn_3d = SimPOLoss(
            beta=2.0, gamma=1.0, label_smoothing=ls, sft_weight=sft_w, kl_weight=kl_w
        )
        l2 = loss_fn_2d.forward(c_l[0], c_t[0], c_m[0], r_l[0], r_t[0], r_m[0])
        l3 = loss_fn_3d.forward(
            c_l[:1], c_t[:1], c_m[:1], r_l[:1], r_t[:1], r_m[:1]
        )
        assert np.isclose(l2, l3, atol=1e-12)
        gc2, gr2 = loss_fn_2d.backward()
        gc3, gr3 = loss_fn_3d.backward()
        assert gc2.shape == (T_w, V)
        assert gr2.shape == (T_l, V)
        assert np.allclose(gc2, gc3[0], atol=1e-10)
        assert np.allclose(gr2, gr3[0], atol=1e-10)

    def test_gradcheck_extreme_u_numerical_stability(self):
        loss_fn = SimPOLoss(
            beta=2.0, gamma=20.0, label_smoothing=0.1, sft_weight=0.2, kl_weight=0.1
        )
        B, T, V = 2, 3, 4
        c_l_ext = np.full((B, T, V), -50.0, dtype=np.float64)
        c_l_ext[:, :, 1] = 50.0
        r_l_ext = np.full((B, T, V), 50.0, dtype=np.float64)
        r_l_ext[:, :, 0] = -50.0
        c_t = np.ones((B, T), dtype=int)
        r_t = np.zeros((B, T), dtype=int)
        mask = np.ones((B, T), dtype=np.float64)

        loss_val = loss_fn.forward(c_l_ext, c_t, mask, r_l_ext, r_t, mask)
        gc_ext, gr_ext = loss_fn.backward()
        assert np.isfinite(loss_val)
        assert np.all(np.isfinite(gc_ext))
        assert np.all(np.isfinite(gr_ext))

        # Moderate extreme logits +-10.0 where finite difference step h=1e-6 has signal
        rng = np.random.RandomState(505)
        c_l_mod = rng.uniform(-10.0, 10.0, size=(B, T, V))
        r_l_mod = rng.uniform(-10.0, 10.0, size=(B, T, V))
        err_c, err_r, _, _ = _central_finite_diff_gradcheck(
            loss_fn, c_l_mod, c_t, mask, r_l_mod, r_t, mask
        )
        assert err_c < 1e-5
        assert err_r < 1e-5


# ==============================================================================
# 4. Anti-Verbosity & Multi-Metric Calculation
# ==============================================================================

class TestSimPOV070AntiVerbosityAndMetrics:
    def test_length_normalized_reward_parity_under_disparity(self):
        loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
        B, V = 1, 5
        T_w, T_l = 3, 24

        c_l = np.zeros((B, T_w, V), dtype=np.float64)
        c_l[:, :, 0] = 2.0
        r_l = np.zeros((B, T_l, V), dtype=np.float64)
        r_l[:, :, 0] = 2.0

        c_t = np.zeros((B, T_w), dtype=int)
        r_t = np.zeros((B, T_l), dtype=int)
        c_m = np.ones((B, T_w), dtype=np.float64)
        r_m = np.ones((B, T_l), dtype=np.float64)

        loss_fn.forward(c_l, c_t, c_m, r_l, r_t, r_m)
        assert np.allclose(loss_fn.r_w, loss_fn.r_l, atol=1e-6)
        assert np.allclose(loss_fn.delta_r, 0.0, atol=1e-6)

    def test_concise_high_prob_chosen_beats_verbose_rejected_and_inverse(self):
        loss_fn = SimPOLoss(beta=2.0, gamma=0.5)
        V = 4

        # Case A: Concise high-prob chosen (|y_w|=3, p=0.8) vs verbose lower-prob rejected (|y_l|=20, p=0.4)
        c_l_a = np.zeros((1, 3, V), dtype=np.float64)
        c_l_a[:, :, 0] = np.log(12.0)  # p = 12 / (12 + 3) = 0.8
        r_l_a = np.zeros((1, 20, V), dtype=np.float64)
        r_l_a[:, :, 0] = np.log(2.0)   # p = 2 / (2 + 3) = 0.4
        loss_fn.forward(
            c_l_a, np.zeros((1, 3), dtype=int), np.ones((1, 3)),
            r_l_a, np.zeros((1, 20), dtype=int), np.ones((1, 20)),
        )
        assert loss_fn.last_metrics["mean_reward_chosen"] > loss_fn.last_metrics["mean_reward_rejected"]
        assert loss_fn.last_metrics["mean_margin"] > 0.0
        assert loss_fn.last_metrics["win_rate"] == 1.0

        # Case B: Longer high-quality chosen (|y_w|=16, p=0.85) vs terse low-quality rejected (|y_l|=2, p=0.4)
        # Unnormalized sum logp(chosen) = 16*log(0.85) = -2.60 < 2*log(0.4) = -1.83 (would fail without length norm!),
        # whereas length-normalized SimPO reward gives r_w > r_l.
        c_l_b = np.zeros((1, 16, V), dtype=np.float64)
        c_l_b[:, :, 0] = np.log(17.0)  # p = 17 / 20 = 0.85
        r_l_b = np.zeros((1, 2, V), dtype=np.float64)
        r_l_b[:, :, 0] = np.log(2.0)   # p = 2 / 5 = 0.40
        loss_fn.forward(
            c_l_b, np.zeros((1, 16), dtype=int), np.ones((1, 16)),
            r_l_b, np.zeros((1, 2), dtype=int), np.ones((1, 2)),
        )
        assert loss_fn.last_metrics["mean_reward_chosen"] > loss_fn.last_metrics["mean_reward_rejected"]
        assert loss_fn.last_metrics["mean_margin"] > 0.0
        assert loss_fn.last_metrics["win_rate"] == 1.0

    def test_last_metrics_perplexity_and_lengths(self):
        loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
        B, T_w, T_l, V = 2, 5, 6, 4
        # Uniform logits -> target prob = 1/V = 0.25 -> avg_logp = log(0.25) -> perplexity = 4.0
        c_l = np.zeros((B, T_w, V), dtype=np.float64)
        r_l = np.zeros((B, T_l, V), dtype=np.float64)
        c_t = np.zeros((B, T_w), dtype=int)
        r_t = np.ones((B, T_l), dtype=int)
        c_m = np.array([[0.0, 0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0]])  # lens=[2, 4] -> mean 3.0
        r_m = np.array([[0.0, 1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]])  # lens=[5, 3] -> mean 4.0

        loss_fn.forward(c_l, c_t, c_m, r_l, r_t, r_m)
        m = loss_fn.last_metrics
        assert m["avg_chosen_length"] == pytest.approx(3.0)
        assert m["avg_rejected_length"] == pytest.approx(4.0)
        assert m["perplexity"] == pytest.approx(float(V), abs=1e-6)
        assert m["mean_margin"] == pytest.approx(m["mean_reward_chosen"] - m["mean_reward_rejected"], abs=1e-12)


# ==============================================================================
# 5. Regularization Effects
# ==============================================================================

class TestSimPOV070RegularizationEffects:
    def test_regularization_prevents_margin_divergence(self, tokenizer, train_pairs):
        m_unreg = _make_tiny_model(seed=42)
        m_reg = _make_tiny_model(seed=42)

        res_unreg = train_simpo(
            m_unreg, tokenizer, train_pairs, num_steps=25, lr=5e-3, max_length=24
        )
        res_reg = train_simpo(
            m_reg,
            tokenizer,
            train_pairs,
            num_steps=25,
            lr=5e-3,
            max_length=24,
            label_smoothing=0.1,
            sft_weight=0.1,
            kl_weight=0.1,
        )

        assert res_reg["final_margin"] < res_unreg["final_margin"]
        assert res_reg["final_margin"] > res_reg["initial_margin"]
        assert res_reg["win_rate"] >= 0.5

    def test_sft_anchor_preserves_chosen_logp_and_perplexity(self, tokenizer, train_pairs):
        m_pure = _make_tiny_model(seed=7)
        m_sft = _make_tiny_model(seed=7)

        res_pure = train_simpo(
            m_pure, tokenizer, train_pairs, num_steps=15, lr=5e-3, max_length=24, sft_weight=0.0
        )
        res_sft = train_simpo(
            m_sft, tokenizer, train_pairs, num_steps=15, lr=5e-3, max_length=24, sft_weight=0.5
        )

        assert res_sft["perplexity"] <= res_pure["perplexity"] + 1e-6
        assert res_sft["mean_rewards_chosen"][-1] >= res_pure["mean_rewards_chosen"][-1] - 1e-6

    def test_label_smoothing_prevents_zero_loss_collapse(self):
        loss_unreg = SimPOLoss(beta=2.0, gamma=0.0, label_smoothing=0.0)
        loss_smooth = SimPOLoss(beta=2.0, gamma=0.0, label_smoothing=0.1)

        # Construct logits giving u = Delta r - 0 = 20.0
        B, T, V = 1, 2, 4
        c_l = np.zeros((B, T, V), dtype=np.float64)
        c_l[:, :, 0] = 20.0
        r_l = np.zeros((B, T, V), dtype=np.float64)
        r_l[:, :, 1] = 10.0
        c_t = np.zeros((B, T), dtype=int)
        r_t = np.zeros((B, T), dtype=int)
        mask = np.ones((B, T), dtype=np.float64)

        val_unreg = loss_unreg.forward(c_l, c_t, mask, r_l, r_t, mask)
        val_smooth = loss_smooth.forward(c_l, c_t, mask, r_l, r_t, mask)
        u_val = float(loss_smooth.u[0])
        assert u_val > 15.0
        assert val_unreg < 1e-6
        assert val_smooth >= 0.1 * u_val - 1e-6


# ==============================================================================
# 6. evaluate_simpo Contract
# ==============================================================================

class TestEvaluateSimPO:
    def test_eval_mode_restoration_and_dropout_determinism(self, tokenizer, val_pairs):
        model = _make_tiny_model(seed=42, dropout=0.5)
        loss_fn = SimPOLoss()

        # Start in train mode
        model.train()
        assert model.training is True
        assert model.blocks[0].ffn_dropout.training is True

        m1 = evaluate_simpo(model, loss_fn, val_pairs, tokenizer, max_length=24)
        assert model.training is True
        assert model.blocks[0].ffn_dropout.training is True

        m2 = evaluate_simpo(model, loss_fn, val_pairs, tokenizer, max_length=24)
        assert model.training is True
        assert m1["val_loss"] == pytest.approx(m2["val_loss"], abs=1e-12)

        # Start in eval mode
        model.eval()
        assert model.training is False
        assert model.blocks[0].ffn_dropout.training is False
        m3 = evaluate_simpo(model, loss_fn, val_pairs, tokenizer, max_length=24)
        assert model.training is False
        assert model.blocks[0].ffn_dropout.training is False
        assert m3["val_loss"] == pytest.approx(m1["val_loss"], abs=1e-12)

    def test_no_weight_or_grad_mutation(self, tokenizer, val_pairs):
        model = _make_tiny_model(seed=42, dropout=0.1)
        loss_fn = SimPOLoss(label_smoothing=0.1, sft_weight=0.1, kl_weight=0.05)

        # Seed non-zero dummy grads to verify evaluate_simpo does not zero or overwrite grads
        for i, (_, _, g) in enumerate(model.get_all_params_and_grads()):
            if g is not None:
                g[...] = float(i + 1) * 0.01

        snapshots = [
            (name, p.copy(), None if g is None else g.copy())
            for name, p, g in model.get_all_params_and_grads()
        ]

        evaluate_simpo(model, loss_fn, val_pairs, tokenizer, max_length=24)

        for (name, p_before, g_before), (_, p_after, g_after) in zip(
            snapshots, model.get_all_params_and_grads()
        ):
            assert np.array_equal(p_after, p_before), f"Weight mutated: {name}"
            if g_before is not None:
                assert np.array_equal(g_after, g_before), f"Grad mutated: {name}"

    def test_evaluate_simpo_all_keys_and_invariants(self, tokenizer, train_pairs):
        model = _make_tiny_model(seed=42)
        loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
        res = evaluate_simpo(model, loss_fn, train_pairs, tokenizer, max_length=24)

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
        assert set(res.keys()) == expected_keys
        assert res["val_perplexity"] >= 1.0
        assert 0.0 <= res["val_win_rate"] <= 1.0
        assert res["val_margin"] == pytest.approx(
            res["val_reward_chosen"] - res["val_reward_rejected"], abs=1e-12
        )

        # Micro-batched evaluation matches full-batch evaluation
        res_batched = evaluate_simpo(
            model, loss_fn, train_pairs, tokenizer, max_length=24, batch_size=2
        )
        for k in expected_keys:
            assert res_batched[k] == pytest.approx(res[k], abs=1e-6)

    def test_evaluate_simpo_input_formats(self, tokenizer, val_pairs):
        model = _make_tiny_model(seed=42)
        loss_fn = SimPOLoss()

        tuple_3 = [(d["prompt"], d["chosen"], d["rejected"]) for d in val_pairs]
        pretok = create_preference_dataset(val_pairs, tokenizer, max_length=24)

        r_dict = evaluate_simpo(model, loss_fn, val_pairs, tokenizer, max_length=24)
        r_tup3 = evaluate_simpo(model, loss_fn, tuple_3, tokenizer, max_length=24)
        r_pretok = evaluate_simpo(model, loss_fn, pretok, tokenizer=None, max_length=24)

        assert r_tup3["val_loss"] == pytest.approx(r_dict["val_loss"], abs=1e-6)
        assert r_tup3["val_margin"] == pytest.approx(r_dict["val_margin"], abs=1e-6)
        assert r_pretok["val_loss"] == pytest.approx(r_dict["val_loss"], abs=1e-6)
        assert r_pretok["val_margin"] == pytest.approx(r_dict["val_margin"], abs=1e-6)

        # 2-tuple (chosen, rejected) format also supported
        tuple_2 = [(d["chosen"], d["rejected"]) for d in val_pairs]
        r_tup2 = evaluate_simpo(model, loss_fn, tuple_2, tokenizer, max_length=24)
        assert np.isfinite(r_tup2["val_loss"])


# ==============================================================================
# 7. train_simpo Multi-Metric & Validation Split
# ==============================================================================

class TestTrainSimPOMultiMetricAndValSplit:
    def test_train_simpo_with_raw_and_pretokenized_val_data(
        self, tokenizer, train_pairs, val_pairs
    ):
        m1 = _make_tiny_model(seed=42)
        res_raw = train_simpo(
            m1,
            tokenizer,
            train_pairs,
            num_steps=6,
            max_length=24,
            label_smoothing=0.1,
            sft_weight=0.05,
            kl_weight=0.05,
            val_data=val_pairs,
            eval_every=2,
        )

        m2 = _make_tiny_model(seed=42)
        val_pretok = create_preference_dataset(val_pairs, tokenizer, max_length=24)
        res_pretok = train_simpo(
            m2,
            tokenizer,
            train_pairs,
            num_steps=6,
            max_length=24,
            label_smoothing=0.1,
            sft_weight=0.05,
            kl_weight=0.05,
            val_data=val_pretok,
            eval_every=2,
        )

        for res in (res_raw, res_pretok):
            assert res["val_steps"] == [2, 4, 6]
            for vk in (
                "val_losses",
                "val_win_rates",
                "val_margins",
                "val_perplexities",
                "val_avg_chosen_lengths",
                "val_avg_rejected_lengths",
                "val_rewards_chosen",
                "val_rewards_rejected",
            ):
                assert len(res[vk]) == 3
                assert all(np.isfinite(v) for v in res[vk])
            for tk in (
                "win_rates",
                "perplexities",
                "avg_chosen_lengths",
                "avg_rejected_lengths",
                "mean_rewards_chosen",
                "mean_rewards_rejected",
            ):
                assert len(res[tk]) == 6
                assert all(np.isfinite(v) for v in res[tk])
            # Verify train rewards_chosen matches train batch size (4), not val batch size (2)
            assert res["rewards_chosen"].shape == (len(train_pairs),)
            assert res["rewards_rejected"].shape == (len(train_pairs),)

        assert np.allclose(res_raw["val_losses"], res_pretok["val_losses"], atol=1e-6)

        # Tuple val_data also works seamlessly
        m3 = _make_tiny_model(seed=42)
        val_tuples = [(d["prompt"], d["chosen"], d["rejected"]) for d in val_pairs]
        res_tup = train_simpo(
            m3,
            tokenizer,
            train_pairs,
            num_steps=6,
            max_length=24,
            label_smoothing=0.1,
            sft_weight=0.05,
            kl_weight=0.05,
            val_data=val_tuples,
            eval_every=2,
        )
        assert np.allclose(res_tup["val_losses"], res_raw["val_losses"], atol=1e-6)

    def test_train_simpo_restores_train_mode_after_periodic_eval(
        self, tokenizer, train_pairs, val_pairs
    ):
        model = _make_tiny_model(seed=42, dropout=0.2)
        res = train_simpo(
            model,
            tokenizer,
            train_pairs,
            num_steps=4,
            max_length=24,
            val_data=val_pairs,
            eval_every=1,
        )
        assert model.training is True
        assert model.blocks[0].ffn_dropout.training is True
        assert res["val_steps"] == [1, 2, 3, 4]

    def test_train_simpo_without_val_data_clean_metrics(self, tokenizer, train_pairs):
        model = _make_tiny_model(seed=42)
        res = train_simpo(model, tokenizer, train_pairs, num_steps=3, max_length=24, val_data=None)

        assert len(res["perplexities"]) == 3
        assert len(res["avg_chosen_lengths"]) == 3
        assert len(res["avg_rejected_lengths"]) == 3
        assert len(res["win_rates"]) == 3
        assert "val_losses" not in res
        assert "val_steps" not in res

    def test_regularized_simpo_heldout_generalization(self, tokenizer, train_pairs, val_pairs):
        m_unreg = _make_tiny_model(seed=99)
        m_reg = _make_tiny_model(seed=99)

        res_unreg = train_simpo(
            m_unreg,
            tokenizer,
            train_pairs,
            num_steps=12,
            lr=5e-3,
            max_length=24,
            val_data=val_pairs,
            eval_every=4,
        )
        res_reg = train_simpo(
            m_reg,
            tokenizer,
            train_pairs,
            num_steps=12,
            lr=5e-3,
            max_length=24,
            label_smoothing=0.1,
            sft_weight=0.1,
            kl_weight=0.05,
            val_data=val_pairs,
            eval_every=4,
        )

        assert res_reg["val_steps"] == [4, 8, 12]
        assert res_reg["final_margin"] < res_unreg["final_margin"]
        assert all(np.isfinite(v) for v in res_reg["val_losses"])
        assert all(v >= 1.0 for v in res_reg["val_perplexities"])


# ==============================================================================
# 8. Regression Tests for Challenger Defects (M3B Iteration 2)
# ==============================================================================

class TestSimPOV070ChallengerRegressions:
    def test_train_simpo_mismatched_lengths_dropout_exact_gradients(self):
        class SpyOptimizer:
            def __init__(self, params_and_grads):
                self.params_and_grads = params_and_grads
                self.captured_grads = None

            def zero_grad(self):
                for _, _, g in self.params_and_grads:
                    if g is not None:
                        g.fill(0.0)

            def step(self):
                self.captured_grads = [
                    None if g is None else g.copy() for _, _, g in self.params_and_grads
                ]

        class SimpleTok:
            vocab_size = 32
            eos_token_id = 1
            pad_token_id = 0

        c_in = np.array([[1, 2, 3], [2, 3, 4]], dtype=np.int64)
        c_tg = np.array([[2, 3, 4], [3, 4, 5]], dtype=np.int64)
        c_mk = np.ones((2, 3), dtype=np.float32)

        r_in = np.array([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]], dtype=np.int64)
        r_tg = np.array([[2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7, 8]], dtype=np.int64)
        r_mk = np.ones((2, 6), dtype=np.float32)

        pretok = {
            "chosen_inputs": c_in,
            "chosen_targets": c_tg,
            "chosen_mask": c_mk,
            "rejected_inputs": r_in,
            "rejected_targets": r_tg,
            "rejected_mask": r_mk,
        }

        np.random.seed(123)
        m1 = MiniTransformer(
            vocab_size=32, d_model=16, n_head=2, n_kv_heads=2, n_layer=1,
            block_size=32, tie_weights=False, dropout=0.5,
        )
        np.random.seed(123)
        m2 = MiniTransformer(
            vocab_size=32, d_model=16, n_head=2, n_kv_heads=2, n_layer=1,
            block_size=32, tie_weights=False, dropout=0.5,
        )

        spy_opt = SpyOptimizer(m1.get_all_params_and_grads())
        np.random.seed(999)
        res = train_simpo(
            m1, SimpleTok(), pretok, optimizer=spy_opt, num_steps=1, beta=2.0, gamma=1.0
        )

        # Reference single coherent forward/backward with padded shorter sequence
        np.random.seed(999)
        m2.train()
        c_in_pad = np.pad(c_in, ((0, 0), (0, 3)), constant_values=0)
        c_tg_pad = np.pad(c_tg, ((0, 0), (0, 3)), constant_values=0)
        c_mk_pad = np.pad(c_mk, ((0, 0), (0, 3)), constant_values=0.0)
        comb_inp = np.concatenate([c_in_pad, r_in], axis=0)
        comb_logits = m2.forward(comb_inp)
        loss_fn = SimPOLoss(beta=2.0, gamma=1.0)
        ref_loss = loss_fn.forward(comb_logits[:2], c_tg_pad, c_mk_pad, comb_logits[2:], r_tg, r_mk)
        gc, gr = loss_fn.backward()
        m2.zero_grad()
        m2.backward(np.concatenate([gc, gr], axis=0))
        ref_grads = [None if g is None else g.copy() for _, _, g in m2.get_all_params_and_grads()]

        assert res["loss"] == pytest.approx(ref_loss, abs=1e-12)
        assert res["avg_chosen_length"] == pytest.approx(3.0, abs=1e-12)
        assert res["avg_rejected_length"] == pytest.approx(6.0, abs=1e-12)

        max_diff = max(
            float(np.max(np.abs(a - b)))
            for a, b in zip(spy_opt.captured_grads, ref_grads)
            if a is not None and b is not None
        )
        assert max_diff < 1e-12

        # With dropout=0.0, padded single-pass also matches unpadded separate forward/backward
        np.random.seed(123)
        m_nodrop_1 = MiniTransformer(
            vocab_size=32, d_model=16, n_head=2, n_kv_heads=2, n_layer=1,
            block_size=32, tie_weights=False, dropout=0.0,
        )
        np.random.seed(123)
        m_nodrop_2 = MiniTransformer(
            vocab_size=32, d_model=16, n_head=2, n_kv_heads=2, n_layer=1,
            block_size=32, tie_weights=False, dropout=0.0,
        )
        spy_nodrop = SpyOptimizer(m_nodrop_1.get_all_params_and_grads())
        res_nd = train_simpo(m_nodrop_1, None, pretok, optimizer=spy_nodrop, num_steps=1)

        m_nodrop_2.train()
        cl = m_nodrop_2.forward(c_in)
        rl = m_nodrop_2.forward(r_in)
        lf_nd = SimPOLoss()
        ref_loss_nd = lf_nd.forward(cl, c_tg, c_mk, rl, r_tg, r_mk)
        gc_nd, gr_nd = lf_nd.backward()
        m_nodrop_2.zero_grad()
        m_nodrop_2.backward(gr_nd)
        g_r = [0.0 if g is None else g.copy() for _, _, g in m_nodrop_2.get_all_params_and_grads()]
        _ = m_nodrop_2.forward(c_in)
        m_nodrop_2.zero_grad()
        m_nodrop_2.backward(gc_nd)
        g_c = [0.0 if g is None else g.copy() for _, _, g in m_nodrop_2.get_all_params_and_grads()]

        assert res_nd["loss"] == pytest.approx(ref_loss_nd, abs=1e-6)
        max_nd_diff = max(
            float(np.max(np.abs(a - (b + c))))
            for a, b, c in zip(spy_nodrop.captured_grads, g_c, g_r)
            if a is not None
        )
        assert max_nd_diff < 1e-6

    def test_create_preference_dataset_ndarray_prompts(self, tokenizer):
        # Multi-element np.ndarray prompt
        ds_multi = create_preference_dataset(
            [{"prompt": np.array([2, 3, 4]), "chosen": np.array([5, 6]), "rejected": np.array([7, 8])}],
            tokenizer,
        )
        assert ds_multi["chosen_inputs"].tolist() == [[2, 3, 4, 5]]
        assert ds_multi["chosen_targets"].tolist() == [[3, 4, 5, 6]]
        assert ds_multi["chosen_mask"].tolist() == [[0.0, 0.0, 1.0, 1.0]]

        # Single zero-element np.array([0]) prompt must NOT be dropped as falsy
        ds_zero = create_preference_dataset(
            [{"prompt": np.array([0]), "chosen": np.array([5, 6]), "rejected": np.array([7, 8])}],
            tokenizer,
        )
        assert ds_zero["chosen_inputs"].tolist() == [[0, 5]]
        assert ds_zero["chosen_targets"].tolist() == [[5, 6]]
        assert ds_zero["chosen_mask"].tolist() == [[1.0, 1.0]]

        # Empty np.array([]) prompt
        ds_empty = create_preference_dataset(
            [{"prompt": np.array([], dtype=np.int64), "chosen": np.array([5, 6]), "rejected": np.array([7, 8])}],
            tokenizer,
        )
        assert ds_empty["chosen_inputs"].tolist() == [[5]]
        assert ds_empty["chosen_targets"].tolist() == [[6]]
        assert ds_empty["chosen_mask"].tolist() == [[1.0]]

    def test_create_preference_dataset_single_tuple_of_lists_and_chatml(self, tokenizer):
        # Single 3-tuple of token ID lists -> batch size 1
        ds_tok3 = create_preference_dataset(([1, 2, 3], [4, 5], [6, 7]), tokenizer)
        assert ds_tok3["chosen_inputs"].shape == (1, 4)
        assert ds_tok3["chosen_inputs"].tolist() == [[1, 2, 3, 4]]
        assert ds_tok3["chosen_targets"].tolist() == [[2, 3, 4, 5]]
        assert ds_tok3["chosen_mask"].tolist() == [[0.0, 0.0, 1.0, 1.0]]

        # Single 3-tuple where prompt list has length 4 -> batch size 1 (previously raised ValueError)
        ds_tok3_len4 = create_preference_dataset(([1, 2, 3, 4], [5, 6], [7, 8]), tokenizer)
        assert ds_tok3_len4["chosen_inputs"].shape == (1, 5)

        # Single 2-tuple of token ID lists -> batch size 1
        ds_tok2 = create_preference_dataset(([4, 5, 6], [7, 8]), tokenizer)
        assert ds_tok2["chosen_inputs"].shape == (1, 2)

        # Single 3-tuple with ChatML message list -> batch size 1
        ds_chatml = create_preference_dataset(
            ([{"role": "user", "content": "hi"}], "ok", "bad"),
            tokenizer,
        )
        assert ds_chatml["chosen_inputs"].shape[0] == 1
        assert np.any(ds_chatml["chosen_mask"][0] == 0.0)
        assert np.any(ds_chatml["chosen_mask"][0] == 1.0)

        # Tuple-of-items sequences still unpack into multiple batch items
        ds_tup_items = create_preference_dataset(
            (("p1", "c1", "r1"), ("p2", "c2", "r2")), tokenizer
        )
        assert ds_tup_items["chosen_inputs"].shape[0] == 2

        ds_dict_tup = create_preference_dataset(
            ({"prompt": "p1", "chosen": "c1", "rejected": "r1"},
             {"prompt": "p2", "chosen": "c2", "rejected": "r2"}),
            tokenizer,
        )
        assert ds_dict_tup["chosen_inputs"].shape[0] == 2

        ds_list_tup = create_preference_dataset(
            (["c1", "r1"], ["c2", "r2"]), tokenizer
        )
        assert ds_list_tup["chosen_inputs"].shape[0] == 2

    def test_max_length_and_pretokenized_validation_and_truncation(self, tokenizer):
        sample = [{"prompt": "hi", "chosen": "ok", "rejected": "no"}]
        model = _make_tiny_model(seed=42)

        for bad_len in (0, -1, -10, True, False, 1.5):
            with pytest.raises(ValueError, match="max_length must be a positive integer"):
                create_preference_dataset(sample, tokenizer, max_length=bad_len)
            with pytest.raises(ValueError, match="max_length must be a positive integer"):
                evaluate_simpo(model, SimPOLoss(), sample, tokenizer, max_length=bad_len)
            with pytest.raises(ValueError, match="max_length must be a positive integer"):
                train_simpo(model, tokenizer, sample, num_steps=1, max_length=bad_len)

        # 1D pre-tokenized dict raises ValueError
        bad_1d = {
            "chosen_inputs": np.array([1, 2, 3]),
            "chosen_targets": np.array([2, 3, 4]),
            "chosen_mask": np.array([0.0, 1.0, 1.0]),
            "rejected_inputs": np.array([1, 2, 3]),
            "rejected_targets": np.array([2, 3, 4]),
            "rejected_mask": np.array([0.0, 1.0, 1.0]),
        }
        with pytest.raises(ValueError, match="must be 2D"):
            create_preference_dataset(bad_1d, tokenizer=None)

        # Batch / sequence shape mismatch raises ValueError
        bad_shape = {
            "chosen_inputs": np.ones((2, 4), dtype=np.int64),
            "chosen_targets": np.ones((2, 3), dtype=np.int64),
            "chosen_mask": np.ones((2, 4), dtype=np.float32),
            "rejected_inputs": np.ones((2, 4), dtype=np.int64),
            "rejected_targets": np.ones((2, 4), dtype=np.int64),
            "rejected_mask": np.ones((2, 4), dtype=np.float32),
        }
        with pytest.raises(ValueError, match="must match chosen_inputs"):
            create_preference_dataset(bad_shape, tokenizer=None)

        # Pre-tokenized T > max_length truncates safely without exceeding model.block_size
        long_c_mask = np.zeros((2, 60), dtype=np.float32)
        long_c_mask[:, -5:] = 1.0  # Prompt-heavy: response only in last 5 tokens
        long_r_mask = np.ones((2, 60), dtype=np.float32)
        long_pretok = {
            "chosen_inputs": np.ones((2, 60), dtype=np.int64),
            "chosen_targets": np.ones((2, 60), dtype=np.int64) * 2,
            "chosen_mask": long_c_mask,
            "rejected_inputs": np.ones((2, 60), dtype=np.int64),
            "rejected_targets": np.ones((2, 60), dtype=np.int64) * 3,
            "rejected_mask": long_r_mask,
        }

        trunc = create_preference_dataset(long_pretok, tokenizer=None, max_length=10)
        assert trunc["chosen_inputs"].shape == (2, 10)
        assert trunc["rejected_inputs"].shape == (2, 10)
        # Response tokens in prompt-heavy chosen must be preserved via tail slice [:, -10:]
        assert np.all(trunc["chosen_mask"].sum(axis=1) == 5.0)

        # evaluate_simpo and train_simpo clamp to model.block_size (48) without AssertionError
        eval_res = evaluate_simpo(model, SimPOLoss(), long_pretok, tokenizer=None)
        assert np.isfinite(eval_res["val_loss"])
        train_res = train_simpo(model, None, long_pretok, num_steps=1)
        assert np.isfinite(train_res["loss"])
        assert train_res["avg_chosen_length"] == pytest.approx(5.0)
