"""
Unit and Numerical Gradient Checking Tests for Weight Tying (Parameter Sharing).
Validates:
- Object identity: tok_emb.params["W"] is lm_head.params["W"].
- Parameter count reduction: tied model has exactly vocab_size * d_model fewer parameters.
- Parameter list uniqueness: get_all_params_and_grads() includes W exactly once.
- Dual gradient accumulation w.r.t shared weights matches finite difference (< 1e-6).
- Optimizer step updates shared parameter buffer consistently.
- Standalone TiedLinear forward and backward analytical gradients vs numeric (< 1e-6).
- Model persistence roundtrip preserves weight tying and forward output bit-exactness.
"""

import os
import tempfile
import numpy as np
import pytest

from mini_transformer.layers import Embedding, TiedLinear
from mini_transformer.model import MiniTransformer
from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.optimizer import Adam, SGD


def compute_relative_error(grad_analytic: np.ndarray, grad_numeric: np.ndarray, eps: float = 1e-8) -> float:
    """Computes relative error: ||ga - gn|| / max(||ga|| + ||gn||, eps)."""
    diff = np.linalg.norm(grad_analytic - grad_numeric)
    denom = max(np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric), eps)
    return float(diff / denom)


class TestWeightTyingIdentityAndCount:
    def test_shared_parameter_object_identity(self):
        """tok_emb.params['W'] and lm_head.params['W'] point to the identical array object."""
        model = MiniTransformer(vocab_size=32, d_model=16, tie_weights=True)
        assert model.lm_head.params["W"] is model.tok_emb.params["W"]
        assert model.lm_head.grads["W"] is model.tok_emb.grads["W"]

    def test_parameter_count_reduction(self):
        """Tied model has exactly vocab_size * d_model fewer parameters than untied model."""
        vocab_size = 64
        d_model = 32
        model_untied = MiniTransformer(vocab_size=vocab_size, d_model=d_model, tie_weights=False)
        model_tied = MiniTransformer(vocab_size=vocab_size, d_model=d_model, tie_weights=True)

        params_untied = model_untied.count_parameters()
        params_tied = model_tied.count_parameters()

        expected_savings = vocab_size * d_model
        assert params_untied - params_tied == expected_savings

    def test_get_all_params_and_grads_uniqueness(self):
        """W appears exactly once in get_all_params_and_grads() so Adam updates it only once."""
        model = MiniTransformer(vocab_size=32, d_model=16, tie_weights=True)
        param_list = model.get_all_params_and_grads()

        w_names = [name for name, _, _ in param_list if "tok_emb.W" in name or "lm_head.W" in name]
        assert len(w_names) == 1
        assert w_names[0] == "tok_emb.W"


class TestTiedLinearLayer:
    def test_tied_linear_forward(self):
        """TiedLinear computes Y = X @ W.T where W is shape (vocab_size, d_model)."""
        vocab_size, d_model = 10, 8
        emb = Embedding(vocab_size, d_model)
        tied_head = TiedLinear(emb)

        X = np.random.randn(2, 3, d_model)
        out = tied_head.forward(X)

        expected = np.matmul(X, emb.params["W"].T)
        assert np.allclose(out, expected, atol=1e-12)

    def test_tied_linear_gradcheck_w_and_x(self):
        """Analytical gradients of TiedLinear w.r.t input X and shared weight W match numeric (< 1e-6)."""
        np.random.seed(51)
        B, T, d_model, vocab_size = 2, 2, 4, 6
        emb = Embedding(vocab_size, d_model)
        tied_head = TiedLinear(emb)
        X = np.random.randn(B, T, d_model)
        h = 1e-5

        out = tied_head.forward(X)
        grad_out = np.random.randn(*out.shape)
        tied_head.zero_grad()
        grad_X_analytic = tied_head.backward(grad_out)
        grad_W_analytic = emb.grads["W"].copy()

        # Check X
        grad_X_numeric = np.zeros_like(X)
        for b in range(B):
            for t in range(T):
                for d in range(d_model):
                    orig = X[b, t, d]
                    X[b, t, d] = orig + h
                    l_plus = np.sum(tied_head.forward(X) * grad_out)
                    X[b, t, d] = orig - h
                    l_minus = np.sum(tied_head.forward(X) * grad_out)
                    X[b, t, d] = orig
                    grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

        err_X = compute_relative_error(grad_X_analytic, grad_X_numeric)
        assert err_X < 1e-6, f"TiedLinear X grad check failed: err = {err_X}"

        # Check W
        param_W = emb.params["W"]
        grad_W_numeric = np.zeros_like(param_W)
        for v in range(vocab_size):
            for d in range(d_model):
                orig = param_W[v, d]
                param_W[v, d] = orig + h
                l_plus = np.sum(tied_head.forward(X) * grad_out)
                param_W[v, d] = orig - h
                l_minus = np.sum(tied_head.forward(X) * grad_out)
                param_W[v, d] = orig
                grad_W_numeric[v, d] = (l_plus - l_minus) / (2 * h)

        err_W = compute_relative_error(grad_W_analytic, grad_W_numeric)
        assert err_W < 1e-6, f"TiedLinear W grad check failed: err = {err_W}"


class TestDualGradientAccumulation:
    def test_dual_gradient_accumulation_matches_finite_difference(self):
        """
        Backpropagation through MiniTransformer with tie_weights=True accumulates
        both LM head and Embedding gradients into tok_emb.grads['W'].
        Finite difference perturbs the shared array and must match (< 1e-6).
        """
        np.random.seed(52)
        vocab_size = 8
        d_model = 8
        block_size = 6
        B, T = 2, 4

        model = MiniTransformer(
            vocab_size=vocab_size,
            block_size=block_size,
            n_layer=1,
            n_head=2,
            d_model=d_model,
            d_ff=16,
            activation="relu",
            tie_weights=True,
        )
        loss_fn = CrossEntropyLoss()

        X = np.random.randint(0, vocab_size, size=(B, T))
        Y = np.random.randint(0, vocab_size, size=(B, T))

        # Forward & analytical backward
        logits = model.forward(X)
        loss = loss_fn.forward(logits, Y)
        grad_logits = loss_fn.backward()
        model.zero_grad()
        model.backward(grad_logits)

        # Analytical accumulated gradient for tied matrix W
        grad_W_analytic = model.tok_emb.grads["W"].copy()

        # Numerical gradient for shared matrix W
        shared_W = model.tok_emb.params["W"]
        grad_W_numeric = np.zeros_like(shared_W)
        h = 1e-5

        for v in range(vocab_size):
            for d in range(d_model):
                orig = shared_W[v, d]
                # Perturb in-place (automatically updates both tok_emb and lm_head)
                shared_W[v, d] = orig + h
                l_plus = loss_fn.forward(model.forward(X), Y)
                shared_W[v, d] = orig - h
                l_minus = loss_fn.forward(model.forward(X), Y)
                shared_W[v, d] = orig
                grad_W_numeric[v, d] = (l_plus - l_minus) / (2 * h)

        err_W = compute_relative_error(grad_W_analytic, grad_W_numeric)
        assert err_W < 1e-6, f"Tied weights dual gradient check failed: err = {err_W}"

    def test_optimizer_step_synchronization(self):
        """Adam/SGD optimizer step updates shared matrix and both views stay synchronized."""
        np.random.seed(53)
        vocab_size = 12
        d_model = 8
        model = MiniTransformer(vocab_size=vocab_size, d_model=d_model, tie_weights=True)
        optimizer = Adam(model.get_all_params_and_grads(), lr=0.01)

        X = np.random.randint(0, vocab_size, size=(2, 4))
        loss_fn = CrossEntropyLoss()
        loss = loss_fn.forward(model.forward(X), X)
        model.zero_grad()
        model.backward(loss_fn.backward())

        # Step optimizer
        optimizer.step()

        # Shared pointer identity must still hold
        assert model.lm_head.params["W"] is model.tok_emb.params["W"]
        assert np.allclose(model.lm_head.params["W"], model.tok_emb.params["W"])


class TestWeightTyingPersistence:
    def test_save_and_load_tied_model(self):
        """Saving and loading pretrained tied model preserves parameter identity and forward outputs."""
        model = MiniTransformer(
            vocab_size=16,
            block_size=8,
            n_layer=1,
            n_head=2,
            d_model=16,
            tie_weights=True,
        )
        x = np.random.randint(0, 16, size=(1, 4))
        orig_logits = model.forward(x)

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            tmp_path = f.name

        try:
            model.save(tmp_path)
            loaded_model = MiniTransformer.load_pretrained(tmp_path)

            assert loaded_model.tie_weights is True
            assert loaded_model.lm_head.params["W"] is loaded_model.tok_emb.params["W"]

            loaded_logits = loaded_model.forward(x)
            assert np.allclose(orig_logits, loaded_logits, atol=1e-12)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
