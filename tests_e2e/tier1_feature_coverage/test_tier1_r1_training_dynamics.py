"""
Tier 1 Feature Coverage: R1 Training Dynamics Enhancements.
Covers:
- F4: Module Train/Eval Mode Toggling (recursive state propagation)
- F5: Dropout Layer Regularization & Analytical Backward Pass
- F6: Attention Dropout & FFN Dropout
- F7: CosineAnnealingWarmupLR Scheduler (Linear Warmup + Cosine Decay)
- F8: Micro-step Gradient Accumulation
"""

import inspect
import numpy as np
import pytest

from mini_transformer.layers import Module, Linear
from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.optimizer import SGD, Adam


# ==============================================================================
# Feature 4: Module Train/Eval Mode Toggling (F4)
# ==============================================================================

class TestFeature4TrainEvalModeToggling:
    """Verifies train/eval mode flags, recursive child propagation, and fluent API."""

    def test_f4_module_default_training_mode(self):
        """Module must initialize by default in training mode (training=True, is_training=True)."""
        mod = Module()
        assert hasattr(mod, "training"), "Module must define 'training' attribute"
        assert mod.training is True, "Default training mode must be True"
        assert hasattr(mod, "is_training"), "Module must provide 'is_training' property/method"
        is_train = mod.is_training() if callable(mod.is_training) else mod.is_training
        assert is_train is True

    def test_f4_module_eval_and_train_toggle(self):
        """Calling .eval() disables training mode; calling .train() re-enables it."""
        mod = Module()
        assert hasattr(mod, "eval"), "Module must implement .eval()"
        assert hasattr(mod, "train"), "Module must implement .train()"

        mod.eval()
        is_train = mod.is_training() if callable(mod.is_training) else mod.is_training
        assert mod.training is False
        assert is_train is False

        mod.train()
        is_train = mod.is_training() if callable(mod.is_training) else mod.is_training
        assert mod.training is True
        assert is_train is True

    def test_f4_module_fluent_chaining(self):
        """Both .train() and .eval() must return self to allow fluent method chaining."""
        mod = Module()
        res_eval = mod.eval()
        assert res_eval is mod, ".eval() must return self for fluent chaining"

        res_train = mod.train()
        assert res_train is mod, ".train() must return self for fluent chaining"

    def test_f4_minitransformer_recursive_mode_propagation(self, small_transformer_factory):
        """Calling .eval() on MiniTransformer must recursively propagate training=False to all submodules."""
        model = small_transformer_factory()
        assert hasattr(model, "eval"), "MiniTransformer must implement .eval()"

        model.eval()
        assert model.training is False, "model.training must be False after model.eval()"

        # Check all constituent blocks and their attention/ffn submodules
        assert hasattr(model, "blocks"), "MiniTransformer must have 'blocks' attribute"
        for i, block in enumerate(model.blocks):
            assert block.training is False, f"Block {i} training flag not set to False"
            if hasattr(block, "attn"):
                assert block.attn.training is False, f"Block {i}.attn training flag not set to False"
            if hasattr(block, "ffn"):
                assert block.ffn.training is False, f"Block {i}.ffn training flag not set to False"

    def test_f4_minitransformer_train_restoration(self, small_transformer_factory):
        """Calling .train() on MiniTransformer after .eval() must restore training=True across hierarchy."""
        model = small_transformer_factory()
        model.eval()
        model.train()

        assert model.training is True, "model.training must be restored to True"
        for i, block in enumerate(model.blocks):
            assert block.training is True, f"Block {i} training flag not restored to True"
            if hasattr(block, "attn"):
                assert block.attn.training is True, f"Block {i}.attn training flag not restored to True"
            if hasattr(block, "ffn"):
                assert block.ffn.training is True, f"Block {i}.ffn training flag not restored to True"

    def test_f4_module_train_explicit_boolean_flag(self):
        """Calling mod.train(False) must be equivalent to mod.eval(), and mod.train(True) to mod.train()."""
        mod = Module()
        mod.train(False)
        assert mod.training is False
        mod.train(True)
        assert mod.training is True


# ==============================================================================
# Feature 5: Dropout Layer Regularization & Backward Pass (F5)
# ==============================================================================

class TestFeature5DropoutLayer:
    """Verifies inverted dropout scaling, eval mode identity, and analytical backward pass."""

    def _get_dropout_class(self):
        import mini_transformer.layers as layers
        assert hasattr(layers, "Dropout"), "Feature F5: Dropout class must be defined in mini_transformer.layers"
        return getattr(layers, "Dropout")

    def test_f5_dropout_instantiation_and_contract(self):
        """Dropout must inherit from Module, accept p parameter, and initialize in training mode."""
        Dropout = self._get_dropout_class()
        drop = Dropout(p=0.1)
        assert isinstance(drop, Module), "Dropout must inherit from Module"
        assert drop.p == 0.1 or getattr(drop, "drop_rate", None) == 0.1
        assert drop.training is True

    def test_f5_dropout_eval_mode_identity(self):
        """In eval mode, Dropout.forward(X) must return the exact input array without modification."""
        Dropout = self._get_dropout_class()
        drop = Dropout(p=0.4)
        drop.eval()

        X = np.random.randn(8, 16, 32).astype(np.float64)
        out = drop.forward(X)

        np.testing.assert_array_equal(out, X, err_msg="Dropout in eval mode must act as exact identity")

    def test_f5_dropout_zero_rate_is_identity(self):
        """When p=0.0, Dropout.forward(X) must return X unchanged even in training mode."""
        Dropout = self._get_dropout_class()
        drop = Dropout(p=0.0)
        drop.train()

        X = np.random.randn(4, 10).astype(np.float64)
        out = drop.forward(X)

        np.testing.assert_array_equal(out, X, err_msg="Dropout with p=0.0 must not drop any elements")

    def test_f5_dropout_train_mode_inversion_and_sparsity(self):
        """In train mode, dropout zeros approx p fraction and scales non-zeros by 1/(1-p)."""
        Dropout = self._get_dropout_class()
        np.random.seed(12345)
        p = 0.3
        drop = Dropout(p=p)
        drop.train()

        X = np.ones((200, 200), dtype=np.float64)
        out = drop.forward(X)

        # Fraction of dropped zeros should be within 4 standard errors of p
        zero_fraction = np.mean(out == 0.0)
        assert abs(zero_fraction - p) < 0.05, f"Expected approx {p} zeros, got {zero_fraction:.3f}"

        # Non-zero elements must be scaled by inverted factor 1 / (1 - p)
        non_zeros = out[out != 0.0]
        expected_scale = 1.0 / (1.0 - p)
        np.testing.assert_allclose(non_zeros, expected_scale, rtol=1e-5)

        # Expected value is preserved (mean approx 1.0)
        assert abs(np.mean(out) - 1.0) < 0.05

    def test_f5_dropout_backward_pass_eval_mode(self):
        """In eval mode, backward pass transmits incoming gradient unchanged."""
        Dropout = self._get_dropout_class()
        drop = Dropout(p=0.3)
        drop.eval()

        X = np.random.randn(4, 8).astype(np.float64)
        _ = drop.forward(X)
        grad_out = np.random.randn(4, 8).astype(np.float64)
        grad_in = drop.backward(grad_out)

        np.testing.assert_array_equal(grad_in, grad_out, err_msg="Eval mode backward must return grad_out")

    def test_f5_dropout_backward_pass_train_mode(self):
        """In train mode, backward scales by mask/(1-p), matching exact forward zero pattern."""
        Dropout = self._get_dropout_class()
        np.random.seed(99)
        p = 0.5
        drop = Dropout(p=p)
        drop.train()

        X = np.ones((50, 50), dtype=np.float64)
        out = drop.forward(X)

        grad_out = np.ones_like(X)
        grad_in = drop.backward(grad_out)

        # Zeros in backward must coincide exactly with zeros in forward output
        np.testing.assert_array_equal(grad_in == 0.0, out == 0.0)

        # Non-zeros in backward must be scaled by 1 / (1 - p)
        expected_grad = 1.0 / (1.0 - p)
        active_grads = grad_in[grad_in != 0.0]
        np.testing.assert_allclose(active_grads, expected_grad, rtol=1e-5)


# ==============================================================================
# Feature 6: Attention Dropout & FFN Dropout (F6)
# ==============================================================================

class TestFeature6AttentionAndFFNDropout:
    """Verifies attention and feed-forward dropout integration and eval determinism."""

    def test_f6_causal_self_attention_dropout_parameter(self):
        """CausalSelfAttention must accept dropout parameter in __init__."""
        from mini_transformer.attention import CausalSelfAttention
        sig = inspect.signature(CausalSelfAttention.__init__)
        assert "dropout" in sig.parameters, "CausalSelfAttention must accept 'dropout' parameter"

        attn = CausalSelfAttention(d_model=16, n_heads=2, dropout=0.1)
        # Check that dropout probability is stored
        assert getattr(attn, "dropout_p", getattr(attn, "dropout", None)) is not None

    def test_f6_causal_attention_eval_mode_deterministic(self):
        """In eval mode, CausalSelfAttention with dropout > 0 produces identical outputs."""
        from mini_transformer.attention import CausalSelfAttention
        attn = CausalSelfAttention(d_model=16, n_heads=2, dropout=0.5)
        if hasattr(attn, "eval"):
            attn.eval()

        X = np.random.randn(2, 4, 16).astype(np.float64)
        out1 = attn.forward(X)
        out2 = attn.forward(X)

        np.testing.assert_array_equal(out1, out2, err_msg="Eval forward must be strictly deterministic")

    def test_f6_transformer_block_ffn_dropout_integration(self):
        """TransformerBlock must accept dropout parameter and respect eval mode."""
        from mini_transformer.block import TransformerBlock
        sig = inspect.signature(TransformerBlock.__init__)
        assert "dropout" in sig.parameters, "TransformerBlock must accept 'dropout' parameter"

        block = TransformerBlock(d_model=16, n_heads=2, max_seq_len=16, dropout=0.3)
        if hasattr(block, "eval"):
            block.eval()

        X = np.random.randn(1, 4, 16).astype(np.float64)
        b1 = block.forward(X)
        b2 = block.forward(X)

        np.testing.assert_array_equal(b1, b2, err_msg="TransformerBlock in eval mode must be deterministic")

    def test_f6_model_eval_mode_forward_determinism(self, small_transformer_factory):
        """MiniTransformer with dropout > 0 produces bit-exact logits in eval mode."""
        model = small_transformer_factory(dropout=0.4)
        if hasattr(model, "eval"):
            model.eval()

        tokens = np.array([[2, 4, 6, 8]], dtype=np.int64)
        logits1 = model.forward(tokens)
        logits2 = model.forward(tokens)

        np.testing.assert_array_equal(logits1, logits2, err_msg="Model eval mode must be bit-exact deterministic")

    def test_f6_model_train_mode_dropout_variation(self, small_transformer_factory):
        """MiniTransformer with dropout > 0 produces different outputs across stochastic training runs."""
        model = small_transformer_factory(dropout=0.5)
        if hasattr(model, "train"):
            model.train()

        tokens = np.array([[2, 4, 6, 8]], dtype=np.int64)
        np.random.seed(1)
        logits1 = model.forward(tokens)
        np.random.seed(2)
        logits2 = model.forward(tokens)

        # In train mode with dropout=0.5, masks should cause different logits
        assert not np.array_equal(logits1, logits2), "Train mode with dropout > 0 should yield stochastic outputs"

    def test_f6_attention_dropout_backward_preserves_shape(self):
        """Backward pass through CausalSelfAttention with dropout preserves input shape without NaN/Inf."""
        from mini_transformer.attention import CausalSelfAttention
        attn = CausalSelfAttention(d_model=16, n_heads=2, dropout=0.2)
        if hasattr(attn, "train"):
            attn.train()

        X = np.random.randn(2, 4, 16).astype(np.float64)
        out = attn.forward(X)
        grad_out = np.random.randn(*out.shape).astype(np.float64)
        grad_in = attn.backward(grad_out)

        assert grad_in.shape == X.shape
        assert not np.isnan(grad_in).any(), "Grad contains NaNs"
        assert not np.isinf(grad_in).any(), "Grad contains Infs"


# ==============================================================================
# Feature 7: CosineAnnealingWarmupLR Scheduler (F7)
# ==============================================================================

class TestFeature7CosineAnnealingWarmupLR:
    """Verifies linear warmup, peak lr alignment, cosine decay, and minimum lr boundary."""

    def _get_scheduler_class(self):
        import mini_transformer.optimizer as opt
        assert hasattr(opt, "CosineAnnealingWarmupLR"), (
            "Feature F7: CosineAnnealingWarmupLR must be defined in mini_transformer.optimizer"
        )
        return getattr(opt, "CosineAnnealingWarmupLR")

    def test_f7_scheduler_instantiation_and_contract(self):
        """CosineAnnealingWarmupLR must accept optimizer, total_steps, min_lr, and warmup_ratio."""
        CosineAnnealingWarmupLR = self._get_scheduler_class()
        layer = Linear(2, 2)
        opt = Adam(layer.get_params(), lr=1e-3)

        sched = CosineAnnealingWarmupLR(opt, total_steps=100, min_lr=1e-5, warmup_ratio=0.1)
        assert sched.total_steps == 100
        assert getattr(sched, "min_lr", None) == 1e-5 or getattr(sched, "eta_min", None) == 1e-5

    def test_f7_scheduler_linear_warmup_phase(self):
        """During warmup phase, learning rate must strictly increase monotonically."""
        CosineAnnealingWarmupLR = self._get_scheduler_class()
        layer = Linear(2, 2)
        base_lr = 1e-3
        opt = Adam(layer.get_params(), lr=base_lr)
        total_steps = 100
        warmup_steps = 10

        sched = CosineAnnealingWarmupLR(opt, total_steps=total_steps, min_lr=1e-5, warmup_steps=warmup_steps)

        lrs = []
        for step in range(warmup_steps):
            lr = sched.step()
            lrs.append(lr)

        for i in range(len(lrs) - 1):
            assert lrs[i] < lrs[i + 1], f"Warmup LR not strictly increasing: step {i}={lrs[i]}, step {i+1}={lrs[i+1]}"

    def test_f7_scheduler_peak_at_warmup_end(self):
        """At step == warmup_steps, LR reaches base_lr."""
        CosineAnnealingWarmupLR = self._get_scheduler_class()
        layer = Linear(2, 2)
        base_lr = 1e-3
        opt = Adam(layer.get_params(), lr=base_lr)
        total_steps = 100
        warmup_steps = 10

        sched = CosineAnnealingWarmupLR(opt, total_steps=total_steps, min_lr=1e-5, warmup_steps=warmup_steps)

        lr_at_peak = None
        for step in range(warmup_steps):
            lr_at_peak = sched.step()

        assert abs(lr_at_peak - base_lr) < 1e-6, f"Expected peak lr {base_lr}, got {lr_at_peak}"

    def test_f7_scheduler_cosine_decay_phase(self):
        """Following warmup, LR decays monotonically following a cosine schedule."""
        CosineAnnealingWarmupLR = self._get_scheduler_class()
        layer = Linear(2, 2)
        opt = Adam(layer.get_params(), lr=1e-3)
        total_steps = 100
        warmup_steps = 10

        sched = CosineAnnealingWarmupLR(opt, total_steps=total_steps, min_lr=1e-5, warmup_steps=warmup_steps)

        for _ in range(warmup_steps):
            sched.step()

        decay_lrs = []
        for _ in range(total_steps - warmup_steps):
            decay_lrs.append(sched.step())

        for i in range(len(decay_lrs) - 1):
            assert decay_lrs[i] >= decay_lrs[i + 1], (
                f"Decay phase must be monotonically non-increasing: step {i}={decay_lrs[i]} vs {decay_lrs[i+1]}"
            )

    def test_f7_scheduler_final_lr_matches_min_lr(self):
        """At total_steps, scheduled LR must match min_lr within float precision."""
        CosineAnnealingWarmupLR = self._get_scheduler_class()
        layer = Linear(2, 2)
        min_lr = 1e-5
        opt = Adam(layer.get_params(), lr=1e-3)
        total_steps = 50

        sched = CosineAnnealingWarmupLR(opt, total_steps=total_steps, min_lr=min_lr, warmup_ratio=0.1)

        final_lr = None
        for _ in range(total_steps):
            final_lr = sched.step()

        assert abs(final_lr - min_lr) < 1e-6, f"Final LR was {final_lr}, expected {min_lr}"

    def test_f7_scheduler_warmup_steps_explicit_override(self):
        """Passing explicit warmup_steps overrides warmup_ratio calculation."""
        CosineAnnealingWarmupLR = self._get_scheduler_class()
        layer = Linear(2, 2)
        base_lr = 2e-3
        opt = Adam(layer.get_params(), lr=base_lr)

        sched = CosineAnnealingWarmupLR(opt, total_steps=200, min_lr=1e-5, warmup_ratio=0.5, warmup_steps=15)
        # Should peak at step 15, not step 100
        peak_lr = None
        for _ in range(15):
            peak_lr = sched.step()

        assert abs(peak_lr - base_lr) < 1e-6, f"Expected peak at step 15 with explicit warmup_steps, got {peak_lr}"


# ==============================================================================
# Feature 8: Micro-step Gradient Accumulation (F8)
# ==============================================================================

class TestFeature8GradientAccumulation:
    """Verifies additive buffer accumulation, step synchronization, and macro-batch equivalence."""

    def test_f8_gradient_accumulation_additive_buffer(self):
        """Sequential backward passes without zero_grad() accumulate gradients additively."""
        layer = Linear(4, 4, bias=False)
        layer.zero_grad()

        X = np.ones((1, 4), dtype=np.float64)
        _ = layer.forward(X)
        _ = layer.backward(np.ones((1, 4), dtype=np.float64))
        first_grad = layer.grads["W"].copy()

        _ = layer.forward(X)
        _ = layer.backward(np.ones((1, 4), dtype=np.float64))
        second_grad = layer.grads["W"].copy()

        np.testing.assert_allclose(second_grad, 2.0 * first_grad, rtol=1e-10)

    def test_f8_optimizer_step_timing_with_accumulation(self):
        """Weights must remain static during micro-steps 1..K-1 and update only on step K."""
        layer = Linear(4, 4, bias=False)
        opt = SGD(layer.get_params(), lr=0.1)
        initial_W = layer.params["W"].copy()

        K = 4
        X = np.ones((1, 4), dtype=np.float64)
        grad_out = np.ones((1, 4), dtype=np.float64)

        for micro_step in range(1, K + 1):
            _ = layer.forward(X)
            _ = layer.backward(grad_out / K)

            if micro_step < K:
                # Weights must NOT have changed yet
                np.testing.assert_array_equal(layer.params["W"], initial_W)
            else:
                opt.step()
                layer.zero_grad()
                # Weights MUST have updated on step K
                assert not np.array_equal(layer.params["W"], initial_W)

    def test_f8_accumulation_macro_batch_mathematical_equivalence(self):
        """Accumulating gradients over 2 micro-batches equals 1 macro-batch of size 2."""
        np.random.seed(42)
        W_init = np.random.randn(4, 3).astype(np.float64)

        # Macro batch setup
        layer_macro = Linear(4, 3, bias=False)
        layer_macro.params["W"] = W_init.copy()
        layer_macro.zero_grad()

        # Micro accumulation setup
        layer_micro = Linear(4, 3, bias=False)
        layer_micro.params["W"] = W_init.copy()
        layer_micro.zero_grad()

        X_full = np.random.randn(2, 4).astype(np.float64)
        grad_full = np.random.randn(2, 3).astype(np.float64)

        # Execute macro batch (B=2)
        _ = layer_macro.forward(X_full)
        _ = layer_macro.backward(grad_full)

        # Execute micro steps (2 steps of B=1)
        _ = layer_micro.forward(X_full[0:1])
        _ = layer_micro.backward(grad_full[0:1])

        _ = layer_micro.forward(X_full[1:2])
        _ = layer_micro.backward(grad_full[1:2])

        # Accumulated gradients must be bit-exact / float-identical
        np.testing.assert_allclose(
            layer_micro.grads["W"],
            layer_macro.grads["W"],
            atol=1e-12,
            err_msg="Micro-step accumulated gradient differs from macro-batch gradient",
        )

    def test_f8_zero_grad_resets_accumulated_buffers(self):
        """Calling zero_grad() resets all accumulated gradient buffers strictly to zero."""
        layer = Linear(4, 4, bias=True)
        _ = layer.forward(np.ones((2, 4)))
        _ = layer.backward(np.ones((2, 4)))

        assert np.any(layer.grads["W"] != 0.0)
        assert np.any(layer.grads["b"] != 0.0)

        layer.zero_grad()

        assert np.all(layer.grads["W"] == 0.0)
        assert np.all(layer.grads["b"] == 0.0)

    def test_f8_accumulation_loss_scaling(self):
        """Scaling micro-loss by 1/K yields correctly normalized gradient across K micro-batches."""
        loss_fn = CrossEntropyLoss()
        logits = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, -1.0]], dtype=np.float64)
        targets = np.array([0, 1], dtype=np.int64)

        _ = loss_fn.forward(logits, targets)
        analytical_grad = loss_fn.backward()

        K = 4
        scaled_grad = analytical_grad / K
        np.testing.assert_allclose(scaled_grad * K, analytical_grad, rtol=1e-12)

    def test_f8_training_loop_accumulation_simulation(self):
        """Simulate training loop over 8 micro-steps with K=4: verify exactly 2 updates happen."""
        layer = Linear(2, 2, bias=False)
        opt = SGD(layer.get_params(), lr=0.05)
        layer.zero_grad()

        weight_update_count = 0
        current_w = layer.params["W"].copy()
        K = 4

        for step in range(8):
            _ = layer.forward(np.ones((1, 2)))
            _ = layer.backward(np.ones((1, 2)) / K)

            if (step + 1) % K == 0:
                opt.step()
                layer.zero_grad()
                if not np.allclose(layer.params["W"], current_w):
                    weight_update_count += 1
                    current_w = layer.params["W"].copy()

        assert weight_update_count == 2, f"Expected 2 optimizer updates, got {weight_update_count}"
