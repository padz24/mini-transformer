"""
Unit and Integration Test Suite for LoRA Parameter-Efficient Fine-Tuning.
Fulfills Acceptance Criteria for Milestone 1 (LoRA PEFT):
1. Initialization and parameter dimensions
2. Step-0 base output identity (B=0 ensures base model preservation)
3. Numerical gradient checking (finite difference h=1e-5, relative error < 1e-5) for A, B, X
4. Base weight freezing verification during backward
5. Weight merge and unmerge invariance, output equivalence, and idempotency
6. Adapter save and load roundtrip (<50 KB size check)
7. Optimizer step (Adam, SGD) on a toy training task showing loss decrease and base weights strictly untouched
8. Text generation and KV-cache compatibility (model.generate, model.generate_with_cache)
9. Zero-regression verification
"""

import json
import os
import sys
import numpy as np
import pytest

from mini_transformer.layers import Linear
from mini_transformer.model import MiniTransformer
from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.optimizer import Adam, SGD
from mini_transformer.tokenizer import CharacterTokenizer
from mini_transformer.lora import (
    LoRALinear,
    apply_lora,
    get_lora_params_and_grads,
    save_adapter,
    load_adapter,
    merge_lora_weights,
    unmerge_lora_weights,
)


def compute_relative_error(grad_analytic: np.ndarray, grad_numeric: np.ndarray, eps: float = 1e-12) -> float:
    """
    Computes standard relative error metric:
    ||grad_analytic - grad_numeric|| / max(||grad_analytic|| + ||grad_numeric||, eps)
    """
    diff = np.linalg.norm(grad_analytic - grad_numeric)
    denom = max(np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric), eps)
    return float(diff / denom)


# =====================================================================
# 1. Initialization and Parameter Dimensions
# =====================================================================
class TestLoRAInitialization:
    def test_lora_dimensions_and_shapes(self):
        np.random.seed(42)
        d_in, d_out, r, alpha = 16, 32, 4, 8.0
        lora = LoRALinear(d_in, d_out, r=r, lora_alpha=alpha, bias=True)

        assert lora.d_in == d_in
        assert lora.d_out == d_out
        assert lora.r == r
        assert lora.lora_alpha == alpha
        assert lora.scaling == 2.0  # 8.0 / 4

        # Verify shapes
        assert lora.params["W"].shape == (d_in, d_out)
        assert lora.params["b"].shape == (d_out,)
        assert lora.params["lora_A"].shape == (d_in, r)
        assert lora.params["lora_B"].shape == (r, d_out)

        # Verify gradients are allocated with identical shapes
        assert lora.grads["W"].shape == (d_in, d_out)
        assert lora.grads["b"].shape == (d_out,)
        assert lora.grads["lora_A"].shape == (d_in, r)
        assert lora.grads["lora_B"].shape == (r, d_out)

        # Gradients must be initialized to all zeros
        assert np.all(lora.grads["W"] == 0.0)
        assert np.all(lora.grads["b"] == 0.0)
        assert np.all(lora.grads["lora_A"] == 0.0)
        assert np.all(lora.grads["lora_B"] == 0.0)

        # B must be initialized to strictly zeros (guaranteeing step-0 identity)
        assert np.all(lora.params["lora_B"] == 0.0)

        # A must be initialized with Gaussian std ~ 1 / sqrt(r) = 0.5
        assert not np.all(lora.params["lora_A"] == 0.0)
        std_expected = 1.0 / np.sqrt(r)
        # Check standard deviation is reasonably close for sample size
        large_lora = LoRALinear(100, 100, r=64, lora_alpha=64.0)
        actual_std = np.std(large_lora.params["lora_A"])
        expected_std = 1.0 / np.sqrt(64)  # 0.125
        assert np.isclose(actual_std, expected_std, rtol=0.2)

    def test_lora_no_bias_and_rank_zero(self):
        lora_nobias = LoRALinear(8, 12, r=2, bias=False)
        assert not lora_nobias.has_bias
        assert "b" not in lora_nobias.params

        # Rank zero edge case
        lora_r0 = LoRALinear(8, 12, r=0, bias=False)
        assert lora_r0.r == 0
        X = np.random.randn(2, 8).astype(np.float32)
        out = lora_r0.forward(X)
        assert out.shape == (2, 12)


# =====================================================================
# 2. Step-0 Base Output Identity (B=0)
# =====================================================================
class TestLoRAStep0Identity:
    def test_step0_identity_2d_and_3d(self):
        np.random.seed(123)
        d_in, d_out, r = 16, 24, 4
        base_linear = Linear(d_in, d_out, bias=True)
        lora = LoRALinear.from_linear(base_linear, r=r, lora_alpha=8.0)

        # 2D input (N, d_in)
        X_2d = np.random.randn(10, d_in).astype(np.float64)
        out_base_2d = base_linear.forward(X_2d)
        out_lora_2d = lora.forward(X_2d)
        np.testing.assert_allclose(out_base_2d, out_lora_2d, atol=1e-12)

        # 3D input (B, T, d_in)
        X_3d = np.random.randn(3, 8, d_in).astype(np.float64)
        out_base_3d = base_linear.forward(X_3d)
        out_lora_3d = lora.forward(X_3d)
        np.testing.assert_allclose(out_base_3d, out_lora_3d, atol=1e-12)

    def test_step0_identity_full_transformer_model(self):
        np.random.seed(42)
        model = MiniTransformer(
            vocab_size=30,
            block_size=16,
            n_layer=2,
            n_head=2,
            d_model=32,
            init_scale=0.02,
        )
        idx = np.array([[1, 5, 12, 18, 22]], dtype=np.int64)

        # Base forward pass
        logits_base = model.forward(idx)

        # Inject LoRA into q_proj and v_proj
        apply_lora(model, r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])

        # LoRA forward pass at step 0 (B=0)
        logits_lora = model.forward(idx)

        # Must be bit-for-bit identical
        np.testing.assert_allclose(logits_base, logits_lora, atol=1e-12)


# =====================================================================
# 3. Finite-Difference Numerical Gradient Checking
# =====================================================================
class TestLoRAGradientCheck:
    @pytest.mark.parametrize("input_shape", [(4, 6), (2, 3, 6)])
    def test_numerical_gradcheck_A_B_X(self, input_shape):
        np.random.seed(999)
        d_in = 6
        d_out = 8
        r = 3
        alpha = 6.0
        h = 1e-5

        lora = LoRALinear(d_in, d_out, r=r, lora_alpha=alpha, bias=True, dtype=np.float64)

        # Perturb B to non-zero values so gradients flow meaningfully through both A and B
        lora.params["lora_B"] = np.random.randn(r, d_out).astype(np.float64) * 0.1
        X = np.random.randn(*input_shape).astype(np.float64)

        # Loss function: L = 0.5 * sum(Y ** 2)
        # Analytical forward and backward
        Y = lora.forward(X)
        loss = 0.5 * np.sum(Y ** 2)
        grad_out = Y.copy()  # d(0.5 * Y^2) / dY = Y

        lora.zero_grad()
        grad_X_analytic = lora.backward(grad_out)
        grad_A_analytic = lora.grads["lora_A"].copy()
        grad_B_analytic = lora.grads["lora_B"].copy()

        # 1. Gradcheck for matrix A
        grad_A_numeric = np.zeros_like(lora.params["lora_A"])
        for i in range(d_in):
            for j in range(r):
                orig = lora.params["lora_A"][i, j]
                lora.params["lora_A"][i, j] = orig + h
                l_plus = 0.5 * np.sum(lora.forward(X) ** 2)
                lora.params["lora_A"][i, j] = orig - h
                l_minus = 0.5 * np.sum(lora.forward(X) ** 2)
                lora.params["lora_A"][i, j] = orig
                grad_A_numeric[i, j] = (l_plus - l_minus) / (2.0 * h)

        err_A = compute_relative_error(grad_A_analytic, grad_A_numeric)
        assert err_A < 1e-5, f"Gradcheck for matrix A failed: rel_err={err_A:.2e}"

        # 2. Gradcheck for matrix B
        grad_B_numeric = np.zeros_like(lora.params["lora_B"])
        for i in range(r):
            for j in range(d_out):
                orig = lora.params["lora_B"][i, j]
                lora.params["lora_B"][i, j] = orig + h
                l_plus = 0.5 * np.sum(lora.forward(X) ** 2)
                lora.params["lora_B"][i, j] = orig - h
                l_minus = 0.5 * np.sum(lora.forward(X) ** 2)
                lora.params["lora_B"][i, j] = orig
                grad_B_numeric[i, j] = (l_plus - l_minus) / (2.0 * h)

        err_B = compute_relative_error(grad_B_analytic, grad_B_numeric)
        assert err_B < 1e-5, f"Gradcheck for matrix B failed: rel_err={err_B:.2e}"

        # 3. Gradcheck for input X
        grad_X_numeric = np.zeros_like(X)
        it = np.nditer(X, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = X[idx]
            X[idx] = orig + h
            l_plus = 0.5 * np.sum(lora.forward(X) ** 2)
            X[idx] = orig - h
            l_minus = 0.5 * np.sum(lora.forward(X) ** 2)
            X[idx] = orig
            grad_X_numeric[idx] = (l_plus - l_minus) / (2.0 * h)
            it.iternext()

        err_X = compute_relative_error(grad_X_analytic, grad_X_numeric)
        assert err_X < 1e-5, f"Gradcheck for input X failed: rel_err={err_X:.2e}"


# =====================================================================
# 4. Base Weight Freezing Verification
# =====================================================================
class TestLoRABaseWeightFreezing:
    def test_base_weights_remain_strictly_zero_in_backward(self):
        np.random.seed(77)
        lora = LoRALinear(8, 12, r=4, lora_alpha=8.0, bias=True)
        # Give B non-zero weights
        lora.params["lora_B"] = np.random.randn(4, 12).astype(np.float32)

        X = np.random.randn(3, 8).astype(np.float32)
        out = lora.forward(X)
        grad_out = np.ones_like(out)

        lora.zero_grad()
        lora.backward(grad_out)

        # Adapter gradients must be accumulated
        assert not np.all(lora.grads["lora_A"] == 0.0)
        assert not np.all(lora.grads["lora_B"] == 0.0)

        # Base weights W and b MUST remain strictly 0.0
        assert np.all(lora.grads["W"] == 0.0)
        assert np.all(lora.grads["b"] == 0.0)


# =====================================================================
# 5. Weight Merge and Unmerge Invariance & Idempotency
# =====================================================================
class TestLoRAMergeUnmerge:
    def test_layer_merge_and_unmerge(self):
        np.random.seed(88)
        d_in, d_out, r = 10, 14, 4
        lora = LoRALinear(d_in, d_out, r=r, lora_alpha=8.0, bias=True, dtype=np.float64)

        # Set non-zero adapter weights
        lora.params["lora_B"] = np.random.randn(r, d_out).astype(np.float64) * 0.2
        orig_W = lora.params["W"].copy()
        X = np.random.randn(4, d_in).astype(np.float64)

        # Forward output before merge
        Y_unmerged = lora.forward(X)

        # Merge weights
        lora.merge_weights()
        assert lora.merged is True
        # Base weight W must have changed
        assert not np.array_equal(lora.params["W"], orig_W)

        # Forward output after merge must match unmerged output to high precision
        Y_merged = lora.forward(X)
        np.testing.assert_allclose(Y_merged, Y_unmerged, atol=1e-7)

        # Double merge error: calling merge again raises RuntimeError
        with pytest.raises(RuntimeError, match="already merged"):
            lora.merge_weights()

        # Calling backward on merged layer must raise RuntimeError
        with pytest.raises(RuntimeError, match="merged"):
            lora.backward(np.ones_like(Y_merged))

        # Unmerge weights
        lora.unmerge_weights()
        assert lora.merged is False
        # Base weight W must be exactly restored
        np.testing.assert_allclose(lora.params["W"], orig_W, atol=1e-12)

        # Forward output after unmerge must equal original unmerged output
        Y_restored = lora.forward(X)
        np.testing.assert_allclose(Y_restored, Y_unmerged, atol=1e-12)

        # Double unmerge error: calling unmerge again raises RuntimeError
        with pytest.raises(RuntimeError, match="not merged"):
            lora.unmerge_weights()

    def test_model_merge_and_unmerge(self):
        np.random.seed(55)
        model = MiniTransformer(
            vocab_size=20,
            block_size=12,
            n_layer=2,
            n_head=2,
            d_model=16,
        )
        apply_lora(model, r=2, lora_alpha=4.0, target_modules=["q_proj", "v_proj"])

        # Mutate some adapter weights
        for _, p, _ in get_lora_params_and_grads(model):
            p += np.random.randn(*p.shape) * 0.05

        idx = np.array([[2, 4, 6, 8]], dtype=np.int64)
        logits_unmerged = model.forward(idx)

        # Merge model weights
        merge_lora_weights(model)
        logits_merged = model.forward(idx)
        np.testing.assert_allclose(logits_merged, logits_unmerged, atol=1e-6)

        # Unmerge model weights
        unmerge_lora_weights(model)
        logits_restored = model.forward(idx)
        np.testing.assert_allclose(logits_restored, logits_unmerged, atol=1e-10)


# =====================================================================
# 6. Adapter Persistence (<50 KB)
# =====================================================================
class TestLoRAPersistence:
    def test_standalone_adapter_save_load(self, tmp_path):
        filepath = str(tmp_path / "standalone_adapter.npz")
        lora = LoRALinear(16, 32, r=4, lora_alpha=8.0, bias=True)
        lora.params["lora_B"] = np.random.randn(4, 32).astype(np.float32) * 0.1

        # Save adapter
        save_adapter(lora, filepath)

        # Verify file size is far below 50 KB
        file_size = os.path.getsize(filepath)
        assert file_size < 50 * 1024, f"Adapter file size {file_size} exceeds 50 KB"

        # Load into fresh layer
        new_lora = LoRALinear(16, 32, r=4, lora_alpha=8.0, bias=True)
        load_adapter(new_lora, filepath)

        np.testing.assert_allclose(new_lora.params["lora_A"], lora.params["lora_A"], atol=1e-6)
        np.testing.assert_allclose(new_lora.params["lora_B"], lora.params["lora_B"], atol=1e-6)

        # Forward output equivalence
        X = np.random.randn(2, 16).astype(np.float32)
        new_lora.params["W"] = lora.params["W"].copy()
        if lora.has_bias:
            new_lora.params["b"] = lora.params["b"].copy()
        np.testing.assert_allclose(new_lora.forward(X), lora.forward(X), atol=1e-6)

    def test_model_adapter_save_load(self, tmp_path):
        filepath = str(tmp_path / "model_adapter.npz")
        model = MiniTransformer(
            vocab_size=20,
            block_size=12,
            n_layer=2,
            n_head=2,
            d_model=16,
        )
        apply_lora(model, r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])

        # Mutate adapter weights
        for _, p, _ in get_lora_params_and_grads(model):
            p += np.random.randn(*p.shape) * 0.05

        # Save model adapter
        save_adapter(model, filepath)

        # Verify file size < 50 KB
        file_size = os.path.getsize(filepath)
        assert file_size < 50 * 1024, f"Model adapter file size {file_size} exceeds 50 KB"

        # Create fresh model with same base architecture
        fresh_model = MiniTransformer(
            vocab_size=20,
            block_size=12,
            n_layer=2,
            n_head=2,
            d_model=16,
        )
        # Copy base weights by name to ensure identical base model
        fresh_params = {name: p for name, p, _ in fresh_model.get_all_params_and_grads()}
        for name, p, _ in model.get_all_params_and_grads():
            if name in fresh_params:
                fresh_params[name][:] = p[:]

        # Load adapter (should auto-apply LoRA if not present)
        load_adapter(fresh_model, filepath)

        # Verify logits match exactly
        idx = np.array([[1, 3, 5, 7]], dtype=np.int64)
        np.testing.assert_allclose(fresh_model.forward(idx), model.forward(idx), atol=1e-6)


# =====================================================================
# 7. Optimizer Step (Adam, SGD) & Base Weights Strictly Untouched
# =====================================================================
class TestLoRAOptimizerTraining:
    def test_lora_training_with_adam_and_frozen_base(self):
        np.random.seed(42)
        model = MiniTransformer(
            vocab_size=24,
            block_size=16,
            n_layer=2,
            n_head=2,
            d_model=32,
            d_ff=64,
            tie_weights=True,
        )

        # Record pre-training snapshot of every base weight in the model
        initial_base_weights = {
            name: p.copy() for name, p, _ in model.get_all_params_and_grads()
        }
        total_param_count = sum(p.size for _, p, _ in model.get_all_params_and_grads())

        # Apply LoRA
        apply_lora(model, r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])
        lora_params = get_lora_params_and_grads(model)
        lora_param_count = sum(p.size for _, p, _ in lora_params)

        # Parameter efficiency check: trainable LoRA parameters must be < 15% of total
        param_ratio = lora_param_count / total_param_count
        assert param_ratio < 0.15, f"LoRA parameter ratio {param_ratio:.2%} exceeds 15%"

        # Set up Adam with non-zero weight decay
        # Note: weight_decay > 0 is crucial to verify base weights are NOT in the optimizer
        optimizer = Adam(lora_params, lr=0.03, weight_decay=0.01)
        loss_fn = CrossEntropyLoss()

        # Synthetic next-token prediction task
        X = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int64)
        targets = np.array([[2, 3, 4, 5, 6, 7, 8, 9]], dtype=np.int64)

        initial_loss = None
        final_loss = None

        for step in range(15):
            logits = model.forward(X)
            loss = loss_fn.forward(logits, targets)
            if step == 0:
                initial_loss = loss
            final_loss = loss

            grad_logits = loss_fn.backward()
            model.zero_grad()
            model.backward(grad_logits)
            optimizer.step()

        # Loss must decrease
        assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss:.4f} -> {final_loss:.4f}"

        # LoRA adapter parameters must have changed
        adapter_changed = any(
            not np.all(p == 0.0) for name, p, _ in lora_params if "lora_B" in name
        )
        assert adapter_changed, "LoRA B matrices were not updated"

        # CRITICAL VERIFICATION: Base weights MUST remain strictly bitwise identical!
        for name, initial_p in initial_base_weights.items():
            # Find current weight in model
            cur_p = None
            for cur_name, p, _ in model.get_all_params_and_grads():
                if cur_name == name:
                    cur_p = p
                    break
            assert cur_p is not None, f"Parameter {name} missing from model"
            assert np.array_equal(cur_p, initial_p), f"Base weight {name} was modified during training!"

    def test_lora_training_with_sgd(self):
        np.random.seed(101)
        model = MiniTransformer(
            vocab_size=20,
            block_size=12,
            n_layer=2,
            n_head=2,
            d_model=16,
        )
        apply_lora(model, r=2, lora_alpha=4.0, target_modules=["q_proj", "v_proj"])
        lora_params = get_lora_params_and_grads(model)

        optimizer = SGD(lora_params, lr=0.05, momentum=0.9)
        loss_fn = CrossEntropyLoss()

        X = np.array([[2, 4, 6, 8]], dtype=np.int64)
        targets = np.array([[4, 6, 8, 10]], dtype=np.int64)

        loss_0 = None
        loss_f = None
        for step in range(10):
            logits = model.forward(X)
            loss = loss_fn.forward(logits, targets)
            if step == 0:
                loss_0 = loss
            loss_f = loss
            grad_logits = loss_fn.backward()
            model.zero_grad()
            model.backward(grad_logits)
            optimizer.step()

        assert loss_f < loss_0


# =====================================================================
# 8. Text Generation & KV-Cache Compatibility
# =====================================================================
class TestLoRATextGeneration:
    def test_generation_and_kv_cache(self):
        chars = list("abcdefghijklmnopqrstuvwxyz ")
        tokenizer = CharacterTokenizer(chars=chars)
        model = MiniTransformer(
            vocab_size=len(tokenizer.chars),
            block_size=32,
            n_layer=2,
            n_head=2,
            d_model=32,
        )
        apply_lora(model, r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])

        # 1. Standard autoregressive generation
        out_gen = model.generate(tokenizer, prompt="hello", max_new_tokens=5, seed=42)
        assert isinstance(out_gen, str)
        assert out_gen.startswith("hello")
        assert len(out_gen) >= 5

        # 2. KV-cache accelerated generation
        out_cache = model.generate_with_cache(
            tokenizer, prompt="hello", max_new_tokens=5, seed=42
        )
        assert isinstance(out_cache, str)
        assert out_cache.startswith("hello")

        # 3. KV-cache streaming generator
        stream_chunks = list(
            model.generate_with_cache(
                tokenizer, prompt="hello", max_new_tokens=4, stream=True, seed=42
            )
        )
        assert len(stream_chunks) > 0

        # 4. Merged inference generation
        merge_lora_weights(model)
        out_merged = model.generate_with_cache(
            tokenizer, prompt="hello", max_new_tokens=5, seed=42
        )
        assert isinstance(out_merged, str)
        unmerge_lora_weights(model)


# =====================================================================
# 9. Zero-Regression and Target Module Flexibility
# =====================================================================
class TestLoRAZeroRegression:
    def test_apply_lora_selective_target_modules(self):
        model = MiniTransformer(
            vocab_size=20,
            block_size=12,
            n_layer=2,
            n_head=2,
            d_model=16,
        )
        # Target only q_proj
        apply_lora(model, r=4, lora_alpha=8.0, target_modules=["q_proj"])

        for block in model.blocks:
            assert isinstance(block.attn.q_proj, LoRALinear)
            assert not isinstance(block.attn.k_proj, LoRALinear)
            assert not isinstance(block.attn.v_proj, LoRALinear)
            assert not isinstance(block.attn.out_proj, LoRALinear)

    def test_apply_lora_all_projections_and_ffn(self):
        model = MiniTransformer(
            vocab_size=20,
            block_size=12,
            n_layer=2,
            n_head=2,
            d_model=16,
            activation="relu",
        )
        apply_lora(
            model,
            r=2,
            lora_alpha=4.0,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        )

        for block in model.blocks:
            assert isinstance(block.attn.q_proj, LoRALinear)
            assert isinstance(block.attn.k_proj, LoRALinear)
            assert isinstance(block.attn.v_proj, LoRALinear)
            assert isinstance(block.attn.out_proj, LoRALinear)
            assert isinstance(block.ffn.fc1, LoRALinear)
            assert isinstance(block.ffn.fc2, LoRALinear)

        lora_params = get_lora_params_and_grads(model)
        # 2 blocks * (4 attn + 2 ffn) * 2 matrices (A and B) = 24 adapter tensors
        assert len(lora_params) == 24
