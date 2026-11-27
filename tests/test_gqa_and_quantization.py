"""
Unit and Integration Test Suite for Milestone 2:
- Grouped-Query Attention (GQA) forward, backward, KVCache buffer reduction, and gradcheck.
- INT8 Post-Training Quantization, Dequantization, Checkpoint Persistence, and Compression.
"""

import os
import tempfile
import numpy as np
import pytest

from mini_transformer.attention import CausalSelfAttention, KVCache
from mini_transformer.block import TransformerBlock
from mini_transformer.model import MiniTransformer
from mini_transformer.quantization import quantize_weights, dequantize_weights
from mini_transformer.tokenizer import CharacterTokenizer, BPETokenizer
from mini_transformer.optimizer import Adam
from mini_transformer.loss import CrossEntropyLoss


def compute_relative_error(grad_analytic, grad_numeric, eps=1e-8):
    diff = np.linalg.norm(grad_analytic - grad_numeric)
    denom = max(np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric), eps)
    return diff / denom


# ==============================================================================
# 1. INT8 Quantization Core Unit Tests
# ==============================================================================
class TestQuantizationCore:
    def test_quantize_and_dequantize_shapes_and_dtypes(self):
        w = np.random.randn(64, 32).astype(np.float32) * 0.02
        w_int8, scales = quantize_weights(w)

        assert w_int8.shape == (64, 32)
        assert w_int8.dtype == np.int8
        assert scales.shape == (64,)
        assert scales.dtype == np.float32

        w_rec = dequantize_weights(w_int8, scales)
        assert w_rec.shape == (64, 32)
        assert w_rec.dtype == np.float32

    def test_quantize_zero_row(self):
        w = np.zeros((4, 8), dtype=np.float32)
        w[1, 2] = 0.5
        w_int8, scales = quantize_weights(w)

        # Row 0, 2, 3 have zero scale protected to 1.0
        assert scales[0] == 1.0
        assert scales[2] == 1.0
        assert scales[3] == 1.0
        assert np.all(w_int8[0] == 0)

        w_rec = dequantize_weights(w_int8, scales)
        assert np.allclose(w_rec[0], 0.0)

    def test_quantize_extreme_values(self):
        w = np.array([[-127.0, 127.0, 0.0], [-200.0, 100.0, 50.0]], dtype=np.float32)
        w_int8, scales = quantize_weights(w)

        assert np.all(w_int8 >= -127) and np.all(w_int8 <= 127)
        assert w_int8[0, 0] == -127
        assert w_int8[0, 1] == 127

    def test_quantize_invalid_dimension_raises(self):
        with pytest.raises(ValueError):
            quantize_weights(np.random.randn(32))

    def test_int8_roundtrip_accuracy_random_weights(self):
        np.random.seed(42)
        w = np.random.randn(128, 128).astype(np.float32) * 0.02
        w_int8, scales = quantize_weights(w)
        w_rec = dequantize_weights(w_int8, scales)

        mae = np.mean(np.abs(w - w_rec))
        rmse = np.sqrt(np.mean((w - w_rec) ** 2))
        rel_rmse = rmse / np.sqrt(np.mean(w ** 2))

        assert mae < 0.001, f"MAE too high: {mae}"
        assert rel_rmse < 0.01, f"Relative RMSE too high: {rel_rmse}"


# ==============================================================================
# 2. Checkpoint Persistence and INT8 Compression Tests
# ==============================================================================
class TestCheckpointPersistenceAndCompression:
    def test_unquantized_save_load_exact_backward_compatibility(self):
        np.random.seed(42)
        model = MiniTransformer(vocab_size=32, block_size=16, n_layer=2, n_head=2, d_model=16)
        x = np.random.randint(0, 32, size=(1, 8))
        orig_logits = model.forward(x)

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            tmp_path = f.name
        try:
            model.save(tmp_path, quantize_int8=False)
            reloaded = MiniTransformer(vocab_size=32, block_size=16, n_layer=2, n_head=2, d_model=16)
            reloaded.load(tmp_path)
            new_logits = reloaded.forward(x)

            diff = np.max(np.abs(orig_logits - new_logits))
            assert diff < 1e-12, f"Float checkpoint roundtrip differs: {diff}"
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_quantized_save_load_roundtrip_and_structure(self):
        np.random.seed(42)
        model = MiniTransformer(vocab_size=64, block_size=32, n_layer=2, n_head=4, d_model=32, tie_weights=True)
        x = np.random.randint(0, 64, size=(1, 16))
        orig_logits = model.forward(x)

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            tmp_path = f.name
        try:
            model.save(tmp_path, quantize_int8=True)
            data = np.load(tmp_path)

            # Check that 2D weight matrices are saved as _qint8 and _scale
            assert "param_tok_emb.W_qint8" in data.files or "param_tok_emb.w_qint8" in data.files
            assert "param_tok_emb.W_scale" in data.files or "param_tok_emb.w_scale" in data.files
            assert "param_blocks.0.attn.q_proj.W_qint8" in data.files or "param_blocks.0.attn.q_proj.w_qint8" in data.files
            assert "param_blocks.0.attn.q_proj.W_scale" in data.files or "param_blocks.0.attn.q_proj.w_scale" in data.files
            # Check that 1D params (e.g. ln_f.gamma) are unquantized
            assert "param_ln_f.gamma" in data.files

            # Reload into new instance
            reloaded = MiniTransformer(vocab_size=64, block_size=32, n_layer=2, n_head=4, d_model=32, tie_weights=True)
            reloaded.load(tmp_path)
            assert reloaded.lm_head.params["W"] is reloaded.tok_emb.params["W"]

            new_logits = reloaded.forward(x)
            max_diff = np.max(np.abs(orig_logits - new_logits))
            rel_diff = max_diff / np.max(np.abs(orig_logits))
            assert rel_diff < 0.02, f"Quantized logits differ too much: rel_diff={rel_diff}"
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_checkpoint_compression_ratio(self):
        np.random.seed(42)
        model = MiniTransformer(vocab_size=128, block_size=64, n_layer=4, n_head=4, d_model=64, d_ff=256)

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f_f:
            f_float = f_f.name
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f_q:
            f_quant = f_q.name

        try:
            model.save(f_float, quantize_int8=False)
            model.save(f_quant, quantize_int8=True)

            size_float = os.path.getsize(f_float)
            size_quant = os.path.getsize(f_quant)
            ratio = size_float / size_quant

            assert ratio >= 3.5, f"Compression ratio {ratio:.2f}x below 3.5x requirement"
        finally:
            if os.path.exists(f_float):
                os.remove(f_float)
            if os.path.exists(f_quant):
                os.remove(f_quant)

    def test_load_pretrained_with_quantized_bundle(self):
        np.random.seed(42)
        tok = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz ")
        model = MiniTransformer(vocab_size=tok.vocab_size, block_size=16, n_layer=2, n_head=2, d_model=16)

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            tmp_path = f.name
        try:
            model.save(tmp_path, tokenizer=tok, quantize_int8=True)
            loaded_model, loaded_tok = MiniTransformer.load_pretrained(tmp_path)

            assert isinstance(loaded_tok, CharacterTokenizer)
            assert loaded_tok.chars == tok.chars
            sample = loaded_model.generate(loaded_tok, prompt="abc", max_new_tokens=5, seed=42)
            assert isinstance(sample, str)
            assert sample.startswith("abc")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


# ==============================================================================
# 3. GQA Architecture, Equivalence, and Gradcheck Tests
# ==============================================================================
class TestGQAArchitecture:
    def test_gqa_projections_and_shapes(self):
        d_model, n_heads, n_kv_heads = 32, 4, 2
        d_k = d_model // n_heads  # 8
        attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads)

        assert attn.q_proj.params["W"].shape == (d_model, n_heads * d_k)
        assert attn.k_proj.params["W"].shape == (d_model, n_kv_heads * d_k)
        assert attn.v_proj.params["W"].shape == (d_model, n_kv_heads * d_k)
        assert attn.out_proj.params["W"].shape == (n_heads * d_k, d_model)

        X = np.random.randn(2, 6, d_model)
        out = attn.forward(X)
        assert out.shape == (2, 6, d_model)

    def test_gqa_invalid_divisibility_raises(self):
        with pytest.raises((AssertionError, ValueError)):
            CausalSelfAttention(d_model=32, n_heads=5, n_kv_heads=2)

    def test_gqa_mha_equivalence_when_kv_heads_equal_heads(self):
        np.random.seed(42)
        d_model, n_heads = 16, 2
        attn_mha = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=None)
        attn_gqa = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_heads)

        # Clone weights
        p_dict = {name: p for name, p, _ in attn_gqa.get_params()}
        for (name, p, _) in attn_mha.get_params():
            if name in p_dict:
                p_dict[name][...] = p

        X = np.random.randn(2, 4, d_model)
        out_mha = attn_mha.forward(X)
        out_gqa = attn_gqa.forward(X)

        assert np.allclose(out_mha, out_gqa, atol=1e-12)

    def test_gqa_kvcache_equivalence_full_context(self):
        np.random.seed(42)
        d_model, n_heads, n_kv_heads, seq_len = 16, 4, 2, 8
        d_k = d_model // n_heads
        attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads)

        X = np.random.randn(1, seq_len, d_model)
        cache = KVCache(batch_size=1, n_heads=n_kv_heads, max_len=seq_len, d_k=d_k)

        # Prefill first 3 tokens
        X_prompt = X[:, :3, :]
        out_prompt_cached, _ = attn.forward(X_prompt, past_kv=cache, use_cache=True)
        out_prompt_full = attn.forward(X_prompt)
        assert np.max(np.abs(out_prompt_cached - out_prompt_full)) < 1e-11

        # Step-by-step single token decode
        for t in range(3, seq_len):
            x_step = X[:, t:t + 1, :]
            out_step, _ = attn.forward(x_step, past_kv=cache, use_cache=True)
            out_full = attn.forward(X[:, :t + 1, :])
            diff = np.max(np.abs(out_step - out_full[:, t:t + 1, :]))
            assert diff < 1e-11, f"Mismatch at step t={t}: {diff}"

    def test_gqa_backward_gradcheck_analytical(self):
        np.random.seed(42)
        B, T, d_model, n_heads, n_kv_heads = 2, 3, 8, 4, 2
        X = np.random.randn(B, T, d_model)
        attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, bias=False)

        h = 1e-6
        out = attn.forward(X)
        grad_out = np.random.randn(*out.shape)
        attn.zero_grad()
        grad_X_analytic = attn.backward(grad_out)
        grad_Wk_analytic = attn.k_proj.grads["W"].copy()

        # Check input X grad
        grad_X_numeric = np.zeros_like(X)
        for b in range(B):
            for t in range(T):
                for d in range(d_model):
                    orig = X[b, t, d]
                    X[b, t, d] = orig + h
                    l_plus = np.sum(attn.forward(X) * grad_out)
                    X[b, t, d] = orig - h
                    l_minus = np.sum(attn.forward(X) * grad_out)
                    X[b, t, d] = orig
                    grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

        err_X = compute_relative_error(grad_X_analytic, grad_X_numeric)
        assert err_X < 1e-7, f"GQA X gradcheck failed: {err_X}"

        # Check W_k grad
        grad_Wk_numeric = np.zeros_like(attn.k_proj.params["W"])
        for i in range(attn.k_proj.params["W"].shape[0]):
            for j in range(attn.k_proj.params["W"].shape[1]):
                orig = attn.k_proj.params["W"][i, j]
                attn.k_proj.params["W"][i, j] = orig + h
                l_plus = np.sum(attn.forward(X) * grad_out)
                attn.k_proj.params["W"][i, j] = orig - h
                l_minus = np.sum(attn.forward(X) * grad_out)
                attn.k_proj.params["W"][i, j] = orig
                grad_Wk_numeric[i, j] = (l_plus - l_minus) / (2 * h)

        err_Wk = compute_relative_error(grad_Wk_analytic, grad_Wk_numeric)
        assert err_Wk < 1e-7, f"GQA W_k gradcheck failed: {err_Wk}"


# ==============================================================================
# 4. MiniTransformer GQA Integration Tests
# ==============================================================================
class TestMiniTransformerGQAIntegration:
    def test_minitransformer_gqa_forward_and_backward(self):
        np.random.seed(42)
        model = MiniTransformer(
            vocab_size=32,
            block_size=16,
            n_layer=2,
            n_head=4,
            d_model=32,
            n_kv_heads=2,
            use_rope=True,
        )
        x = np.random.randint(0, 32, size=(2, 8))
        logits = model.forward(x)
        assert logits.shape == (2, 8, 32)

        grad_logits = np.random.randn(*logits.shape)
        model.zero_grad()
        model.backward(grad_logits)

        # Check that gradients were accumulated on projection weights
        for b in model.blocks:
            assert np.linalg.norm(b.attn.q_proj.grads["W"]) > 0
            assert np.linalg.norm(b.attn.k_proj.grads["W"]) > 0
            assert np.linalg.norm(b.attn.v_proj.grads["W"]) > 0

    def test_minitransformer_gqa_training_step(self):
        np.random.seed(42)
        model = MiniTransformer(
            vocab_size=32,
            block_size=16,
            n_layer=2,
            n_head=4,
            d_model=32,
            n_kv_heads=2,
        )
        optimizer = Adam(model.get_all_params_and_grads(), lr=0.01)
        loss_fn = CrossEntropyLoss()

        x = np.random.randint(0, 32, size=(2, 8))
        targets = np.random.randint(0, 32, size=(2, 8))

        # Initial loss
        logits = model.forward(x)
        loss1 = loss_fn.forward(logits, targets)

        # Optimization step
        grad = loss_fn.backward()
        model.zero_grad()
        model.backward(grad)
        optimizer.step()

        # Next step loss
        logits2 = model.forward(x)
        loss2 = loss_fn.forward(logits2, targets)
        assert loss2 < loss1, f"Loss did not decrease after training step: {loss1} -> {loss2}"

    def test_minitransformer_gqa_generate_with_cache(self):
        np.random.seed(42)
        tok = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz ")
        model = MiniTransformer(
            vocab_size=tok.vocab_size,
            block_size=32,
            n_layer=2,
            n_head=4,
            d_model=32,
            n_kv_heads=2,
        )
        gen = model.generate_with_cache(tok, prompt="hello", max_new_tokens=10, seed=42)
        assert isinstance(gen, str)
        assert gen.startswith("hello")
        assert len(gen) > len("hello")
