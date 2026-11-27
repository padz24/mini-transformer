"""
Unit and Integration Tests for v0.7.0 Weight Quantization (Milestone M2):
1. quantize_weights_int4 / dequantize_weights_int4 (1D/2D/3D/0D, odd cols, non-multiple
   of group_size, odd group_size, zero rows/groups, zero-element tensors, error paths).
2. QuantizedLinear (INT8/INT4, bias=True/False, no persistent FP32/FP64 W, memory_bytes,
   forward fidelity, backward grad_X correctness).
3. quantize_model (default & custom target_modules, SwiGLU & FeedForward stale-alias cleanup,
   tie_weights=True preservation, generate() / generate_with_cache(), perplexity/logit parity).
"""

import numpy as np
import pytest

from mini_transformer.layers import Linear, SwiGLU, TiedLinear
from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.model import MiniTransformer
from mini_transformer.quantization import (
    QuantizedLinear,
    dequantize_weights,
    dequantize_weights_int4,
    quantize_model,
    quantize_weights,
    quantize_weights_int4,
)
from mini_transformer.tokenizer import CharacterTokenizer


class TestInt4Quantization:
    @pytest.mark.parametrize(
        "shape,group_size",
        [
            ((64, 64), 32),
            ((17, 33), 32),      # odd cols, non-multiple of group_size
            ((12, 50), 32),      # non-multiple of group_size
            ((9, 7), 3),         # odd cols & odd group_size
            ((1, 15), 4),        # single row, odd cols
            ((45,), 16),         # 1D vector, odd length
            ((3, 5, 19), 8),     # 3D tensor, odd last dim
            ((), 4),             # 0-D scalar
        ],
    )
    def test_int4_roundtrip_shapes_and_bounded_error(self, shape, group_size):
        rng = np.random.default_rng(123)
        w = (rng.standard_normal(shape) * 0.25).astype(np.float32)

        packed, scales, orig_shape = quantize_weights_int4(w, group_size=group_size)
        assert packed.dtype == np.uint8
        assert scales.dtype == np.float32
        assert orig_shape == shape

        w_rec = dequantize_weights_int4(packed, scales, orig_shape, group_size=group_size)
        assert w_rec.dtype == np.float32
        assert w_rec.shape == shape
        assert np.all(np.isfinite(w_rec))

        if w.size > 0:
            max_abs = float(np.max(np.abs(w)))
            max_err = float(np.max(np.abs(w - w_rec)))
            # Step size is scale = group_max / 7.0; max rounding error <= 0.5 * step + fp32 eps
            assert max_err <= (max_abs / 14.0) + 1e-4

    def test_int4_zero_rows_groups_and_empty_tensors(self):
        w = np.zeros((4, 37), dtype=np.float32)
        w[1, 3] = 0.7
        w[2, 35] = -1.4
        packed, scales, orig_shape = quantize_weights_int4(w, group_size=16)
        assert np.all(np.isfinite(scales))
        assert np.all(scales > 0.0)

        w_rec = dequantize_weights_int4(packed, scales, orig_shape, group_size=16)
        assert np.all(np.isfinite(w_rec))
        assert np.allclose(w_rec[0], 0.0)
        assert np.allclose(w_rec[3], 0.0)
        assert np.isclose(w_rec[1, 3], 0.7, atol=1e-5)
        assert np.isclose(w_rec[2, 35], -1.4, atol=1e-5)

        for empty_shape in [(0, 16), (4, 0), (0, 0), (0,)]:
            empty = np.zeros(empty_shape, dtype=np.float32)
            p_e, s_e, o_e = quantize_weights_int4(empty, group_size=32)
            rec_e = dequantize_weights_int4(p_e, s_e, o_e, group_size=32)
            assert rec_e.shape == empty_shape
            assert rec_e.dtype == np.float32

    def test_int4_memory_packing_ratio(self):
        rng = np.random.default_rng(7)
        w = rng.standard_normal((256, 256)).astype(np.float32) * 0.02
        packed, scales, _ = quantize_weights_int4(w, group_size=32)
        raw_bytes = w.nbytes
        quant_bytes = packed.nbytes + scales.nbytes
        ratio = raw_bytes / quant_bytes
        # 256*256*4 = 262144; packed=32768 + scales=8192 -> 40960 -> ~6.4x
        assert ratio >= 6.0, f"Expected >= 6.0x packing ratio vs float32, got {ratio:.2f}x"

    def test_int4_invalid_inputs_raise_value_error(self):
        w = np.ones((4, 8), dtype=np.float32)
        with pytest.raises(ValueError):
            quantize_weights_int4(w, group_size=0)
        with pytest.raises(ValueError):
            quantize_weights_int4(w, group_size=-4)
        with pytest.raises(ValueError):
            quantize_weights_int4(w, group_size=True)

        packed, scales, _ = quantize_weights_int4(w, group_size=4)
        with pytest.raises(ValueError):
            dequantize_weights_int4(packed, scales, (4, 10), group_size=4)
        with pytest.raises(ValueError):
            dequantize_weights_int4(packed, scales[:, :1], (4, 8), group_size=4)
        with pytest.raises(ValueError):
            dequantize_weights_int4(packed, scales, (4, -8), group_size=4)


class TestQuantizedLinear:
    @pytest.mark.parametrize("bits", [8, 4])
    @pytest.mark.parametrize("bias", [True, False])
    def test_from_linear_no_persistent_fp_weights_and_memory_savings(self, bits, bias):
        np.random.seed(42)
        lin = Linear(64, 96, bias=bias, init_scale=0.05)
        if bias:
            lin.params["b"] = np.random.randn(96) * 0.1

        ql = QuantizedLinear.from_linear(lin, bits=bits, group_size=32)

        assert "W" not in ql.params
        assert ql.grads == {}
        for k, v in ql.__dict__.items():
            if isinstance(v, np.ndarray):
                assert v.shape != (64, 96) or v.dtype not in (np.float32, np.float64)

        orig_bytes = lin.params["W"].nbytes + (lin.params["b"].nbytes if bias else 0)
        q_bytes = ql.memory_bytes()
        assert q_bytes < orig_bytes
        if bits == 8:
            assert orig_bytes / q_bytes >= 7.0  # float64 (8B) -> int8 (1B)
        else:
            assert orig_bytes / q_bytes >= 10.0  # float64 (8B) -> packed int4 (0.5B) + scales

        x = np.random.randn(2, 5, 64)
        y_ref = lin.forward(x)
        y_q = ql.forward(x)
        assert y_q.shape == (2, 5, 96)
        assert y_q.dtype == np.float32

        cos_sim = float(np.dot(y_ref.ravel(), y_q.ravel()) / (np.linalg.norm(y_ref) * np.linalg.norm(y_q)))
        assert cos_sim > (0.999 if bits == 8 else 0.985)

        grad_out = np.random.randn(2, 5, 96)
        grad_x_ref = lin.backward(grad_out)
        grad_x_q = ql.backward(grad_out)
        assert grad_x_q.shape == x.shape
        cos_grad = float(np.dot(grad_x_ref.ravel(), grad_x_q.ravel()) / (np.linalg.norm(grad_x_ref) * np.linalg.norm(grad_x_q)))
        assert cos_grad > (0.999 if bits == 8 else 0.985)

    def test_from_linear_rejects_tied_linear(self):
        model = MiniTransformer(vocab_size=32, block_size=16, n_layer=1, n_head=2, d_model=16, tie_weights=True)
        assert isinstance(model.lm_head, TiedLinear)
        with pytest.raises(ValueError, match="TiedLinear"):
            QuantizedLinear.from_linear(model.lm_head, bits=8)

    def test_int4_direct_init_decodes_to_zeros_and_dequantize_0d_scales_raises(self):
        ql = QuantizedLinear(16, 16, bits=4, group_size=8, bias=False)
        assert np.all(ql.W_q == 0x88)
        w_dec = ql.dequantize()
        assert w_dec.shape == (16, 16)
        assert np.all(w_dec == 0.0)

        w_int8 = np.zeros((4, 8), dtype=np.int8)
        with pytest.raises(ValueError, match="1D or 2D"):
            dequantize_weights(w_int8, np.float32(1.0))
        with pytest.raises(ValueError, match="2D scales"):
            dequantize_weights(w_int8, np.ones((4, 2), dtype=np.float32))


class TestQuantizeModel:
    @pytest.mark.parametrize("bits", [8, 4])
    @pytest.mark.parametrize("activation", ["swiglu", "relu"])
    def test_quantize_model_preserves_tie_weights_cleans_swiglu_and_runs_e2e(self, bits, activation):
        np.random.seed(42)
        tok = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz ")
        model = MiniTransformer(
            vocab_size=tok.vocab_size,
            block_size=32,
            n_layer=2,
            n_head=4,
            n_kv_heads=2,
            d_model=64,
            d_ff=128,
            activation=activation,
            norm_type="rmsnorm",
            use_rope=True,
            tie_weights=True,
        )
        x = np.random.randint(0, tok.vocab_size, size=(2, 12))
        targets = np.random.randint(0, tok.vocab_size, size=(2, 12))
        orig_logits = model.forward(x)

        loss_fn = CrossEntropyLoss()
        orig_ppl = float(np.exp(loss_fn.forward(orig_logits, targets)))

        summary = quantize_model(model, bits=bits, group_size=32)
        assert model.is_quantized is True
        assert model.quantization_summary == summary
        assert summary["bits"] == bits
        assert summary["quantized_layers"] > 0
        assert summary["compression_ratio"] > (7.0 if bits == 8 else 10.0)
        assert "lm_head" in summary["skipped_layers"]

        # Weight tying preserved intact
        assert isinstance(model.lm_head, TiedLinear)
        assert model.lm_head.params["W"] is model.tok_emb.params["W"]

        # SwiGLU stale FP64 aliases removed
        if activation == "swiglu":
            for blk in model.blocks:
                assert isinstance(blk.ffn, SwiGLU)
                assert blk.ffn.params == {}
                assert blk.ffn.grads == {}
                assert isinstance(blk.ffn.w_gate, QuantizedLinear)

        q_logits = model.forward(x)
        q_ppl = float(np.exp(loss_fn.forward(q_logits, targets)))

        cos_sim = float(
            np.dot(orig_logits.ravel(), q_logits.ravel())
            / (np.linalg.norm(orig_logits) * np.linalg.norm(q_logits))
        )
        assert cos_sim > (0.995 if bits == 8 else 0.94)
        assert abs(q_ppl - orig_ppl) / orig_ppl < (0.02 if bits == 8 else 0.10)

        out_gen = model.generate(tok, prompt="abc", max_new_tokens=6, seed=42)
        assert out_gen.startswith("abc")
        out_cache = model.generate_with_cache(tok, prompt="abc", max_new_tokens=6, seed=42)
        assert out_cache.startswith("abc")

    def test_quantize_model_custom_target_modules_and_untied_head(self):
        np.random.seed(11)
        model = MiniTransformer(
            vocab_size=32,
            block_size=16,
            n_layer=2,
            n_head=2,
            d_model=32,
            tie_weights=False,
        )
        summary = quantize_model(model, bits=4, group_size=16, target_modules=["q_proj", "lm_head"])
        assert summary["quantized_layers"] == 3  # 2 q_proj + 1 lm_head
        assert isinstance(model.blocks[0].attn.q_proj, QuantizedLinear)
        assert isinstance(model.blocks[0].attn.k_proj, Linear)
        assert isinstance(model.lm_head, QuantizedLinear)

        # Calling quantize_model again skips already-quantized layers cleanly
        summary2 = quantize_model(model, bits=8, target_modules=["q_proj"])
        assert summary2["quantized_layers"] == 0
        assert "blocks.0.attn.q_proj" in summary2["skipped_layers"]

        # _AttnParamsProxy reflects q_proj.W_q / q_proj.scales without stale q_proj.W
        attn_params = model.blocks[0].attn.params
        assert "q_proj.W" not in attn_params
        assert "q_proj.W_q" in attn_params
        assert "q_proj.scales" in attn_params
        assert "k_proj.W" in attn_params
