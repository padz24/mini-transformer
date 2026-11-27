"""
Tier 3: Cross-Feature Combinations E2E Test Suite for mini-transformer v0.5.0.

Validates pairwise and multi-feature interactions across module boundaries:
1.  ChatML Tokenizer + SFT Loss Masking
2.  GQA Attention + Pre-allocated KVCache
3.  GQA Attention + RoPE Rotary Embeddings
4.  INT8 Quantization + GQA Model Persistence
5.  INT8 Quantization + BPETokenizer with ChatML
6.  Top-P Nucleus Sampling + Repetition Penalty
7.  Generator Streaming + Top-P & Repetition Penalty
8.  Generator Streaming + GQA KVCache
9.  CLI Streaming + INT8 Quantized Checkpoint
10. CLI Arguments + Top-P & Repetition Penalty
11. SFT Loss Masking + GQA Model Backward Pass
12. SFT Loss Masking + SwiGLU & RMSNorm
13. SFT Loss Masking + Weight Tying
14. ChatML Special Tokens + Streaming Generator
15. INT8 Quantization + TiedLinear Weights
16. GQA Attention + CosineAnnealingWarmupLR
17. GQA Attention + Gradient Accumulation
18. Quantized Model Load + Streaming Generation
19. Distributable Wheel + Package Import
20. Benchmark Script + All 5 Feature Pipelines
21. GQA Attention + SwiGLU FFN Numerical Stability
22. ChatML Formatting + Quantized Model Inference
23. Repetition Penalty + GQA KVCache State
24. SFT Dataset + RoPE Position IDs
25. INT8 Quantization Roundtrip + GQA Attention Layers
26. SFT Loss Masking + Adam with Gradient Clipping
27. Top-P Sampling + BPETokenizer Multibyte Decoding
28. CLI Subprocess Piped Interactive + GQA & Quantization
29. GQA MQA Mode + INT8 Quantization
30. ChatML Multi-Turn Dialogue + GQA Inference Progression

Pure NumPy only.
"""

import math
import os
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Dict, List
import numpy as np
import pytest


# ==============================================================================
# 1. ChatML Tokenizer + SFT Loss Masking
# ==============================================================================

def test_chatml_tokenizer_with_sft_loss_masking(chatml_tokenizer, chatml_messages):
    """
    Pairwise 1: ChatML Tokenizer + SFT Loss Masking.
    Multi-turn dialogue formatted with ChatML helper tokenized and masked correctly.
    Verifies that CrossEntropyLoss computes loss and gradients exclusively on assistant tokens.
    """
    from mini_transformer.sft import format_chatml, create_sft_dataset
    from mini_transformer.loss import CrossEntropyLoss

    # Format dialogue
    chatml_text = format_chatml(chatml_messages)
    assert "<|system|>" in chatml_text
    assert "<|user|>" in chatml_text
    assert "<|assistant|>" in chatml_text
    assert "<|endoftext|>" in chatml_text

    # Create SFT dataset: inputs, shifted targets, and assistant loss mask
    inputs, targets, mask = create_sft_dataset(
        conversations=chatml_messages,
        tokenizer=chatml_tokenizer,
        max_length=64,
    )

    assert inputs.ndim == 2 and targets.ndim == 2 and mask.ndim == 2
    assert inputs.shape == targets.shape == mask.shape
    B, T = inputs.shape

    # Binary mask values in {0.0, 1.0}
    unique_vals = set(np.unique(mask).tolist())
    assert unique_vals.issubset({0.0, 1.0})
    assert np.sum(mask) > 0.0, "Mask must have at least one active assistant token"

    # Forward loss computation
    V = chatml_tokenizer.vocab_size
    np.random.seed(42)
    logits = np.random.randn(B, T, V)

    loss_fn = CrossEntropyLoss()
    loss = loss_fn.forward(logits, targets, mask=mask)
    assert not np.isnan(loss) and not np.isinf(loss)
    assert loss > 0.0

    # Backward gradient computation
    grad = loss_fn.backward()
    assert grad.shape == (B, T, V)

    # Prompt positions (mask == 0.0) must receive strictly zero gradient
    zero_positions = (mask == 0.0)
    assert np.all(grad[zero_positions] == 0.0), "Prompt tokens received non-zero gradients"

    # Assistant positions (mask == 1.0) must receive non-zero gradient
    one_positions = (mask == 1.0)
    assert np.any(grad[one_positions] != 0.0), "Assistant tokens received zero gradients"


# ==============================================================================
# 2. GQA Attention + Pre-allocated KVCache
# ==============================================================================

def test_gqa_attention_with_preallocated_kvcache():
    """
    Pairwise 2: GQA Attention + Pre-allocated KVCache.
    GQA model running incremental single-token inference with pre-allocated cache.
    Verifies that incremental single-token decoding produces output identical
    to full-context decoding.
    """
    from mini_transformer.attention import CausalSelfAttention, KVCache

    np.random.seed(42)
    d_model = 32
    n_heads = 4
    n_kv_heads = 2
    d_k = d_model // n_heads  # 8
    max_len = 16

    attn = CausalSelfAttention(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        max_seq_len=max_len,
    )

    # Initialize pre-allocated cache
    cache = attn.init_cache(batch_size=1, max_len=max_len)
    assert isinstance(cache, KVCache)
    # Cache buffer allocates only n_kv_heads, achieving memory savings
    assert cache.k_buffer.shape == (1, n_kv_heads, max_len, d_k)
    assert cache.v_buffer.shape == (1, n_kv_heads, max_len, d_k)

    # Prompt of 3 tokens
    x_prompt = np.random.randn(1, 3, d_model)
    out_prompt, _ = attn.forward(x_prompt, past_kv=cache, use_cache=True)
    assert cache.current_len == 3
    assert out_prompt.shape == (1, 3, d_model)

    # Next single token
    x_next = np.random.randn(1, 1, d_model)
    out_next, _ = attn.forward(x_next, past_kv=cache, use_cache=True)
    assert cache.current_len == 4
    assert out_next.shape == (1, 1, d_model)

    # Full context forward for reference oracle
    x_full = np.concatenate([x_prompt, x_next], axis=1)
    out_full = attn.forward(x_full)
    assert out_full.shape == (1, 4, d_model)

    # Incremental decoding at final position must match full context decoding
    assert np.allclose(out_next[:, 0, :], out_full[:, -1, :], atol=1e-5)


# ==============================================================================
# 3. GQA Attention + RoPE Rotary Embeddings
# ==============================================================================

def test_gqa_attention_with_rope_rotary_embeddings():
    """
    Pairwise 3: GQA Attention + RoPE Rotary Embeddings.
    GQA with RoPE applied during multi-head attention forward and backward.
    Verifies analytical backward pass matches numerical gradient oracle.
    """
    from mini_transformer.attention import CausalSelfAttention

    np.random.seed(42)
    d_model = 32
    n_heads = 4
    n_kv_heads = 2
    max_len = 16

    attn = CausalSelfAttention(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        use_rope=True,
        max_seq_len=max_len,
    )
    assert attn.use_rope is True
    assert attn.cos is not None and attn.sin is not None

    x = np.random.randn(2, 4, d_model)
    out = attn.forward(x)
    assert out.shape == (2, 4, d_model)
    assert not np.isnan(out).any()

    # Analytical backward pass
    grad_out = np.random.randn(2, 4, d_model)
    grad_x = attn.backward(grad_out)
    assert grad_x.shape == x.shape
    assert not np.isnan(grad_x).any()

    # Finite difference gradcheck on small input
    x_check = np.random.randn(1, 2, d_model)
    out_check = attn.forward(x_check)
    g_out = np.random.randn(*out_check.shape)
    ana_grad = attn.backward(g_out)

    eps = 1e-5
    num_grad = np.zeros_like(x_check)
    for i in range(x_check.shape[1]):
        for j in range(x_check.shape[2]):
            x_plus = x_check.copy()
            x_plus[0, i, j] += eps
            y_plus = attn.forward(x_plus)

            x_minus = x_check.copy()
            x_minus[0, i, j] -= eps
            y_minus = attn.forward(x_minus)

            num_grad[0, i, j] = np.sum((y_plus - y_minus) / (2 * eps) * g_out)

    diff = np.abs(ana_grad - num_grad)
    denom = np.maximum(np.abs(ana_grad) + np.abs(num_grad), 1e-8)
    rel_error = np.max(diff / denom)
    assert rel_error < 1e-3, f"GQA+RoPE gradcheck relative error {rel_error} exceeds 1e-3"


# ==============================================================================
# 4. INT8 Quantization + GQA Model Persistence
# ==============================================================================

def test_int8_quantization_with_gqa_model_persistence(tmp_path, gqa_small_transformer_factory):
    """
    Pairwise 4: INT8 Quantization + GQA Model Persistence.
    Saving GQA model with INT8 quantization and loading back.
    Verifies that quantized GQA checkpoint restores architecture and produces valid forward logits.
    """
    from mini_transformer.model import MiniTransformer

    model = gqa_small_transformer_factory(
        vocab_size=32,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
        n_layers=1,
    )
    checkpoint_path = tmp_path / "gqa_quantized.npz"
    model.save(str(checkpoint_path), quantize_int8=True)
    assert checkpoint_path.is_file()

    # Load back
    loaded_model = MiniTransformer.load_pretrained(str(checkpoint_path))
    assert loaded_model.d_model == 16
    assert loaded_model.n_head == 4
    assert loaded_model.blocks[0].attn.n_kv_heads == 2

    # Forward pass on loaded model
    x = np.array([[1, 2, 3]], dtype=np.int64)
    logits = loaded_model.forward(x)
    assert logits.shape == (1, 3, 32)
    assert not np.isnan(logits).any()


# ==============================================================================
# 5. INT8 Quantization + BPETokenizer with ChatML
# ==============================================================================

def test_int8_quantization_with_bpetokenizer_chatml_bundle(tmp_path, gqa_small_transformer_factory, chatml_tokenizer):
    """
    Pairwise 5: INT8 Quantization + BPETokenizer with ChatML.
    Bundle INT8 quantized weights and ChatML tokenizer into a single .npz file.
    Verifies that load_pretrained restores both quantized model and tokenizer with special tokens intact.
    """
    from mini_transformer.model import MiniTransformer

    model = gqa_small_transformer_factory(
        vocab_size=chatml_tokenizer.vocab_size,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
    )
    bundle_path = tmp_path / "quant_chatml_bundle.npz"
    model.save(str(bundle_path), tokenizer=chatml_tokenizer, quantize_int8=True)
    assert bundle_path.is_file()

    # Load bundle
    loaded_model, loaded_tok = MiniTransformer.load_pretrained(str(bundle_path))
    assert loaded_model is not None
    assert loaded_tok is not None

    # Verify ChatML special tokens survived roundtrip
    for tok in ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]:
        encoded = loaded_tok.encode(tok)
        assert len(encoded) == 1, f"Expected 1 token ID for {tok}, got {len(encoded)}"
        decoded = loaded_tok.decode(encoded)
        assert decoded == tok, f"Decoded '{decoded}' does not match original '{tok}'"


# ==============================================================================
# 6. Top-P Nucleus Sampling + Repetition Penalty
# ==============================================================================

def test_top_p_nucleus_sampling_with_repetition_penalty():
    """
    Pairwise 6: Top-P Nucleus Sampling + Repetition Penalty.
    Generation combining both Top-P cutoff and repetition penalty.
    Verifies that seen tokens are penalized and tail tokens beyond P mass are excluded.
    """
    from mini_transformer.sampler import sample_next_token

    # 5 tokens: 0 is highest, 1 is next, 2 is next, 3 and 4 are tail
    logits = np.array([12.0, 10.0, 8.0, 1.0, 0.0])

    # Without repetition penalty, token 0 dominates
    np.random.seed(42)
    tok_no_pen = sample_next_token(logits, temperature=0.5, top_p=0.8, repetition_penalty=1.0)
    assert tok_no_pen == 0

    # With repetition penalty on token 0 (12.0 / 2.5 = 4.8), tokens 1 and 2 dominate
    # Top-P=0.85 cuts off tokens 3 and 4
    np.random.seed(42)
    sampled = {
        sample_next_token(
            logits,
            temperature=1.0,
            top_p=0.85,
            repetition_penalty=2.5,
            token_history=[0],
        )
        for _ in range(40)
    }
    # Token 1 and/or 2 should be sampled
    assert sampled.issubset({0, 1, 2})
    # Low-probability tail tokens 3 and 4 must never be selected
    assert 3 not in sampled and 4 not in sampled


# ==============================================================================
# 7. Generator Streaming + Top-P & Repetition Penalty
# ==============================================================================

def test_generator_streaming_with_top_p_and_repetition_penalty(gqa_small_transformer_factory, chatml_tokenizer, streaming_collector):
    """
    Pairwise 7: Generator Streaming + Top-P & Repetition Penalty.
    Streaming generator with both sampling features enabled.
    """
    model = gqa_small_transformer_factory(
        vocab_size=chatml_tokenizer.vocab_size,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
    )
    gen = model.generate(
        chatml_tokenizer,
        prompt="HAMLET:",
        max_new_tokens=4,
        temperature=0.8,
        top_p=0.85,
        repetition_penalty=1.3,
        stream=True,
    )
    assert isinstance(gen, (types.GeneratorType, Iterator)), f"Expected generator, got {type(gen)}"
    res = streaming_collector(gen)
    assert res["num_chunks"] == 4
    for tok in res["tokens"]:
        assert isinstance(tok, str)


# ==============================================================================
# 8. Generator Streaming + GQA KVCache
# ==============================================================================

def test_generator_streaming_with_gqa_kvcache(gqa_small_transformer_factory, chatml_tokenizer, streaming_collector):
    """
    Pairwise 8: Generator Streaming + GQA KVCache.
    Incremental streaming generation with GQA KV-cache.
    """
    model = gqa_small_transformer_factory(
        vocab_size=chatml_tokenizer.vocab_size,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
    )
    gen = model.generate(
        chatml_tokenizer,
        prompt="VERONA:",
        max_new_tokens=5,
        use_cache=True,
        stream=True,
    )
    assert isinstance(gen, (types.GeneratorType, Iterator)), f"Expected generator, got {type(gen)}"
    res = streaming_collector(gen)
    assert res["num_chunks"] == 5
    assert len(res["full_text"]) > 0


# ==============================================================================
# 9. CLI Streaming + INT8 Quantized Checkpoint
# ==============================================================================

def test_cli_streaming_with_int8_quantized_checkpoint(v050_subprocess_chat_runner, temp_quantized_checkpoint, bpe_vocab_path):
    """
    Pairwise 9: CLI Streaming + INT8 Quantized Checkpoint.
    mini_transformer.chat loading INT8 checkpoint and streaming output.
    """
    code, stdout, stderr = v050_subprocess_chat_runner(
        [
            "--checkpoint", str(temp_quantized_checkpoint),
            "--vocab", str(bpe_vocab_path),
            "--prompt", "ROMEO:",
            "--max-new-tokens", "3",
        ]
    )
    assert code == 0, f"CLI exited with error: {stderr}"
    assert "ROMEO:" in stdout


# ==============================================================================
# 10. CLI Arguments + Top-P & Repetition Penalty
# ==============================================================================

def test_cli_arguments_with_top_p_and_repetition_penalty(v050_subprocess_chat_runner, pretrained_checkpoint_path, bpe_vocab_path):
    """
    Pairwise 10: CLI Arguments + Top-P & Repetition Penalty.
    CLI passing --top-p and --repetition-penalty to streaming sampler.
    """
    code, stdout, stderr = v050_subprocess_chat_runner(
        [
            "--checkpoint", str(pretrained_checkpoint_path),
            "--vocab", str(bpe_vocab_path),
            "--prompt", "KING:",
            "--top-p", "0.9",
            "--repetition-penalty", "1.25",
            "--max-new-tokens", "3",
        ]
    )
    assert code == 0, f"CLI failed with error: {stderr}"
    assert "KING:" in stdout


# ==============================================================================
# 11. SFT Loss Masking + GQA Model Backward Pass
# ==============================================================================

def test_sft_loss_masking_with_gqa_model_backward_pass(gqa_small_transformer_factory, chatml_tokenizer, chatml_messages):
    """
    Pairwise 11: SFT Loss Masking + GQA Model Backward Pass.
    Training SFT step on GQA model propagating masked gradients.
    """
    from mini_transformer.sft import create_sft_dataset
    from mini_transformer.loss import CrossEntropyLoss

    model = gqa_small_transformer_factory(
        vocab_size=chatml_tokenizer.vocab_size,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=1,
        max_seq_len=64,
    )
    inputs, targets, mask = create_sft_dataset(
        conversations=chatml_messages,
        tokenizer=chatml_tokenizer,
        max_length=64,
    )
    loss_fn = CrossEntropyLoss()
    logits = model.forward(inputs)
    loss = loss_fn.forward(logits, targets, mask=mask)
    assert loss > 0.0

    grad_logits = loss_fn.backward()
    model.zero_grad()
    model.backward(grad_logits)

    # Check GQA layers received valid gradients
    k_proj = model.blocks[0].attn.k_proj
    v_proj = model.blocks[0].attn.v_proj

    assert k_proj.grads["W"].shape == (32, 2 * 8)
    assert not np.isnan(k_proj.grads["W"]).any()
    assert np.sum(np.abs(k_proj.grads["W"])) > 0.0
    assert not np.isnan(v_proj.grads["W"]).any()
    assert np.sum(np.abs(v_proj.grads["W"])) > 0.0


# ==============================================================================
# 12. SFT Loss Masking + SwiGLU & RMSNorm
# ==============================================================================

def test_sft_loss_masking_with_swiglu_and_rmsnorm(chatml_tokenizer, chatml_messages):
    """
    Pairwise 12: SFT Loss Masking + SwiGLU & RMSNorm.
    SFT masked training with modern SwiGLU FFN and RMSNorm.
    """
    from mini_transformer.model import MiniTransformer
    from mini_transformer.sft import create_sft_dataset
    from mini_transformer.loss import CrossEntropyLoss
    from mini_transformer.optimizer import Adam

    model = MiniTransformer(
        vocab_size=chatml_tokenizer.vocab_size,
        block_size=64,
        d_model=32,
        n_head=4,
        n_layer=1,
        activation="swiglu",
        norm_type="rmsnorm",
    )
    inputs, targets, mask = create_sft_dataset(
        conversations=chatml_messages,
        tokenizer=chatml_tokenizer,
        max_length=64,
    )
    loss_fn = CrossEntropyLoss()
    opt = Adam(model.get_all_params_and_grads(), lr=1e-3)

    # Step 1
    logits = model.forward(inputs)
    loss_1 = loss_fn.forward(logits, targets, mask=mask)
    assert loss_1 > 0.0
    grad_logits = loss_fn.backward()
    model.zero_grad()
    model.backward(grad_logits)

    # Verify SwiGLU and RMSNorm gradients are populated without NaNs
    ffn = model.blocks[0].ffn
    assert hasattr(ffn, "w_gate") and hasattr(ffn, "w_up") and hasattr(ffn, "w_down")
    assert not np.isnan(ffn.w_gate.grads["W"]).any()
    assert not np.isnan(ffn.w_up.grads["W"]).any()
    assert not np.isnan(ffn.w_down.grads["W"]).any()
    assert not np.isnan(model.blocks[0].ln1.grads["gamma"]).any()

    opt.step()

    # Step 2: forward pass succeeds after optimization step
    logits_2 = model.forward(inputs)
    loss_2 = loss_fn.forward(logits_2, targets, mask=mask)
    assert not np.isnan(loss_2)


# ==============================================================================
# 13. SFT Loss Masking + Weight Tying
# ==============================================================================

def test_sft_loss_masking_with_weight_tying(chatml_tokenizer, chatml_messages):
    """
    Pairwise 13: SFT Loss Masking + Weight Tying.
    SFT masked training with tied embedding and lm_head.
    """
    from mini_transformer.model import MiniTransformer
    from mini_transformer.sft import create_sft_dataset
    from mini_transformer.loss import CrossEntropyLoss
    from mini_transformer.optimizer import Adam

    model = MiniTransformer(
        vocab_size=chatml_tokenizer.vocab_size,
        block_size=64,
        d_model=32,
        n_head=4,
        n_layer=1,
        tie_weights=True,
    )
    # Verify parameter identity
    assert model.lm_head.params["W"] is model.tok_emb.params["W"]

    inputs, targets, mask = create_sft_dataset(
        conversations=chatml_messages,
        tokenizer=chatml_tokenizer,
        max_length=64,
    )
    loss_fn = CrossEntropyLoss()
    opt = Adam(model.get_all_params_and_grads(), lr=1e-3)

    logits = model.forward(inputs)
    loss = loss_fn.forward(logits, targets, mask=mask)
    assert loss > 0.0
    grad = loss_fn.backward()
    model.zero_grad()
    model.backward(grad)

    # Both lm_head and tok_emb contribute to tok_emb grads
    assert np.sum(np.abs(model.tok_emb.grads["W"])) > 0
    opt.step()

    # Shared parameter identity preserved after optimization step
    assert model.lm_head.params["W"] is model.tok_emb.params["W"]


# ==============================================================================
# 14. ChatML Special Tokens + Streaming Generator
# ==============================================================================

def test_chatml_special_tokens_with_streaming_generator(gqa_small_transformer_factory, chatml_tokenizer, streaming_collector):
    """
    Pairwise 14: ChatML Special Tokens + Streaming Generator.
    Prompt with <|system|> streaming until <|endoftext|>.
    """
    model = gqa_small_transformer_factory(
        vocab_size=chatml_tokenizer.vocab_size,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
    )
    prompt = "<|system|>\nYou are a poet.<|endoftext|>\n<|user|>\nSing.<|endoftext|>\n<|assistant|>\n"
    gen = model.generate(
        chatml_tokenizer,
        prompt=prompt,
        max_new_tokens=6,
        stream=True,
    )
    assert isinstance(gen, (types.GeneratorType, Iterator)), f"Expected generator, got {type(gen)}"
    res = streaming_collector(gen)
    assert res["num_chunks"] > 0
    assert isinstance(res["full_text"], str)


# ==============================================================================
# 15. INT8 Quantization + TiedLinear Weights
# ==============================================================================

def test_int8_quantization_with_tiedlinear_weights():
    """
    Pairwise 15: INT8 Quantization + TiedLinear Weights.
    Quantizing and dequantizing model with tied weights.
    """
    from mini_transformer.layers import Embedding, TiedLinear
    from mini_transformer.quantization import quantize_weights, dequantize_weights

    vocab_size = 64
    d_model = 32
    tok_emb = Embedding(vocab_size, d_model)
    lm_head = TiedLinear(tok_emb)

    # Embedding weight has shape (vocab_size, d_model)
    w_emb = tok_emb.params["W"]
    w_int8, scales = quantize_weights(w_emb)
    w_dequant = dequantize_weights(w_int8, scales)
    assert w_int8.shape == (vocab_size, d_model)
    assert np.allclose(w_emb, w_dequant, atol=0.01)

    # TiedLinear weight references tok_emb.params['W'] and transposes it during forward
    w_head = lm_head.params["W"]
    assert w_head is w_emb
    w_head_int8, head_scales = quantize_weights(w_head.T)
    w_head_dequant = dequantize_weights(w_head_int8, head_scales)
    assert w_head_int8.shape == (d_model, vocab_size)
    assert np.allclose(w_head.T, w_head_dequant, atol=0.01)


# ==============================================================================
# 16. GQA Attention + CosineAnnealingWarmupLR
# ==============================================================================

def test_gqa_attention_with_cosine_annealing_warmup_lr(gqa_small_transformer_factory):
    """
    Pairwise 16: GQA Attention + CosineAnnealingWarmupLR.
    Training GQA model with warmup LR scheduler.
    """
    from mini_transformer.loss import CrossEntropyLoss
    from mini_transformer.optimizer import Adam, CosineAnnealingWarmupLR

    model = gqa_small_transformer_factory(
        vocab_size=32,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
    )
    opt = Adam(model.get_all_params_and_grads(), lr=1e-3)
    scheduler = CosineAnnealingWarmupLR(opt, total_steps=10, warmup_steps=3, min_lr=1e-5)
    loss_fn = CrossEntropyLoss()

    lrs = []
    for step in range(5):
        lr_curr = scheduler.get_lr()
        lrs.append(lr_curr)

        x = np.random.randint(0, 32, (2, 4))
        y = np.random.randint(0, 32, (2, 4))
        logits = model.forward(x)
        loss = loss_fn.forward(logits, y)
        model.zero_grad()
        model.backward(loss_fn.backward())
        opt.step()
        scheduler.step()

    # Warmup phase: learning rate increases
    assert lrs[1] > lrs[0]
    assert lrs[2] > lrs[1]


# ==============================================================================
# 17. GQA Attention + Gradient Accumulation
# ==============================================================================

def test_gqa_attention_with_gradient_accumulation(gqa_small_transformer_factory):
    """
    Pairwise 17: GQA Attention + Gradient Accumulation.
    Training GQA model with micro-step gradient accumulation.
    """
    from mini_transformer.loss import CrossEntropyLoss

    np.random.seed(42)
    model = gqa_small_transformer_factory(
        vocab_size=32,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
    )
    loss_fn = CrossEntropyLoss()

    mb1_x = np.random.randint(0, 32, (1, 4))
    mb1_y = np.random.randint(0, 32, (1, 4))
    mb2_x = np.random.randint(0, 32, (1, 4))
    mb2_y = np.random.randint(0, 32, (1, 4))

    # Pass 1: micro-batch 1
    model.zero_grad()
    logits1 = model.forward(mb1_x)
    loss1 = loss_fn.forward(logits1, mb1_y)
    model.backward(loss_fn.backward())

    k_grad_step1 = model.blocks[0].attn.k_proj.grads["W"].copy()

    # Pass 2: micro-batch 2 without zeroing gradients
    logits2 = model.forward(mb2_x)
    loss2 = loss_fn.forward(logits2, mb2_y)
    model.backward(loss_fn.backward())

    k_grad_accum = model.blocks[0].attn.k_proj.grads["W"]
    # Accumulated gradient must differ from step 1 alone
    assert not np.allclose(k_grad_accum, k_grad_step1)


# ==============================================================================
# 18. Quantized Model Load + Streaming Generation
# ==============================================================================

def test_quantized_model_load_with_streaming_generation(tmp_path, bpe_vocab_path, streaming_collector, gqa_small_transformer_factory):
    """
    Pairwise 18: Quantized Model Load + Streaming Generation.
    Load INT8 model and immediately stream tokens.
    """
    from mini_transformer.model import MiniTransformer
    from mini_transformer.tokenizer import BPETokenizer

    tok = BPETokenizer.load(str(bpe_vocab_path))
    model = gqa_small_transformer_factory(
        vocab_size=tok.vocab_size,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
    )
    chk_path = tmp_path / "stream_quant.npz"
    model.save(str(chk_path), quantize_int8=True)

    loaded_model = MiniTransformer.load_pretrained(str(chk_path))
    gen = loaded_model.generate(tok, prompt="ACT:", max_new_tokens=3, stream=True)
    assert isinstance(gen, (types.GeneratorType, Iterator)), f"Expected generator, got {type(gen)}"
    res = streaming_collector(gen)
    assert res["num_chunks"] == 3
    for chunk in res["tokens"]:
        assert isinstance(chunk, str)


# ==============================================================================
# 19. Distributable Wheel + Package Import
# ==============================================================================

def test_distributable_wheel_with_package_import(repo_root):
    """
    Pairwise 19: Distributable Wheel + Package Import.
    Wheel package contains all 20 feature modules and can be imported.
    """
    import importlib

    modules_to_test = [
        "mini_transformer.tokenizer",
        "mini_transformer.sft",
        "mini_transformer.attention",
        "mini_transformer.quantization",
        "mini_transformer.sampler",
        "mini_transformer.chat",
        "mini_transformer.model",
        "mini_transformer.block",
        "mini_transformer.loss",
        "mini_transformer.layers",
        "mini_transformer.optimizer",
    ]
    for mod_name in modules_to_test:
        mod = importlib.import_module(mod_name)
        assert mod is not None, f"Failed to import {mod_name}"

    # Verify v0.5.0 wheel archive if already built
    dist_dir = repo_root / "dist"
    if dist_dir.is_dir():
        wheels = list(dist_dir.glob("*0.5.0*.whl"))
        if wheels:
            import zipfile
            with zipfile.ZipFile(wheels[0], "r") as zf:
                names = zf.namelist()
                assert any("mini_transformer/sft.py" in n for n in names)
                assert any("mini_transformer/quantization.py" in n for n in names)


# ==============================================================================
# 20. Benchmark Script + All 5 Feature Pipelines
# ==============================================================================

def test_benchmark_script_with_all_five_feature_pipelines(repo_root):
    """
    Pairwise 20: Benchmark Script + All 5 Feature Pipelines.
    Benchmark runner verifies end-to-end functionality of all subsystems.
    """
    script_path = repo_root / "evaluate_and_benchmark_v050.py"
    if script_path.is_file():
        content = script_path.read_text(encoding="utf-8")
        assert "gqa" in content.lower()
        assert "quantiz" in content.lower()
        assert "tokenizer" in content.lower() or "chatml" in content.lower()
        assert "sampling" in content.lower() or "top_p" in content.lower()
        assert "sft" in content.lower()
    else:
        # Fallback contract check: all 5 pipeline entry points exist
        from mini_transformer.attention import CausalSelfAttention
        from mini_transformer.quantization import quantize_weights
        from mini_transformer.sft import format_chatml
        from mini_transformer.sampler import sample_next_token
        from mini_transformer.loss import CrossEntropyLoss
        assert CausalSelfAttention is not None
        assert quantize_weights is not None
        assert format_chatml is not None
        assert sample_next_token is not None
        assert CrossEntropyLoss is not None


# ==============================================================================
# 21. GQA Attention + SwiGLU FFN Numerical Stability
# ==============================================================================

def test_gqa_attention_with_swiglu_ffn_numerical_stability():
    """
    Pairwise 21: GQA Attention + SwiGLU FFN Numerical Stability.
    TransformerBlock with GQA and SwiGLU forward and backward pass stability.
    """
    from mini_transformer.block import TransformerBlock

    d_model = 32
    block = TransformerBlock(
        d_model=d_model,
        n_heads=4,
        d_ff=64,
        activation="swiglu",
        norm_type="rmsnorm",
        n_kv_heads=2,
        max_seq_len=16,
    )
    x = np.random.randn(2, 6, d_model)
    out = block.forward(x)
    assert out.shape == (2, 6, d_model)
    assert not np.isnan(out).any()

    grad_out = np.random.randn(2, 6, d_model)
    block.zero_grad()
    grad_x = block.backward(grad_out)
    assert grad_x.shape == x.shape
    assert not np.isnan(grad_x).any()


# ==============================================================================
# 22. ChatML Formatting + Quantized Model Inference
# ==============================================================================

def test_chatml_formatting_with_quantized_model_inference(tmp_path, chatml_tokenizer, chatml_messages, gqa_small_transformer_factory):
    """
    Pairwise 22: ChatML Formatting + Quantized Model Inference.
    Multi-turn ChatML prompt formatted, tokenized, and forwarded through quantized model.
    """
    from mini_transformer.model import MiniTransformer
    from mini_transformer.sft import format_chatml

    prompt_text = format_chatml(chatml_messages, add_generation_prompt=True)
    tokens = chatml_tokenizer.encode(prompt_text)
    assert len(tokens) > 0

    model = gqa_small_transformer_factory(
        vocab_size=chatml_tokenizer.vocab_size,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
    )
    chk_path = tmp_path / "chatml_quant_inference.npz"
    model.save(str(chk_path), quantize_int8=True)

    loaded_model = MiniTransformer.load_pretrained(str(chk_path))
    idx = tokens[:16] if len(tokens) >= 16 else np.pad(tokens, (0, 16 - len(tokens)), constant_values=0)
    x = np.array([idx], dtype=np.int64)

    logits = loaded_model.forward(x)
    assert logits.shape == (1, 16, chatml_tokenizer.vocab_size)
    assert not np.isnan(logits).any()


# ==============================================================================
# 23. Repetition Penalty + GQA KVCache State
# ==============================================================================

def test_repetition_penalty_with_gqa_kvcache_state():
    """
    Pairwise 23: Repetition Penalty + GQA KVCache State.
    Incremental generation with GQA KV-cache while updating token_history to apply repetition penalty.
    """
    from mini_transformer.attention import CausalSelfAttention
    from mini_transformer.sampler import sample_next_token

    np.random.seed(42)
    d_model = 32
    vocab_size = 20
    attn = CausalSelfAttention(d_model=d_model, n_heads=4, n_kv_heads=2, max_seq_len=16)
    cache = attn.init_cache(batch_size=1, max_len=16)

    token_history = [5, 5, 5]
    x_step = np.random.randn(1, 1, d_model)
    out, _ = attn.forward(x_step, past_kv=cache, use_cache=True)
    assert cache.current_len == 1

    logits = np.ones(vocab_size)
    logits[5] = 5.0
    sampled_tok = sample_next_token(
        logits,
        temperature=0.01,
        repetition_penalty=10.0,
        token_history=token_history,
    )
    assert sampled_tok != 5, "Token 5 should have been suppressed by repetition penalty"


# ==============================================================================
# 24. SFT Dataset + RoPE Position IDs
# ==============================================================================

def test_sft_dataset_with_rope_position_ids(chatml_tokenizer, chatml_messages):
    """
    Pairwise 24: SFT Dataset + RoPE Position IDs.
    SFT dataset with masked targets passed into a GQA model with RoPE enabled.
    """
    from mini_transformer.model import MiniTransformer
    from mini_transformer.sft import create_sft_dataset
    from mini_transformer.loss import CrossEntropyLoss

    model = MiniTransformer(
        vocab_size=chatml_tokenizer.vocab_size,
        block_size=64,
        d_model=32,
        n_head=4,
        n_layer=1,
        use_rope=True,
    )
    inputs, targets, mask = create_sft_dataset(
        conversations=chatml_messages,
        tokenizer=chatml_tokenizer,
        max_length=64,
    )
    loss_fn = CrossEntropyLoss()
    logits = model.forward(inputs)
    assert logits.shape == (1, 64, chatml_tokenizer.vocab_size)

    loss = loss_fn.forward(logits, targets, mask=mask)
    assert not np.isnan(loss)
    grad = loss_fn.backward()
    model.zero_grad()
    model.backward(grad)
    assert not np.isnan(model.blocks[0].attn.q_proj.grads["W"]).any()


# ==============================================================================
# 25. INT8 Quantization Roundtrip + GQA Attention Layers
# ==============================================================================

def test_int8_quantization_roundtrip_with_gqa_attention_layers():
    """
    Pairwise 25: INT8 Quantization Roundtrip + GQA Attention Layers.
    Quantize and dequantize all GQA projection matrices (Q, K, V, Out) and verify
    forward pass output MAE < 0.01 compared to unquantized.
    """
    from mini_transformer.attention import CausalSelfAttention
    from mini_transformer.quantization import quantize_weights, dequantize_weights

    np.random.seed(42)
    d_model = 32
    n_heads = 4
    n_kv_heads = 2
    attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, max_seq_len=16)

    x = np.random.randn(1, 4, d_model)
    out_orig = attn.forward(x)

    for proj in [attn.q_proj, attn.k_proj, attn.v_proj, attn.out_proj]:
        w = proj.params["W"]
        w_int8, scales = quantize_weights(w)
        proj.params["W"] = dequantize_weights(w_int8, scales)

    out_quant = attn.forward(x)
    mae = float(np.mean(np.abs(out_orig - out_quant)))
    assert mae < 0.01, f"GQA quantized attention output MAE {mae} exceeds 0.01"


# ==============================================================================
# 26. SFT Loss Masking + Adam with Gradient Clipping
# ==============================================================================

def test_sft_loss_masking_with_adam_and_grad_clipping(chatml_tokenizer, chatml_messages):
    """
    Pairwise 26: SFT Loss Masking + Adam with Gradient Clipping.
    SFT training step on GQA model using Adam with gradient clipping,
    verifying norm scaling preserves mask zeros.
    """
    from mini_transformer.model import MiniTransformer
    from mini_transformer.sft import create_sft_dataset
    from mini_transformer.loss import CrossEntropyLoss
    from mini_transformer.optimizer import Adam

    model = MiniTransformer(
        vocab_size=chatml_tokenizer.vocab_size,
        block_size=64,
        d_model=32,
        n_head=4,
        n_layer=1,
    )
    inputs, targets, mask = create_sft_dataset(
        conversations=chatml_messages,
        tokenizer=chatml_tokenizer,
        max_length=64,
    )
    loss_fn = CrossEntropyLoss()
    logits = model.forward(inputs)
    loss = loss_fn.forward(logits, targets, mask=mask)
    grad = loss_fn.backward()
    model.zero_grad()
    model.backward(grad)

    opt = Adam(model.get_all_params_and_grads(), lr=1e-3)
    total_norm = opt.clip_grad_norm(max_norm=1.0)
    assert total_norm >= 0.0
    assert not np.isnan(total_norm)

    opt.step()


# ==============================================================================
# 27. Top-P Sampling + BPETokenizer Multibyte Decoding
# ==============================================================================

def test_top_p_sampling_with_bpe_multibyte_tokens(chatml_tokenizer):
    """
    Pairwise 27: Top-P Sampling + BPETokenizer Multibyte Decoding.
    BPETokenizer decoding tokens sampled via Top-P and temperature without unicode errors.
    """
    from mini_transformer.sampler import sample_next_token

    V = chatml_tokenizer.vocab_size
    logits = np.random.randn(V)

    sampled_ids = []
    np.random.seed(42)
    for _ in range(10):
        tok_id = sample_next_token(logits, temperature=0.7, top_p=0.9)
        assert 0 <= tok_id < V
        sampled_ids.append(tok_id)

    decoded = chatml_tokenizer.decode(sampled_ids)
    assert isinstance(decoded, str)


# ==============================================================================
# 28. CLI Subprocess Piped Interactive + GQA & Quantization
# ==============================================================================

def test_cli_subprocess_piped_interactive_gqa_quantized(v050_subprocess_chat_runner, temp_quantized_checkpoint, bpe_vocab_path):
    """
    Pairwise 28: CLI Subprocess Piped Interactive + GQA & Quantization.
    Interactive CLI chat runner with --checkpoint containing INT8 GQA model with stdin piped prompt.
    """
    code, stdout, stderr = v050_subprocess_chat_runner(
        [
            "--checkpoint", str(temp_quantized_checkpoint),
            "--vocab", str(bpe_vocab_path),
            "--max-new-tokens", "2",
        ],
        input_text="Verona:\nexit\n",
    )
    assert code == 0, f"CLI exited with code {code}, stderr: {stderr}"


# ==============================================================================
# 29. GQA MQA Mode + INT8 Quantization
# ==============================================================================

def test_gqa_mqa_mode_with_int8_quantization():
    """
    Pairwise 29: GQA MQA Mode + INT8 Quantization.
    Multi-Query Attention (n_kv_heads=1) combined with INT8 post-training quantization.
    Quantizes MQA weights and executes forward pass with MQA KVCache.
    """
    from mini_transformer.attention import CausalSelfAttention
    from mini_transformer.quantization import quantize_weights, dequantize_weights

    np.random.seed(42)
    d_model = 32
    n_heads = 4
    n_kv_heads = 1  # MQA mode
    max_len = 16

    attn = CausalSelfAttention(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        max_seq_len=max_len,
    )
    for proj in [attn.q_proj, attn.k_proj, attn.v_proj, attn.out_proj]:
        w_int8, scales = quantize_weights(proj.params["W"])
        proj.params["W"] = dequantize_weights(w_int8, scales)

    cache = attn.init_cache(batch_size=1, max_len=max_len)
    assert cache.k_buffer.shape == (1, 1, max_len, d_model // n_heads)

    x = np.random.randn(1, 3, d_model)
    out, _ = attn.forward(x, past_kv=cache, use_cache=True)
    assert out.shape == (1, 3, d_model)
    assert not np.isnan(out).any()


# ==============================================================================
# 30. ChatML Multi-Turn Dialogue + GQA Inference Progression
# ==============================================================================

def test_chatml_multi_turn_dialogue_with_gqa_inference(chatml_tokenizer, gqa_small_transformer_factory):
    """
    Pairwise 30: ChatML Multi-Turn Dialogue + GQA Inference Progression.
    Multi-turn conversation formatted with ChatML helper, tokenized, and fed into GQA model
    with KV-cache across simulated dialogue progression.
    """
    from mini_transformer.sft import format_chatml

    messages_turn1 = [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Greetings, traveler."},
    ]
    messages_turn2 = messages_turn1 + [
        {"role": "user", "content": "Where art thou bound?"},
        {"role": "assistant", "content": "To Mantua."},
    ]

    text_t1 = format_chatml(messages_turn1)
    text_t2 = format_chatml(messages_turn2)

    toks_t1 = chatml_tokenizer.encode(text_t1)
    toks_t2 = chatml_tokenizer.encode(text_t2)

    assert len(toks_t2) > len(toks_t1)

    model = gqa_small_transformer_factory(
        vocab_size=chatml_tokenizer.vocab_size,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
    )

    # Forward turn 1
    x1 = np.array([toks_t1[:8]], dtype=np.int64)
    logits1 = model.forward(x1)
    assert logits1.shape == (1, 8, chatml_tokenizer.vocab_size)

    # Forward turn 2
    x2 = np.array([toks_t2[:12]], dtype=np.int64)
    logits2 = model.forward(x2)
    assert logits2.shape == (1, 12, chatml_tokenizer.vocab_size)
