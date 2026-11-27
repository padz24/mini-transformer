"""
Dimension and Shape Validation Test.
Directly fulfills Tahap 3 of AGENT.md:
"Validasi: Jalankan input acak berukuran (2, 8) (2 kalimat, 8 huruf) dengan kosakata 50 huruf.
Pastikan output akhirnya tepat berukuran (2, 8, 50) tanpa error."
"""

import sys
import numpy as np

# Add project root to sys.path
sys.path.insert(0, "/root/mini-transformer")

from mini_transformer.model import MiniTransformer
from mini_transformer.layers import Embedding, PositionalEmbedding, LayerNorm, Linear, FeedForward
from mini_transformer.attention import CausalSelfAttention
from mini_transformer.block import TransformerBlock
from mini_transformer.loss import CrossEntropyLoss


def test_tahap3_dimension_specification():
    """
    Direct verification of AGENT.md Tahap 3 requirement:
    Input: (2, 8) with vocab 50 -> Output: (2, 8, 50).
    """
    vocab_size = 50
    batch_size = 2
    seq_len = 8
    d_model = 32

    # Instantiate MiniTransformer model
    model = MiniTransformer(
        vocab_size=vocab_size,
        block_size=16,
        n_layer=2,
        n_head=2,
        d_model=d_model,
        d_ff=64,
        activation="relu",
    )

    # Generate random integer input representing 2 sentences of 8 characters
    rng = np.random.default_rng(42)
    x = rng.integers(0, vocab_size, size=(batch_size, seq_len))

    # Run forward pass
    logits = model.forward(x)

    # Check output shape
    expected_shape = (batch_size, seq_len, vocab_size)
    assert logits.shape == expected_shape, f"Expected shape {expected_shape}, but got {logits.shape}"
    assert not np.isnan(logits).any(), "Logits contain NaN values!"
    assert not np.isinf(logits).any(), "Logits contain Inf values!"

    print(f"✓ Tahap 3 Dimension Check PASSED: Input shape {x.shape} -> Output logits shape {logits.shape}")


def test_individual_component_dimensions():
    """Validates tensor shapes through each individual sublayer."""
    B, T, V, d_model = 2, 8, 50, 32
    rng = np.random.default_rng(123)
    x = rng.integers(0, V, size=(B, T))

    # 1. Embedding
    tok_emb = Embedding(V, d_model)
    pos_emb = PositionalEmbedding(16, d_model)
    h_tok = tok_emb.forward(x)
    h_pos = pos_emb.forward(np.arange(T))
    h = h_tok + h_pos
    assert h.shape == (B, T, d_model), f"Embedding output shape error: {h.shape}"

    # 2. Causal Self Attention
    attn = CausalSelfAttention(d_model=d_model, n_heads=4)
    attn_out = attn.forward(h)
    assert attn_out.shape == (B, T, d_model), f"Attention output shape error: {attn_out.shape}"

    # 3. LayerNorm
    ln = LayerNorm(d_model=d_model)
    ln_out = ln.forward(h)
    assert ln_out.shape == (B, T, d_model), f"LayerNorm output shape error: {ln_out.shape}"

    # 4. FeedForward
    ffn = FeedForward(d_model=d_model, d_ff=64)
    ffn_out = ffn.forward(h)
    assert ffn_out.shape == (B, T, d_model), f"FFN output shape error: {ffn_out.shape}"

    # 5. TransformerBlock
    block = TransformerBlock(d_model=d_model, n_heads=2, d_ff=64)
    block_out = block.forward(h)
    assert block_out.shape == (B, T, d_model), f"Block output shape error: {block_out.shape}"

    # 6. Loss shape & computation
    loss_fn = CrossEntropyLoss()
    logits = Linear(d_model, V).forward(block_out)
    y = rng.integers(0, V, size=(B, T))
    loss = loss_fn.forward(logits, y)
    grad = loss_fn.backward()
    assert isinstance(loss, float), "Loss must be scalar float"
    assert grad.shape == (B, T, V), f"Loss gradient shape error: {grad.shape}"

    print(f"✓ All Individual Component Dimensions PASSED!")


if __name__ == "__main__":
    test_tahap3_dimension_specification()
    test_individual_component_dimensions()
    print("ALL DIMENSION TESTS PASSED SUCCESSFULLY!")
