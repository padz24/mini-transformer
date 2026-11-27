"""
Unit tests for Medusa Multi-Head Tree Speculative Decoding.
Fulfills v0.9.0 Bagian 2 specification.
"""

import numpy as np
import pytest

from mini_transformer.medusa import (
    MedusaHead,
    MedusaModel,
    build_tree_attention_mask,
    generate_tree_candidates,
    verify_tree_candidates,
    generate_medusa,
    TreeNode,
)
from mini_transformer.model import MiniTransformer


def test_medusa_head_residual_and_linear():
    """Verify MedusaHead projects hidden states to vocabulary dimensions."""
    d_model, vocab_size = 32, 50
    h = np.random.randn(2, 8, d_model).astype(np.float32)

    # Residual head
    head_res = MedusaHead(d_model, vocab_size, use_residual=True)
    out_res = head_res.forward(h)
    assert out_res.shape == (2, 8, vocab_size)

    # Linear head
    head_lin = MedusaHead(d_model, vocab_size, use_residual=False)
    out_lin = head_lin.forward(h)
    assert out_lin.shape == (2, 8, vocab_size)


def test_medusa_model_forward():
    """Verify MedusaModel outputs base logits along with M head predictions."""
    base_model = MiniTransformer(
        vocab_size=50,
        block_size=32,
        n_layer=2,
        n_head=2,
        d_model=32,
        d_ff=64,
    )
    base_model.eval()

    medusa_model = MedusaModel(base_model, num_heads=3)
    x = np.array([[1, 2, 3, 4]], dtype=np.int64)

    base_logits, medusa_logits = medusa_model.forward(x)

    assert base_logits.shape == (1, 4, 50)
    assert len(medusa_logits) == 3
    for lg in medusa_logits:
        assert lg.shape == (1, 4, 50)


def test_build_tree_attention_mask():
    """Verify tree attention mask correctly links ancestors and prefix tokens while masking siblings."""
    prefix_len = 4
    # Root node: node 0
    # Head 1 children: node 1, node 2 (parents = node 0)
    # Head 2 child: node 3 (parent = node 1)
    nodes = [
        TreeNode(node_id=0, token_id=10, depth=0, parent_id=-1, ancestors=[]),
        TreeNode(node_id=1, token_id=20, depth=1, parent_id=0, ancestors=[0]),
        TreeNode(node_id=2, token_id=21, depth=1, parent_id=0, ancestors=[0]),
        TreeNode(node_id=3, token_id=30, depth=2, parent_id=1, ancestors=[0, 1]),
    ]

    mask = build_tree_attention_mask(prefix_len, nodes)
    assert mask.shape == (8, 8)  # 4 prefix + 4 tree nodes

    # Prefix tokens follow causal mask
    assert np.array_equal(mask[:4, :4], np.tril(np.ones((4, 4), dtype=bool)))

    # Tree node 1 (global row 5) attends to prefix tokens 0..3 and ancestor node 0 (global col 4)
    assert np.all(mask[5, :4])
    assert mask[5, 4]  # attends to root node 0
    assert mask[5, 5]  # attends to self
    assert not mask[5, 6]  # cannot attend to sibling node 2!
    assert not mask[5, 7]  # cannot attend to future node 3!

    # Tree node 3 (global row 7) attends to prefix, root node 0, parent node 1, and self
    assert np.all(mask[7, :4])
    assert mask[7, 4]  # root node 0
    assert mask[7, 5]  # parent node 1
    assert not mask[7, 6]  # sibling branch node 2 masked out!
    assert mask[7, 7]  # self


def test_generate_tree_candidates():
    """Verify candidate tree generation correctly builds nodes and path combinations."""
    root_token = 5
    # Fake logits for 2 heads with vocab 10
    head0 = np.zeros((1, 1, 10))
    head0[0, 0, 7] = 2.0
    head0[0, 0, 8] = 1.0

    head1 = np.zeros((1, 1, 10))
    head1[0, 0, 2] = 3.0
    head1[0, 0, 4] = 2.0

    nodes, paths = generate_tree_candidates(
        root_token=root_token,
        medusa_logits=[head0, head1],
        top_k_per_head=[2, 2],
    )

    # Root (1) + Head 0 (2) + Head 1 (2 * 2 = 4) = 7 nodes total
    assert len(nodes) == 7
    assert nodes[0].token_id == root_token
    # 4 distinct leaf paths
    assert len(paths) == 4
    for p in paths:
        assert p[0] == 0  # starts at root
        assert len(p) == 3  # root -> depth 1 -> depth 2


def test_verify_tree_candidates_acceptance():
    """Verify tree verification accepts longest valid prefix and emits bonus token."""
    prefix_len = 3
    # Candidate tree
    nodes = [
        TreeNode(node_id=0, token_id=10, depth=0, parent_id=-1, ancestors=[]),
        TreeNode(node_id=1, token_id=20, depth=1, parent_id=0, ancestors=[0]),
        TreeNode(node_id=2, token_id=21, depth=1, parent_id=0, ancestors=[0]),
    ]
    paths = [[0, 1], [0, 2]]

    # Construct target logits such that node 1 is accepted (token 20)
    total_len = prefix_len + len(nodes)
    target_logits = np.zeros((1, total_len, 50))

    # At root position (prefix_len = 3), prediction is 20 (matching node 1)
    target_logits[0, prefix_len, 20] = 5.0
    # At node 1 position (prefix_len + 1 = 4), bonus token prediction is 42
    target_logits[0, prefix_len + 1, 42] = 5.0

    accepted_tokens, bonus = verify_tree_candidates(
        target_logits=target_logits,
        prefix_len=prefix_len,
        tree_nodes=nodes,
        tree_paths=paths,
        temperature=0.0,
    )

    assert accepted_tokens == [10, 20]
    assert bonus == 42


def test_generate_medusa_end_to_end():
    """Verify end-to-end Medusa speculative generation executes and emits tokens."""
    base_model = MiniTransformer(
        vocab_size=50,
        block_size=32,
        n_layer=2,
        n_head=2,
        d_model=32,
        d_ff=64,
    )
    base_model.eval()
    medusa_model = MedusaModel(base_model, num_heads=2)

    prompt = [1, 5, 10]
    tokens, stats = generate_medusa(
        model=medusa_model,
        prompt_tokens=prompt,
        max_new_tokens=10,
        temperature=0.0,
    )

    assert len(tokens) >= 1
    assert stats.total_tokens_emitted == len(tokens)
    assert stats.target_forward_passes > 0
    assert stats.tokens_per_target_pass > 0.0
