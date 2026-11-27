"""
Unit tests for Sparse Mixture-of-Experts (MoE) in pure NumPy.
Verifies Top-2 Gating, Auxiliary Load-Balancing Loss, Capacity Limits, and 25% Active Compute.
"""

import pytest
import numpy as np

from mini_transformer.moe import MoEConfig, MoEGate, SparseMoE
from mini_transformer.block import TransformerBlock


def test_moe_config_init():
    cfg = MoEConfig(d_model=128, num_experts=8, top_k=2)
    assert cfg.d_model == 128
    assert cfg.num_experts == 8
    assert cfg.top_k == 2
    assert cfg.capacity_factor == 1.25
    assert cfg.aux_loss_weight == 0.01


def test_moe_gate_routing_shape_and_sum():
    gate = MoEGate(d_model=64, num_experts=8, top_k=2, seed=42)
    X = np.random.randn(4, 16, 64).astype(np.float32)

    topk_weights, topk_indices, router_probs, aux_loss = gate.forward(X, is_training=False)

    N = 4 * 16
    assert topk_weights.shape == (N, 2)
    assert topk_indices.shape == (N, 2)
    assert router_probs.shape == (N, 8)

    # Weights must sum to 1.0 for each token
    sums = np.sum(topk_weights, axis=-1)
    np.testing.assert_allclose(sums, 1.0, atol=1e-5)

    # Indices must be in [0, 7]
    assert np.all(topk_indices >= 0)
    assert np.all(topk_indices < 8)

    # Top-k indices per token must be distinct
    assert np.all(topk_indices[:, 0] != topk_indices[:, 1])


def test_moe_aux_loss_and_entropy():
    gate = MoEGate(d_model=64, num_experts=8, top_k=2, aux_loss_weight=0.01, seed=42)
    X = np.random.randn(8, 32, 64).astype(np.float32)

    topk_weights, topk_indices, router_probs, aux_loss = gate.forward(X, is_training=True)

    assert aux_loss > 0.0
    assert gate.last_entropy > 0.0
    assert len(gate.last_expert_counts) == 8
    assert np.sum(gate.last_expert_counts) == 8 * 32 * 2


def test_moe_gate_backward_shape():
    gate = MoEGate(d_model=32, num_experts=4, top_k=2, seed=42)
    X = np.random.randn(2, 8, 32).astype(np.float32)

    topk_weights, topk_indices, router_probs, aux_loss = gate.forward(X, is_training=True)

    grad_topk_weights = np.ones_like(topk_weights)
    dX = gate.backward(grad_topk_weights)

    assert dX.shape == X.shape
    assert gate.grads["W_g"].shape == gate.params["W_g"].shape
    assert not np.isnan(dX).any()


def test_sparse_moe_forward_backward_shapes():
    moe = SparseMoE(d_model=64, num_experts=8, top_k=2, seed=42)
    X = np.random.randn(2, 12, 64).astype(np.float32)

    # Forward
    Y = moe.forward(X)
    assert Y.shape == X.shape
    assert not np.isnan(Y).any()

    # Backward
    dY = np.random.randn(*Y.shape).astype(np.float32)
    dX = moe.backward(dY)
    assert dX.shape == X.shape
    assert not np.isnan(dX).any()


def test_sparse_moe_active_compute_ratio():
    moe = SparseMoE(d_model=64, num_experts=8, top_k=2, seed=42)
    X = np.random.randn(4, 16, 64).astype(np.float32)
    moe.forward(X)

    dist = moe.get_expert_distribution()
    assert dist["active_compute_ratio"] == 0.25  # Exactly 25% (2 / 8)
    assert "routing_entropy" in dist
    assert "aux_loss" in dist
    assert len(dist["expert_counts"]) == 8


def test_sparse_moe_capacity_factor():
    # Tight capacity factor
    moe = SparseMoE(d_model=32, num_experts=4, top_k=2, capacity_factor=1.0, seed=42)
    X = np.random.randn(4, 16, 32).astype(np.float32)

    Y = moe.forward(X)
    assert Y.shape == X.shape
    dY = np.ones_like(Y)
    dX = moe.backward(dY)
    assert dX.shape == X.shape


def test_transformer_block_moe_integration():
    block = TransformerBlock(
        d_model=64,
        n_heads=2,
        activation="moe",
        num_experts=8,
        top_k=2,
    )
    X = np.random.randn(2, 10, 64).astype(np.float32)
    Y = block.forward(X)

    assert Y.shape == X.shape
    assert not np.isnan(Y).any()
