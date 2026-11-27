"""
Unit tests and analytical gradient check for ORPO (v0.8.0).
Pure NumPy verification of Odds Ratio Preference Optimization.
"""

import numpy as np
import pytest

from mini_transformer.orpo import ORPOLoss, train_orpo
from mini_transformer.model import MiniTransformer
from mini_transformer.optimizer import Adam


def test_orpo_loss_forward():
    loss_fn = ORPOLoss(beta=0.5, lambda_orpo=0.1)

    B, T_w, T_l, V = 2, 4, 4, 8
    np.random.seed(42)
    chosen_logits = np.random.randn(B, T_w, V)
    rejected_logits = np.random.randn(B, T_l, V)

    chosen_targets = np.random.randint(0, V, size=(B, T_w))
    rejected_targets = np.random.randint(0, V, size=(B, T_l))

    chosen_mask = np.ones((B, T_w))
    rejected_mask = np.ones((B, T_l))

    loss = loss_fn.forward(
        chosen_logits, chosen_targets, chosen_mask,
        rejected_logits, rejected_targets, rejected_mask
    )

    assert isinstance(loss, float)
    assert np.isfinite(loss)
    assert loss > 0.0

    metrics = loss_fn.last_metrics
    assert "loss" in metrics
    assert "sft_loss" in metrics
    assert "or_loss" in metrics
    assert "win_rate" in metrics
    assert 0.0 <= metrics["win_rate"] <= 1.0


def test_orpo_analytical_backward_gradcheck():
    """
    Finite-difference gradcheck for ORPO loss w.r.t chosen and rejected logits.
    """
    np.random.seed(1337)
    loss_fn = ORPOLoss(beta=0.5, lambda_orpo=0.2)

    B, T_w, T_l, V = 1, 3, 3, 4
    c_logits = np.random.randn(B, T_w, V) * 0.5
    r_logits = np.random.randn(B, T_l, V) * 0.5
    c_targets = np.array([[1, 2, 0]])
    r_targets = np.array([[0, 3, 1]])
    c_mask = np.ones((B, T_w))
    r_mask = np.ones((B, T_l))

    # Analytical forward & backward
    loss = loss_fn.forward(c_logits, c_targets, c_mask, r_logits, r_targets, r_mask)
    grad_c, grad_r = loss_fn.backward()

    eps = 1e-6
    # 1. Gradcheck chosen logits
    grad_c_num = np.zeros_like(c_logits)
    for b in range(B):
        for t in range(T_w):
            for v in range(V):
                orig = c_logits[b, t, v]
                c_logits[b, t, v] = orig + eps
                l_pos = loss_fn.forward(c_logits, c_targets, c_mask, r_logits, r_targets, r_mask)

                c_logits[b, t, v] = orig - eps
                l_neg = loss_fn.forward(c_logits, c_targets, c_mask, r_logits, r_targets, r_mask)

                c_logits[b, t, v] = orig
                grad_c_num[b, t, v] = (l_pos - l_neg) / (2 * eps)

    rel_error_c = np.max(np.abs(grad_c - grad_c_num) / (np.maximum(np.abs(grad_c), np.abs(grad_c_num)) + 1e-12))
    assert rel_error_c < 1e-4, f"ORPO chosen logits gradcheck failed! Rel error: {rel_error_c}"

    # 2. Gradcheck rejected logits
    grad_r_num = np.zeros_like(r_logits)
    for b in range(B):
        for t in range(T_l):
            for v in range(V):
                orig = r_logits[b, t, v]
                r_logits[b, t, v] = orig + eps
                l_pos = loss_fn.forward(c_logits, c_targets, c_mask, r_logits, r_targets, r_mask)

                r_logits[b, t, v] = orig - eps
                l_neg = loss_fn.forward(c_logits, c_targets, c_mask, r_logits, r_targets, r_mask)

                r_logits[b, t, v] = orig
                grad_r_num[b, t, v] = (l_pos - l_neg) / (2 * eps)

    rel_error_r = np.max(np.abs(grad_r - grad_r_num) / (np.maximum(np.abs(grad_r), np.abs(grad_r_num)) + 1e-12))
    assert rel_error_r < 1e-4, f"ORPO rejected logits gradcheck failed! Rel error: {rel_error_r}"
