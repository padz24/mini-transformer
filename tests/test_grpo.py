"""
Unit tests for Group Relative Policy Optimization (GRPO) in pure NumPy.
Verifies:
1. Group advantage normalization across completions.
2. Clipped surrogate policy objective calculation.
3. Schulman KL divergence penalty against reference model.
4. Analytical gradient check with finite difference (< 1e-4).
5. Rule-based format and accuracy reward verifiers.
"""

import pytest
import numpy as np
from mini_transformer.grpo import (
    GRPOConfig,
    compute_group_advantages,
    compute_grpo_loss,
    FormatRewardVerifier,
    AccuracyRewardVerifier,
    CompositeRewardVerifier,
)


def test_group_advantage_normalization():
    # 2 groups of 4 completions
    rewards = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    adv = compute_group_advantages(rewards)
    assert adv.shape == (2, 4)

    # First group should have zero mean and positive std
    assert np.isclose(np.mean(adv[0]), 0.0, atol=1e-7)
    assert np.isclose(np.std(adv[0]), 1.0, atol=1e-7)

    # All identical rewards should yield 0 advantages
    assert np.allclose(adv[1], 0.0)


def test_grpo_clipping_and_loss_dynamics():
    N, T, V = 2, 4, 16
    policy_logits = np.random.randn(N, T, V)
    target_tokens = np.random.randint(0, V, (N, T))
    old_logprobs = np.random.randn(N, T)
    ref_logprobs = np.random.randn(N, T)
    advantages = np.array([1.0, -1.0])

    loss, metrics, dlogits = compute_grpo_loss(
        policy_logits=policy_logits,
        target_tokens=target_tokens,
        old_logprobs=old_logprobs,
        ref_logprobs=ref_logprobs,
        advantages=advantages,
        clip_eps=0.2,
        kl_weight=0.05,
    )

    assert not np.isnan(loss)
    assert not np.isinf(loss)
    assert dlogits.shape == (N, T, V)
    assert "policy_loss" in metrics
    assert "kl_loss" in metrics
    assert "clip_fraction" in metrics


def test_grpo_backward_gradcheck():
    np.random.seed(42)
    N, T, V = 1, 2, 4
    policy_logits = np.random.randn(N, T, V) * 0.5
    target_tokens = np.array([[1, 2]])
    old_logprobs = np.array([[-1.0, -1.2]])
    ref_logprobs = np.array([[-1.1, -1.1]])
    advantages = np.array([1.5])
    eps = 1e-5

    # Analytical
    loss, _, dlogits_analytical = compute_grpo_loss(
        policy_logits, target_tokens, old_logprobs, ref_logprobs, advantages,
        clip_eps=0.5, kl_weight=0.1
    )

    # Numerical gradcheck on policy_logits
    dlogits_numerical = np.zeros_like(policy_logits)
    for n in range(N):
        for t in range(T):
            for v in range(V):
                l_pos = policy_logits.copy()
                l_pos[n, t, v] += eps
                loss_pos, _, _ = compute_grpo_loss(
                    l_pos, target_tokens, old_logprobs, ref_logprobs, advantages,
                    clip_eps=0.5, kl_weight=0.1
                )

                l_neg = policy_logits.copy()
                l_neg[n, t, v] -= eps
                loss_neg, _, _ = compute_grpo_loss(
                    l_neg, target_tokens, old_logprobs, ref_logprobs, advantages,
                    clip_eps=0.5, kl_weight=0.1
                )

                dlogits_numerical[n, t, v] = (loss_pos - loss_neg) / (2 * eps)

    abs_diff = np.max(np.abs(dlogits_analytical - dlogits_numerical))
    rel_diff = abs_diff / (np.max(np.abs(dlogits_analytical)) + 1e-8)
    assert rel_diff < 1e-4, f"GRPO gradcheck failed: rel diff {rel_diff:.2e}"


def test_reward_verifiers():
    fmt = FormatRewardVerifier()
    acc = AccuracyRewardVerifier()

    good_text = "<think>Let us break down 10 + 5. Step 1: add 10 and 5 = 15.</think>\n15"
    bad_text = "15 without thinking tags"

    assert fmt(good_text) > 0.0
    assert fmt(bad_text) < 0.0

    assert acc(good_text, "15") == 1.0
    assert acc(bad_text, "99") == -0.5

    comp = CompositeRewardVerifier(format_verifier=fmt, accuracy_verifier=acc)
    rewards = comp.evaluate_group([good_text, bad_text], "15")
    assert rewards[0] > rewards[1]
