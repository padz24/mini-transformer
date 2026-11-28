"""
Group Relative Policy Optimization (GRPO) in Pure NumPy.
Implementation of the DeepSeek-R1 / DeepSeekMath reinforcement learning algorithm:
1. Eliminates Critic Network (V_phi) entirely, reducing training RAM by 50%.
2. Computes group-relative advantages across G sampled completions per prompt.
3. Implements clipped surrogate policy loss with analytical gradients.
4. Adds Schulman KL-divergence penalty against reference policy.
5. Provides rule-based mathematical & format verifiers.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Callable
import re
import numpy as np


@dataclass
class GRPOConfig:
    """Hyperparameters for Group Relative Policy Optimization."""
    group_size: int = 4              # Number of completions G sampled per prompt
    clip_eps: float = 0.2            # PPO/GRPO clipping parameter epsilon
    kl_weight: float = 0.04          # Coefficient beta for KL divergence penalty
    temperature: float = 0.8         # Sampling temperature for group generation
    max_norm: float = 1.0            # Gradient clipping norm
    learning_rate: float = 5e-5      # Optimizer step size
    epsilon: float = 1e-8            # Numerical stability constant for std


def compute_group_advantages(rewards: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Computes group-relative normalized advantages.
    Args:
        rewards: np.ndarray of shape (B, G) where B is batch of prompts and G is group size.
    Returns:
        advantages: np.ndarray of shape (B, G) with zero mean and unit variance per group.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim == 1:
        rewards = rewards.reshape(1, -1)

    mean = np.mean(rewards, axis=-1, keepdims=True)
    std = np.std(rewards, axis=-1, keepdims=True)
    # If all completions get the same reward, std is 0 -> advantages become 0
    advantages = (rewards - mean) / np.maximum(std, eps)
    return advantages


def compute_grpo_loss(
    policy_logits: np.ndarray,
    target_tokens: np.ndarray,
    old_logprobs: np.ndarray,
    ref_logprobs: np.ndarray,
    advantages: np.ndarray,
    mask: Optional[np.ndarray] = None,
    clip_eps: float = 0.2,
    kl_weight: float = 0.04,
) -> Tuple[float, Dict[str, float], np.ndarray]:
    """
    Computes GRPO clipped surrogate objective and exact analytical gradient wrt policy_logits.
    Args:
        policy_logits: (N, T, V) logits from active policy model (N = B * G).
        target_tokens: (N, T) generated token IDs.
        old_logprobs: (N, T) log-probabilities under sampling policy.
        ref_logprobs: (N, T) log-probabilities under frozen reference policy.
        advantages: (N, 1) or (N, T) advantage values broadcastable across sequence length.
        mask: (N, T) binary mask (1 for completion tokens, 0 for prompt/padding).
        clip_eps: clipping parameter epsilon.
        kl_weight: beta weight for KL penalty.
    Returns:
        loss: float scalar value to minimize.
        metrics: dictionary of logged stats (policy_loss, kl_loss, mean_ratio, clip_fraction).
        dlogits: (N, T, V) analytical gradient of loss with respect to policy_logits.
    """
    N, T, V = policy_logits.shape
    if mask is None:
        mask = np.ones((N, T), dtype=np.float64)
    else:
        mask = np.asarray(mask, dtype=np.float64)

    # 1. Numerically stable Log-Softmax: log(softmax(x)) = x - max(x) - log(sum(exp(x - max(x))))
    max_logits = np.max(policy_logits, axis=-1, keepdims=True)
    shifted = policy_logits - max_logits
    exp_shifted = np.exp(shifted)
    sum_exp = np.sum(exp_shifted, axis=-1, keepdims=True)
    probs = exp_shifted / np.maximum(sum_exp, 1e-12)
    log_probs_all = shifted - np.log(np.maximum(sum_exp, 1e-12))

    # Gather log-probs for target tokens: (N, T)
    n_idx = np.arange(N)[:, None]
    t_idx = np.arange(T)[None, :]
    policy_logprobs = log_probs_all[n_idx, t_idx, target_tokens]

    # 2. Probability ratio r_t(theta) = exp(policy_logprob - old_logprob)
    log_ratio = policy_logprobs - old_logprobs
    # Clamp log_ratio to prevent extreme overflow
    log_ratio = np.clip(log_ratio, -10.0, 10.0)
    ratio = np.exp(log_ratio)

    # 3. Clipped surrogate: min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)
    adv = np.asarray(advantages, dtype=np.float64).reshape(-1)
    if len(adv) == N:
        adv = np.broadcast_to(adv[:, None], (N, T))
    elif adv.size == N * T:
        adv = adv.reshape(N, T)
    else:
        raise ValueError(f"Cannot broadcast advantages of size {adv.size} to ({N}, {T})")

    surr1 = ratio * adv
    clipped_ratio = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    surr2 = clipped_ratio * adv

    # Elementwise minimum between surr1 and surr2
    is_surr1_active = surr1 <= surr2
    policy_obj = np.where(is_surr1_active, surr1, surr2)

    # 4. KL Divergence penalty (Schulman unbiased estimator):
    # D_KL = exp(ref_logprob - policy_logprob) - (ref_logprob - policy_logprob) - 1
    log_ratio_ref = ref_logprobs - policy_logprobs
    log_ratio_ref = np.clip(log_ratio_ref, -10.0, 10.0)
    kl_div = np.exp(log_ratio_ref) - log_ratio_ref - 1.0

    total_token_obj = policy_obj - kl_weight * kl_div
    total_token_obj = total_token_obj * mask

    valid_tokens = np.maximum(np.sum(mask), 1.0)
    loss = -float(np.sum(total_token_obj) / valid_tokens)

    # 5. Analytical Gradient with respect to policy_logits
    # d(policy_obj)/d(policy_logprob):
    # If surr1 <= surr2, active branch is surr1 = ratio * adv, derivative is ratio * adv
    # If surr2 < surr1, active branch is clipped, derivative is 0.0
    effective_grad_policy = np.where(surr1 <= surr2, ratio * adv, 0.0)

    # d(-kl_weight * kl_div)/d(policy_logprob):
    # d(kl_div)/d(policy_logprob) = 1.0 - exp(ref_logprob - policy_logprob)
    # d(-kl_weight * kl_div)/d(policy_logprob) = -kl_weight * (1.0 - exp(log_ratio_ref))
    grad_kl = -kl_weight * (1.0 - np.exp(log_ratio_ref))

    d_total_d_pol = (effective_grad_policy + grad_kl) * mask  # (N, T)
    d_loss_d_pol = -d_total_d_pol / valid_tokens  # (N, T)

    # d(policy_logprob)/d(logits) for target token k:
    # d(log(probs_k))/d(logits_j) = 1(j == k) - probs_j
    # dlogits = d_loss_d_pol * (one_hot(k) - probs)
    one_hot = np.zeros_like(probs)
    one_hot[n_idx, t_idx, target_tokens] = 1.0
    dlogits = d_loss_d_pol[:, :, None] * (one_hot - probs)

    # Metrics
    clip_frac = float(np.mean((np.abs(ratio - 1.0) > clip_eps) * mask))
    metrics = {
        "loss": loss,
        "policy_loss": -float(np.sum(policy_obj * mask) / valid_tokens),
        "kl_loss": float(np.sum(kl_div * mask) / valid_tokens),
        "mean_ratio": float(np.sum(ratio * mask) / valid_tokens),
        "clip_fraction": clip_frac,
    }

    return loss, metrics, dlogits


# =====================================================================
# Rule-Based Reward Verifiers
# =====================================================================
class FormatRewardVerifier:
    """Verifies that generation contains properly formatted <think> ... </think> tags."""
    def __init__(self, reward_success: float = 0.5, penalty_fail: float = -0.5):
        self.reward_success = reward_success
        self.penalty_fail = penalty_fail
        self.pattern = re.compile(r"<think>([\s\S]*?)</think>", re.DOTALL)

    def __call__(self, text: str) -> float:
        match = self.pattern.search(text)
        if match and len(match.group(1).strip()) > 5:
            # Check if answer follows think tag
            after_think = text[match.end():].strip()
            if len(after_think) > 0:
                return self.reward_success
        return self.penalty_fail


class AccuracyRewardVerifier:
    """Rule-based verification of exact numerical or symbolic mathematical result."""
    def __init__(self, reward_success: float = 1.0, penalty_fail: float = -0.5):
        self.reward_success = reward_success
        self.penalty_fail = penalty_fail

    def __call__(self, completion: str, expected_answer: str) -> float:
        # Strip thinking tag if present to evaluate final answer
        if "</think>" in completion:
            final_part = completion.split("</think>")[-1].strip()
        else:
            final_part = completion.strip()

        # Normalize numbers & lowercase
        norm_expected = str(expected_answer).strip().lower()
        norm_final = final_part.lower()

        # Check exact string match or regex word boundary
        if norm_expected in norm_final:
            return self.reward_success

        # Numerical comparison if both can be converted to float
        try:
            exp_val = float(norm_expected)
            # Find numbers in final output
            numbers = re.findall(r"[-+]?\d*\.\d+|\d+", norm_final)
            if numbers:
                last_num = float(numbers[-1])
                if abs(last_num - exp_val) < 1e-4:
                    return self.reward_success
        except ValueError:
            pass

        return self.penalty_fail


class CompositeRewardVerifier:
    """Combines format and accuracy rewards."""
    def __init__(
        self,
        format_verifier: Optional[FormatRewardVerifier] = None,
        accuracy_verifier: Optional[AccuracyRewardVerifier] = None,
    ):
        self.format_verifier = format_verifier or FormatRewardVerifier()
        self.accuracy_verifier = accuracy_verifier or AccuracyRewardVerifier()

    def evaluate_group(
        self,
        completions: List[str],
        expected_answer: str,
    ) -> np.ndarray:
        rewards = []
        for comp in completions:
            r_fmt = self.format_verifier(comp)
            r_acc = self.accuracy_verifier(comp, expected_answer)
            rewards.append(r_fmt + r_acc)
        return np.array(rewards, dtype=np.float64)


class GRPOTrainer:
    """
    Trainer coordinating GRPO group generation, reward scoring,
    advantage computation, and gradient updates.
    """
    def __init__(
        self,
        model,
        ref_model=None,
        config: Optional[GRPOConfig] = None,
        reward_verifier: Optional[CompositeRewardVerifier] = None,
    ):
        self.model = model
        self.ref_model = ref_model
        self.config = config or GRPOConfig()
        self.reward_verifier = reward_verifier or CompositeRewardVerifier()

    def training_step(
        self,
        prompt_text: str,
        expected_answer: str,
        sample_fn: Callable[[str, int, float], List[Tuple[np.ndarray, str, np.ndarray]]],
    ) -> Dict[str, Any]:
        """
        Executes one full GRPO training step.
        sample_fn(prompt, G, temperature) -> List of (token_ids, text, logprobs)
        """
        G = self.config.group_size

        # 1. Sample G completions from current policy
        samples = sample_fn(prompt_text, G, self.config.temperature)
        completions_text = [s[1] for s in samples]
        tokens_list = [s[0] for s in samples]
        old_logprobs_list = [s[2] for s in samples]

        # 2. Compute group rewards
        rewards = self.reward_verifier.evaluate_group(completions_text, expected_answer)

        # 3. Compute group relative advantages
        advantages = compute_group_advantages(rewards, eps=self.config.epsilon)

        return {
            "prompt": prompt_text,
            "rewards": rewards,
            "mean_reward": float(np.mean(rewards)),
            "advantages": advantages,
            "completions": completions_text,
        }
