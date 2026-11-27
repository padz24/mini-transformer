"""
Odds Ratio Preference Optimization (ORPO) in pure NumPy.
Fulfills v0.8.0 Roadmap Specification (Bagian 2: Pelatihan, Adaptasi & Penyelarasan Lanjutan).

Reference:
    Hong et al., "ORPO: Monolithic Preference Optimization without Reference Model" (2024).
    Unifies Supervised Fine-Tuning (SFT) and preference alignment into a single loss:
        L_ORPO = L_SFT(y_w) + lambda_orpo * L_OR
    where:
        odds(y|x) = P(y|x) / (1 - P(y|x))
        L_OR = -log sigma(beta * log(odds(y_w|x) / odds(y_l|x)))
    Analytical backward pass computes exact gradients w.r.t chosen and rejected logits.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


class ORPOLoss:
    """
    Monolithic Odds Ratio Preference Optimization (ORPO) Loss.
    Combines SFT cross-entropy loss with an odds-ratio penalty between winning and losing completions.
    """

    def __init__(
        self,
        beta: float = 0.5,
        lambda_orpo: float = 0.1,
        eps: float = 1e-12,
    ):
        if beta <= 0:
            raise ValueError(f"beta must be positive, got {beta}")
        if lambda_orpo < 0:
            raise ValueError(f"lambda_orpo must be non-negative, got {lambda_orpo}")

        self.beta = float(beta)
        self.lambda_orpo = float(lambda_orpo)
        self.eps = float(eps)

        # Cached forward variables for analytical backward pass
        self.c_logits: Optional[np.ndarray] = None
        self.r_logits: Optional[np.ndarray] = None
        self.c_targets: Optional[np.ndarray] = None
        self.r_targets: Optional[np.ndarray] = None
        self.c_mask: Optional[np.ndarray] = None
        self.r_mask: Optional[np.ndarray] = None
        self.c_probs: Optional[np.ndarray] = None
        self.r_probs: Optional[np.ndarray] = None

        self.c_avg_logp: Optional[np.ndarray] = None
        self.r_avg_logp: Optional[np.ndarray] = None
        self.c_lens: Optional[np.ndarray] = None
        self.r_lens: Optional[np.ndarray] = None
        self.log_odds_w: Optional[np.ndarray] = None
        self.log_odds_l: Optional[np.ndarray] = None
        self.odds_ratio: Optional[np.ndarray] = None
        self.z: Optional[np.ndarray] = None
        self.sig_neg_z: Optional[np.ndarray] = None
        self.B: int = 1

        self.last_metrics: Dict[str, float] = {}

    def forward(
        self,
        chosen_logits: np.ndarray,
        chosen_targets: np.ndarray,
        chosen_mask: np.ndarray,
        rejected_logits: np.ndarray,
        rejected_targets: np.ndarray,
        rejected_mask: np.ndarray,
    ) -> float:
        """
        Computes the combined ORPO loss = SFT + lambda * L_OR.
        
        Args:
            chosen_logits: (B, T_w, V) or (T_w, V)
            chosen_targets: (B, T_w) or (T_w,)
            chosen_mask: (B, T_w) or (T_w,)
            rejected_logits: (B, T_l, V) or (T_l, V)
            rejected_targets: (B, T_l) or (T_l,)
            rejected_mask: (B, T_l) or (T_l,)
        """
        c_logits = np.asarray(chosen_logits, dtype=np.float64)
        r_logits = np.asarray(rejected_logits, dtype=np.float64)
        c_targets = np.asarray(chosen_targets, dtype=np.int64)
        r_targets = np.asarray(rejected_targets, dtype=np.int64)
        c_mask = np.asarray(chosen_mask, dtype=np.float64)
        r_mask = np.asarray(rejected_mask, dtype=np.float64)

        if c_logits.ndim == 2:
            c_logits = c_logits[None, ...]
            c_targets = c_targets[None, ...]
            c_mask = c_mask[None, ...]
        if r_logits.ndim == 2:
            r_logits = r_logits[None, ...]
            r_targets = r_targets[None, ...]
            r_mask = r_mask[None, ...]

        B, T_w, V = c_logits.shape
        _, T_l, _ = r_logits.shape
        self.B = B

        # 1. Numerically stable softmax and log-probabilities
        c_max = np.max(c_logits, axis=-1, keepdims=True)
        c_exp = np.exp(c_logits - c_max)
        c_probs = c_exp / np.sum(c_exp, axis=-1, keepdims=True)
        c_probs = np.clip(c_probs, self.eps, 1.0)
        c_logp = np.log(c_probs)

        r_max = np.max(r_logits, axis=-1, keepdims=True)
        r_exp = np.exp(r_logits - r_max)
        r_probs = r_exp / np.sum(r_exp, axis=-1, keepdims=True)
        r_probs = np.clip(r_probs, self.eps, 1.0)
        r_logp = np.log(r_probs)

        # 2. Extract target token log-probs: (B, T)
        b_idx_w = np.arange(B)[:, None]
        t_idx_w = np.arange(T_w)[None, :]
        c_target_logp = c_logp[b_idx_w, t_idx_w, c_targets] * c_mask

        b_idx_l = np.arange(B)[:, None]
        t_idx_l = np.arange(T_l)[None, :]
        r_target_logp = r_logp[b_idx_l, t_idx_l, r_targets] * r_mask

        # 3. Response lengths and length-normalized average log-probabilities
        c_lens = np.maximum(1.0, np.sum(c_mask, axis=1))  # (B,)
        r_lens = np.maximum(1.0, np.sum(r_mask, axis=1))  # (B,)

        c_avg_logp = np.sum(c_target_logp, axis=1) / c_lens  # (B,)
        r_avg_logp = np.sum(r_target_logp, axis=1) / r_lens  # (B,)

        # SFT cross-entropy loss: - mean(c_avg_logp)
        sft_loss = - float(np.mean(c_avg_logp))

        # 4. Odds and Log-Odds:
        # log_odds = avg_logp - log(1 - exp(avg_logp))
        # Protect against avg_logp >= 0 (numerically bounded to -1e-7)
        c_clamped = np.minimum(-1e-7, c_avg_logp)
        r_clamped = np.minimum(-1e-7, r_avg_logp)

        # log(1 - exp(x)) = log(-expm1(x))
        log_one_minus_p_w = np.log(np.maximum(self.eps, -np.expm1(c_clamped)))
        log_one_minus_p_l = np.log(np.maximum(self.eps, -np.expm1(r_clamped)))

        log_odds_w = c_clamped - log_one_minus_p_w
        log_odds_l = r_clamped - log_one_minus_p_l

        # Odds ratio = odds_w / odds_l => log_or = log_odds_w - log_odds_l
        log_or = log_odds_w - log_odds_l
        z = self.beta * log_or  # (B,)

        # L_OR = softplus(-z) = log(1 + exp(-z))
        # Stable softplus:
        or_loss_per_sample = np.where(z > 0, np.log1p(np.exp(-z)), -z + np.log1p(np.exp(z)))
        or_loss = float(np.mean(or_loss_per_sample))

        total_loss = sft_loss + self.lambda_orpo * or_loss

        # Cache variables for backward
        self.c_logits = c_logits
        self.r_logits = r_logits
        self.c_targets = c_targets
        self.r_targets = r_targets
        self.c_mask = c_mask
        self.r_mask = r_mask
        self.c_probs = c_probs
        self.r_probs = r_probs
        self.c_lens = c_lens
        self.r_lens = r_lens
        self.c_avg_logp = c_avg_logp
        self.r_avg_logp = r_avg_logp
        self.log_odds_w = log_odds_w
        self.log_odds_l = log_odds_l
        self.z = z
        self.sig_neg_z = 1.0 / (1.0 + np.exp(np.clip(z, -50.0, 50.0)))  # sigma(-z)

        # Metrics
        win_rate = float(np.mean(log_odds_w > log_odds_l))
        margin = float(np.mean(log_or))
        self.last_metrics = {
            "loss": float(total_loss),
            "sft_loss": float(sft_loss),
            "or_loss": float(or_loss),
            "mean_log_odds_w": float(np.mean(log_odds_w)),
            "mean_log_odds_l": float(np.mean(log_odds_l)),
            "margin": margin,
            "win_rate": win_rate,
            "chosen_perplexity": float(np.exp(min(20.0, sft_loss))),
        }

        return float(total_loss)

    def backward(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Analytical backward pass for ORPO loss.
        Returns:
            Tuple of (grad_chosen_logits, grad_rejected_logits)
        """
        B = self.B
        T_w = self.c_logits.shape[1]
        T_l = self.r_logits.shape[1]
        V = self.c_logits.shape[2]

        # Factors:
        # C_w = 1 / (1 - exp(c_avg_logp))
        # C_l = 1 / (1 - exp(r_avg_logp))
        c_clamped = np.minimum(-1e-7, self.c_avg_logp)
        r_clamped = np.minimum(-1e-7, self.r_avg_logp)

        one_minus_p_w = np.maximum(self.eps, -np.expm1(c_clamped))
        one_minus_p_l = np.maximum(self.eps, -np.expm1(r_clamped))

        C_w = 1.0 / one_minus_p_w  # (B,)
        C_l = 1.0 / one_minus_p_l  # (B,)

        # alpha_w = (1.0 + lambda * beta * sig_neg_z * C_w) / (B * c_lens)
        # alpha_l = (lambda * beta * sig_neg_z * C_l) / (B * r_lens)
        alpha_w = (1.0 + self.lambda_orpo * self.beta * self.sig_neg_z * C_w) / (B * self.c_lens)  # (B,)
        alpha_l = (self.lambda_orpo * self.beta * self.sig_neg_z * C_l) / (B * self.r_lens)  # (B,)

        # Grad chosen logits:
        # For chosen: grad = alpha_w * (probs - one_hot) * mask
        grad_c = self.c_probs.copy()
        b_idx_w = np.arange(B)[:, None]
        t_idx_w = np.arange(T_w)[None, :]
        grad_c[b_idx_w, t_idx_w, self.c_targets] -= 1.0
        grad_c = grad_c * self.c_mask[:, :, None] * alpha_w[:, None, None]

        # Grad rejected logits:
        # dL/d(r_logits) = - alpha_l * (probs - one_hot) * mask = alpha_l * (one_hot - probs) * mask
        b_idx_l = np.arange(B)[:, None]
        t_idx_l = np.arange(T_l)[None, :]
        grad_r = np.zeros_like(self.r_probs)
        grad_r[b_idx_l, t_idx_l, self.r_targets] += 1.0
        grad_r = (grad_r - self.r_probs) * alpha_l[:, None, None] * self.r_mask[:, :, None]

        return grad_c, grad_r


def train_orpo(
    model: Any,
    dataset: List[Dict[str, Any]],
    optimizer: Any,
    epochs: int = 1,
    batch_size: int = 2,
    beta: float = 0.5,
    lambda_orpo: float = 0.1,
    verbose: bool = False,
) -> List[Dict[str, float]]:
    """
    End-to-end ORPO training loop for preference alignment.
    """
    loss_fn = ORPOLoss(beta=beta, lambda_orpo=lambda_orpo)
    history: List[Dict[str, float]] = []

    for ep in range(epochs):
        indices = np.random.permutation(len(dataset))
        for start_idx in range(0, len(dataset), batch_size):
            batch_indices = indices[start_idx : start_idx + batch_size]
            batch_items = [dataset[i] for i in batch_indices]

            # Collate batch
            c_tokens = np.array([item["chosen_tokens"] for item in batch_items], dtype=np.int64)
            c_targets = np.array([item["chosen_targets"] for item in batch_items], dtype=np.int64)
            c_mask = np.array([item["chosen_mask"] for item in batch_items], dtype=np.float64)

            r_tokens = np.array([item["rejected_tokens"] for item in batch_items], dtype=np.int64)
            r_targets = np.array([item["rejected_targets"] for item in batch_items], dtype=np.int64)
            r_mask = np.array([item["rejected_mask"] for item in batch_items], dtype=np.float64)

            # Forward passes
            c_logits = model.forward(c_tokens)
            # Cache chosen activations if needed or do separate forward
            loss = loss_fn.forward(c_logits, c_targets, c_mask, model.forward(r_tokens), r_targets, r_mask)

            # Backward pass
            grad_c, grad_r = loss_fn.backward()

            # Zero grads and step
            optimizer.zero_grad()
            # Backward through chosen
            model.forward(c_tokens)
            model.backward(grad_c)
            # Backward through rejected
            model.forward(r_tokens)
            model.backward(grad_r)

            optimizer.step()
            history.append(dict(loss_fn.last_metrics))

    return history
