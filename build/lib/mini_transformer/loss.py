"""
Cross-Entropy Loss Function implemented in pure NumPy.
Fulfills Unsur 7 and Tahap 4 of AGENT.md, enhanced for v0.5.0 (Milestone 1):
- Cross-Entropy Loss with Softmax integrated directly for maximum numerical stability.
- Optional target loss masking for Supervised Fine-Tuning (SFT).
- Analytical derivative:
    dL / dLogits = (probs - 1[targets]) * mask[:, :, None] / max(1.0, np.sum(mask))
"""

from typing import Optional
import numpy as np


class CrossEntropyLoss:
    def __init__(self, eps: float = 1e-12):
        self.eps = eps
        self.probs = None
        self.targets = None
        self.mask = None
        self.B = None
        self.T = None
        self.V = None
        self.orig_ndim = 3

    def forward(
        self,
        logits: np.ndarray,
        targets: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> float:
        """
        Computes categorical cross-entropy loss over 2D or 3D logits with optional target masking.

        Args:
            logits: (B, T, V) or (N, V) array of unnormalized logits.
            targets: (B, T) or (N,) integer array of ground truth token IDs.
            mask: Optional (B, T) or (N,) array with values in {0, 1} or boolean.
                  If provided, loss is computed only on positions where mask == 1.

        Returns:
            Scalar float cross-entropy loss.
        """
        self.orig_ndim = logits.ndim
        if logits.ndim == 2:
            logits = logits[:, None, :]
            targets = targets[:, None]
            if mask is not None:
                if mask.ndim == 1:
                    mask = mask[:, None]
                elif mask.ndim == 2 and mask.shape != (logits.shape[0], 1):
                    raise ValueError(
                        f"Mask shape {mask.shape} incompatible with 2D logits {logits.shape[:2]}"
                    )

        self.B, self.T, self.V = logits.shape
        self.targets = targets

        if mask is not None:
            if mask.shape != (self.B, self.T):
                raise ValueError(
                    f"Mask shape {mask.shape} does not match targets shape {(self.B, self.T)}"
                )
            self.mask = mask.astype(np.float64)
        else:
            self.mask = None

        # Numerically stable softmax: subtract max along vocabulary axis
        logits_max = np.max(logits, axis=-1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        self.probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

        # Extract predicted probability assigned to ground truth targets
        batch_idx = np.arange(self.B)[:, None]
        time_idx = np.arange(self.T)[None, :]
        target_probs = self.probs[batch_idx, time_idx, targets]

        # Negative log-likelihood
        nll = -np.log(target_probs + self.eps)

        if self.mask is not None:
            mask_sum = float(np.sum(self.mask))
            if mask_sum == 0.0:
                loss = 0.0
            else:
                loss = float(np.sum(self.mask * nll) / mask_sum)
        else:
            loss = float(np.mean(nll))

        return float(loss)

    def backward(self) -> np.ndarray:
        """
        Analytical gradient of Cross-Entropy Loss w.r.t logits:
        - Unmasked: dL / dLogits = (probs - 1[targets]) / (B * T)
        - Masked:   dL / dLogits = (probs - 1[targets]) * mask[:, :, None] / max(1.0, sum(mask))
        """
        grad = self.probs.copy()
        batch_idx = np.arange(self.B)[:, None]
        time_idx = np.arange(self.T)[None, :]
        grad[batch_idx, time_idx, self.targets] -= 1.0

        if self.mask is not None:
            mask_sum = float(np.sum(self.mask))
            if mask_sum == 0.0:
                grad = np.zeros_like(grad)
            else:
                grad = (grad * self.mask[:, :, None]) / mask_sum
        else:
            total_tokens = float(self.B * self.T)
            grad = grad / total_tokens

        if getattr(self, "orig_ndim", 3) == 2:
            return grad.squeeze(1)
        return grad
