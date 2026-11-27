"""
mini_transformer/simpo.py
Simple Preference Optimization (SimPO) in pure NumPy.

Fulfills Milestone 2 & v0.7.0 M3B (SimPO Preference Alignment, Regularization & Multi-Metric Evaluation):
- SimPOLoss: Reference-free preference loss with sequence length normalization, target reward margin,
  optional label smoothing, chosen SFT NLL anchor, reference-free KL-like margin anchor, and last_metrics.
- create_preference_dataset: Tokenizes and formats preference pairs (dicts, tuples, or pre-tokenized dicts)
  into shifted autoregressive inputs, targets, and response masks.
- evaluate_simpo: Mode-safe held-out preference evaluation without mutating model weights or gradients.
- train_simpo: End-to-end preference alignment training pipeline tracking loss, margin, win-rate,
  perplexity, response lengths, and periodic held-out validation metrics.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


class SimPOLoss:
    """
    Reference-Free Simple Preference Optimization (SimPO) Loss with optional regularization.

    Reference:
        SimPO: Simple Preference Optimization with a Reference-Free Objective
        r(x, y) = (beta / |y|) * sum_{t=1}^T M_t * log P_{t, y_t}
        Delta r = r(x, y_w) - r(x, y_l)
        u = Delta r - gamma
        L_pref = (1 - ls) * softplus(-u) + ls * softplus(u)
        L_sft  = sft_weight * (-mean(chosen_avg_logp))
        L_kl   = kl_weight * 0.5 * mean(u^2)
        L = mean(L_pref) + L_sft + L_kl
    """

    def __init__(
        self,
        beta: float = 2.0,
        gamma: float = 1.0,
        label_smoothing: float = 0.0,
        sft_weight: float = 0.0,
        kl_weight: float = 0.0,
        eps: float = 1e-12,
    ):
        if not np.isfinite(beta) or beta <= 0.0:
            raise ValueError(f"beta must be positive, got {beta}")
        if not np.isfinite(gamma):
            raise ValueError(f"gamma must be finite, got {gamma}")
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        if not np.isfinite(label_smoothing) or not (0.0 <= label_smoothing < 0.5):
            raise ValueError(f"label_smoothing must be in [0.0, 0.5), got {label_smoothing}")
        if not np.isfinite(sft_weight) or sft_weight < 0.0:
            raise ValueError(f"sft_weight must be non-negative, got {sft_weight}")
        if not np.isfinite(kl_weight) or kl_weight < 0.0:
            raise ValueError(f"kl_weight must be non-negative, got {kl_weight}")

        self.beta = float(beta)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.sft_weight = float(sft_weight)
        self.kl_weight = float(kl_weight)
        self.eps = float(eps)

        # Cached state for backward pass and metrics
        self.c_probs: Optional[np.ndarray] = None
        self.r_probs: Optional[np.ndarray] = None
        self.c_targets: Optional[np.ndarray] = None
        self.r_targets: Optional[np.ndarray] = None
        self.c_mask: Optional[np.ndarray] = None
        self.r_mask: Optional[np.ndarray] = None
        self.c_lens: Optional[np.ndarray] = None
        self.r_lens: Optional[np.ndarray] = None
        self.c_avg_logp: Optional[np.ndarray] = None
        self.r_avg_logp: Optional[np.ndarray] = None
        self.B: int = 0
        self.T_w: int = 0
        self.T_l: int = 0
        self.V: int = 0
        self.orig_ndim_c: int = 3
        self.orig_ndim_r: int = 3

        # Computed metrics
        self.r_w: Optional[np.ndarray] = None
        self.r_l: Optional[np.ndarray] = None
        self.delta_r: Optional[np.ndarray] = None
        self.u: Optional[np.ndarray] = None
        self.loss: Optional[float] = None
        self.rewards_chosen: Optional[np.ndarray] = None
        self.rewards_rejected: Optional[np.ndarray] = None
        self.margin: Optional[np.ndarray] = None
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
        Computes reference-free SimPO preference loss with optional regularization.

        Args:
            chosen_logits: Unnormalized logits for winning responses (B, T_w, V) or (T_w, V).
            chosen_targets: Ground-truth target token IDs for winning responses (B, T_w) or (T_w,).
            chosen_mask: Loss mask for winning responses (1.0 for response, 0.0 for prompt/pad).
            rejected_logits: Unnormalized logits for losing responses (B, T_l, V) or (T_l, V).
            rejected_targets: Ground-truth target token IDs for losing responses (B, T_l) or (T_l,).
            rejected_mask: Loss mask for losing responses (1.0 for response, 0.0 for prompt/pad).

        Returns:
            Scalar loss as float.
        """
        chosen_logits = np.asarray(chosen_logits)
        rejected_logits = np.asarray(rejected_logits)
        chosen_targets = np.asarray(chosen_targets)
        chosen_mask = np.asarray(chosen_mask)
        rejected_targets = np.asarray(rejected_targets)
        rejected_mask = np.asarray(rejected_mask)

        if chosen_logits.ndim not in (2, 3):
            raise ValueError(f"chosen_logits must be 2D or 3D, got {chosen_logits.ndim}D")
        if rejected_logits.ndim not in (2, 3):
            raise ValueError(f"rejected_logits must be 2D or 3D, got {rejected_logits.ndim}D")

        self.orig_ndim_c = chosen_logits.ndim
        self.orig_ndim_r = rejected_logits.ndim

        # Expand 2D inputs to 3D with batch dimension B=1
        if chosen_logits.ndim == 2:
            chosen_logits = chosen_logits[None, :, :]
            chosen_targets = chosen_targets[None, :]
            chosen_mask = chosen_mask[None, :]

        if rejected_logits.ndim == 2:
            rejected_logits = rejected_logits[None, :, :]
            rejected_targets = rejected_targets[None, :]
            rejected_mask = rejected_mask[None, :]

        if chosen_logits.shape[0] != rejected_logits.shape[0]:
            raise ValueError(
                f"Batch size mismatch: chosen={chosen_logits.shape[0]} vs rejected={rejected_logits.shape[0]}"
            )
        if chosen_logits.shape[2] != rejected_logits.shape[2]:
            raise ValueError(
                f"Vocab size mismatch: chosen={chosen_logits.shape[2]} vs rejected={rejected_logits.shape[2]}"
            )

        self.B, self.T_w, self.V = chosen_logits.shape
        _, self.T_l, _ = rejected_logits.shape

        # Verify shapes
        if chosen_targets.shape != (self.B, self.T_w):
            raise ValueError(
                f"chosen_targets shape {chosen_targets.shape} does not match (B={self.B}, T_w={self.T_w})"
            )
        if chosen_mask.shape != (self.B, self.T_w):
            raise ValueError(
                f"chosen_mask shape {chosen_mask.shape} does not match (B={self.B}, T_w={self.T_w})"
            )
        if rejected_targets.shape != (self.B, self.T_l):
            raise ValueError(
                f"rejected_targets shape {rejected_targets.shape} does not match (B={self.B}, T_l={self.T_l})"
            )
        if rejected_mask.shape != (self.B, self.T_l):
            raise ValueError(
                f"rejected_mask shape {rejected_mask.shape} does not match (B={self.B}, T_l={self.T_l})"
            )

        c_mask_f64 = chosen_mask.astype(np.float64)
        r_mask_f64 = rejected_mask.astype(np.float64)

        # Validate response lengths: response mask sum for any sample cannot be zero
        c_lens = np.sum(c_mask_f64, axis=-1)
        r_lens = np.sum(r_mask_f64, axis=-1)
        if np.any(c_lens <= 0.0) or np.any(r_lens <= 0.0):
            raise ValueError(
                "Response mask cannot be all zeros for any sample (response length |y| must be > 0)"
            )

        self.c_lens = c_lens
        self.r_lens = r_lens
        self.c_targets = chosen_targets.astype(np.int64)
        self.r_targets = rejected_targets.astype(np.int64)
        self.c_mask = c_mask_f64
        self.r_mask = r_mask_f64

        c_logits_f64 = chosen_logits.astype(np.float64, copy=False)
        r_logits_f64 = rejected_logits.astype(np.float64, copy=False)

        # 1. Chosen log probabilities with float64 numerical stability
        c_max = np.max(c_logits_f64, axis=-1, keepdims=True)
        c_exp = np.exp(c_logits_f64 - c_max)
        c_sum_exp = np.sum(c_exp, axis=-1, keepdims=True)
        self.c_probs = c_exp / c_sum_exp
        c_log_probs = (c_logits_f64 - c_max) - np.log(c_sum_exp)

        b_idx_c = np.arange(self.B)[:, None]
        t_idx_c = np.arange(self.T_w)[None, :]
        c_target_lp = c_log_probs[b_idx_c, t_idx_c, self.c_targets]
        c_avg_lp = np.sum(c_target_lp * self.c_mask, axis=-1) / self.c_lens
        self.c_avg_logp = c_avg_lp
        self.r_w = self.beta * c_avg_lp

        # 2. Rejected log probabilities with float64 numerical stability
        r_max = np.max(r_logits_f64, axis=-1, keepdims=True)
        r_exp = np.exp(r_logits_f64 - r_max)
        r_sum_exp = np.sum(r_exp, axis=-1, keepdims=True)
        self.r_probs = r_exp / r_sum_exp
        r_log_probs = (r_logits_f64 - r_max) - np.log(r_sum_exp)

        b_idx_r = np.arange(self.B)[:, None]
        t_idx_r = np.arange(self.T_l)[None, :]
        r_target_lp = r_log_probs[b_idx_r, t_idx_r, self.r_targets]
        r_avg_lp = np.sum(r_target_lp * self.r_mask, axis=-1) / self.r_lens
        self.r_avg_logp = r_avg_lp
        self.r_l = self.beta * r_avg_lp

        # 3. Preference Margin & SimPO loss with optional regularization
        self.delta_r = self.r_w - self.r_l
        self.u = self.delta_r - self.gamma
        self.rewards_chosen = self.r_w
        self.rewards_rejected = self.r_l
        self.margin = self.delta_r

        ls = self.label_smoothing
        if ls == 0.0:
            pref_losses = np.logaddexp(0.0, -self.u)
        else:
            pref_losses = (1.0 - ls) * np.logaddexp(0.0, -self.u) + ls * np.logaddexp(0.0, self.u)

        total_loss = float(np.mean(pref_losses))

        mean_chosen_nll = float(-np.mean(c_avg_lp))
        if self.sft_weight > 0.0:
            total_loss += self.sft_weight * mean_chosen_nll
        if self.kl_weight > 0.0:
            total_loss += self.kl_weight * 0.5 * float(np.mean(self.u ** 2))

        self.loss = float(total_loss)
        self.last_metrics = {
            "loss": self.loss,
            "win_rate": float(np.mean(self.delta_r > 0.0)),
            "mean_margin": float(np.mean(self.delta_r)),
            "mean_reward_chosen": float(np.mean(self.r_w)),
            "mean_reward_rejected": float(np.mean(self.r_l)),
            "perplexity": float(np.exp(min(mean_chosen_nll, 700.0))),
            "avg_chosen_length": float(np.mean(self.c_lens)),
            "avg_rejected_length": float(np.mean(self.r_lens)),
        }
        return self.loss

    def backward(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes analytical gradients w.r.t chosen logits and rejected logits.

        Formulas:
            d_b = sigma(-u_b) - label_smoothing - kl_weight * u_b
            c_weight_b = (d_b * beta + sft_weight) / (B * |y_w,b|)
            r_weight_b = (-d_b * beta) / (B * |y_l,b|)
            grad_chosen = c_weight * M^w * (P^w - 1_{y^w})
            grad_rejected = r_weight * M^l * (P^l - 1_{y^l})

        Returns:
            Tuple of (grad_chosen_logits, grad_rejected_logits) matching forward input shapes.
        """
        if self.c_probs is None or self.r_probs is None:
            raise RuntimeError("forward() must be called before backward()")

        # Numerically stable computation of sigma(-u) = 1 - sigma(u)
        # Avoids overflow in unselected branches across extreme u values
        u_pos = np.maximum(self.u, 0.0)
        u_neg = np.minimum(self.u, 0.0)
        pos_branch = np.exp(-u_pos) / (1.0 + np.exp(-u_pos))
        neg_branch = 1.0 / (1.0 + np.exp(u_neg))
        sig_neg_u = np.where(self.u >= 0.0, pos_branch, neg_branch)

        d_b = sig_neg_u - self.label_smoothing
        if self.kl_weight > 0.0:
            d_b = d_b - self.kl_weight * self.u

        # Chosen logits gradient
        c_weight = ((d_b * self.beta + self.sft_weight) / (self.B * self.c_lens))[:, None, None]
        c_factor = c_weight * self.c_mask[:, :, None]
        grad_chosen = c_factor * self.c_probs
        b_idx_c = np.arange(self.B)[:, None]
        t_idx_c = np.arange(self.T_w)[None, :]
        grad_chosen[b_idx_c, t_idx_c, self.c_targets] -= c_factor.squeeze(-1)

        # Rejected logits gradient
        r_weight = ((-d_b * self.beta) / (self.B * self.r_lens))[:, None, None]
        r_factor = r_weight * self.r_mask[:, :, None]
        grad_rejected = r_factor * self.r_probs
        b_idx_r = np.arange(self.B)[:, None]
        t_idx_r = np.arange(self.T_l)[None, :]
        grad_rejected[b_idx_r, t_idx_r, self.r_targets] -= r_factor.squeeze(-1)

        # Squeeze back to 2D if input was 2D
        if self.orig_ndim_c == 2:
            grad_chosen = grad_chosen.squeeze(0)
        if self.orig_ndim_r == 2:
            grad_rejected = grad_rejected.squeeze(0)

        return grad_chosen, grad_rejected


def _validate_max_length(max_length: Optional[int]) -> Optional[int]:
    """Validates optional max_length is a positive integer (>= 1)."""
    if max_length is None:
        return None
    if isinstance(max_length, bool) or not isinstance(max_length, (int, np.integer)) or int(max_length) < 1:
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")
    return int(max_length)


def _is_single_pair_element(el: Any) -> bool:
    """Returns True if el looks like a prompt/chosen/rejected field rather than a dataset item."""
    return isinstance(el, (str, np.ndarray)) or (
        isinstance(el, list) and (len(el) == 0 or isinstance(el[0], (int, np.integer, dict)))
    )


def _truncate_pretokenized(
    inp: np.ndarray,
    tgt: np.ndarray,
    mask: np.ndarray,
    max_length: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Truncates pre-tokenized 2D (B, T) arrays to max_length while preserving active response tokens."""
    if inp.shape[1] <= max_length:
        return inp, tgt, mask
    if np.all(mask[:, :max_length].sum(axis=1) > 0.0):
        return inp[:, :max_length], tgt[:, :max_length], mask[:, :max_length]
    if np.all(mask[:, -max_length:].sum(axis=1) > 0.0):
        return inp[:, -max_length:], tgt[:, -max_length:], mask[:, -max_length:]
    B = inp.shape[0]
    out_inp = np.empty((B, max_length), dtype=inp.dtype)
    out_tgt = np.empty((B, max_length), dtype=tgt.dtype)
    out_mask = np.empty((B, max_length), dtype=mask.dtype)
    for b in range(B):
        if mask[b, :max_length].sum() > 0.0:
            sl = slice(0, max_length)
        elif mask[b, -max_length:].sum() > 0.0:
            sl = slice(inp.shape[1] - max_length, inp.shape[1])
        else:
            nz = np.flatnonzero(mask[b] > 0.0)
            if nz.size > 0:
                start = max(0, min(int(nz[0]), inp.shape[1] - max_length))
                sl = slice(start, start + max_length)
            else:
                sl = slice(0, max_length)
        out_inp[b] = inp[b, sl]
        out_tgt[b] = tgt[b, sl]
        out_mask[b] = mask[b, sl]
    return out_inp, out_tgt, out_mask


def _to_token_sequence(tokenizer: Any, val: Any) -> List[int]:
    """Encodes or converts string/array/list into a flat Python list of integer token IDs."""
    if isinstance(val, str):
        try:
            toks = tokenizer.encode(val, allowed_special="all")
        except TypeError:
            toks = tokenizer.encode(val)
        if isinstance(toks, np.ndarray):
            return [int(t) for t in toks.flatten().tolist()]
        return [int(t) for t in toks]
    elif isinstance(val, np.ndarray):
        if val.dtype == object:
            flat_obj: List[int] = []
            for x in val.flatten():
                if isinstance(x, dict):
                    content = str(x.get("content", ""))
                    flat_obj.extend(_to_token_sequence(tokenizer, content))
                else:
                    flat_obj.append(int(x))
            return flat_obj
        return [int(x) for x in val.flatten().tolist()]
    elif isinstance(val, (list, tuple)):
        flat: List[int] = []
        for x in val:
            if isinstance(x, dict):
                # ChatML message dict format: {"role": ..., "content": ...}
                content = str(x.get("content", ""))
                flat.extend(_to_token_sequence(tokenizer, content))
            else:
                flat.append(int(x))
        return flat
    else:
        return _to_token_sequence(tokenizer, str(val))


def _resolve_pad_token_id(tokenizer: Any, pad_token_id: Optional[int]) -> int:
    """Detects pad token ID from tokenizer attributes or falls back to standard IDs."""
    if pad_token_id is not None:
        return int(pad_token_id)
    if hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id)
    if hasattr(tokenizer, "eos_token_id") and tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    if hasattr(tokenizer, "endoftext_token_id") and tokenizer.endoftext_token_id is not None:
        return int(tokenizer.endoftext_token_id)
    if hasattr(tokenizer, "inverse_vocab") and "<|endoftext|>" in tokenizer.inverse_vocab:
        return int(tokenizer.inverse_vocab["<|endoftext|>"])
    return int(getattr(tokenizer, "unk_token_id", 0) or 0)


def _prepare_shifted_pair(
    p_toks: List[int],
    r_toks: List[int],
    max_tokens: Optional[int],
) -> Tuple[List[int], List[int], List[float]]:
    """
    Combines prompt and response, applies length budgeting, and performs autoregressive shift.

    Returns:
        (shifted_inputs, shifted_targets, shifted_mask)
    """
    if max_tokens is not None and (len(p_toks) + len(r_toks) > max_tokens):
        # Budget prompt and response so response tokens are strictly preserved
        if len(r_toks) >= max_tokens:
            p_sub = p_toks[-1:] if p_toks else []
            r_sub = r_toks[: max_tokens - len(p_sub)]
        else:
            r_sub = r_toks
            p_sub = p_toks[-(max_tokens - len(r_sub)) :]
    else:
        p_sub = p_toks
        r_sub = r_toks

    full_tokens = p_sub + r_sub
    raw_mask = [0.0] * len(p_sub) + [1.0] * len(r_sub)

    if len(full_tokens) < 2:
        # Guarantee minimum 2 tokens for shift by 1
        full_tokens = full_tokens + [0]
        raw_mask = raw_mask + [1.0]

    inp = full_tokens[:-1]
    tgt = full_tokens[1:]
    mask = raw_mask[1:]

    return inp, tgt, mask


def create_preference_dataset(
    preference_data: Union[
        List[Union[Dict[str, Any], Tuple[Any, ...], List[Any]]],
        Tuple[Any, ...],
        Dict[str, Any],
    ],
    tokenizer: Any,
    max_length: Optional[int] = 256,
    pad_token_id: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """
    Constructs autoregressive inputs, targets (shifted by 1), and response loss masks
    for preference optimization pairs.

    The response loss mask is 1.0 strictly for response tokens, and 0.0 for prompt and padding.

    Args:
        preference_data: List/tuple of preference dicts or (prompt, chosen, rejected) /
            (chosen, rejected) tuples, a single raw dict/tuple pair, or a pre-tokenized dict.
        tokenizer: Tokenizer instance with encode() method (optional for pre-tokenized dicts).
        max_length: Maximum sequence length for the shifted inputs/targets.
        pad_token_id: Padding token ID (auto-resolved if None).

    Returns:
        Dict with keys:
            'chosen_inputs', 'chosen_targets', 'chosen_mask',
            'rejected_inputs', 'rejected_targets', 'rejected_mask',
            'chosen_input_ids', 'rejected_input_ids',
            'chosen_target_ids', 'rejected_target_ids'
    """
    if preference_data is None or (isinstance(preference_data, (list, tuple, dict)) and len(preference_data) == 0):
        raise ValueError("preference_data cannot be empty")
    max_length = _validate_max_length(max_length)

    if isinstance(preference_data, dict):
        # Check if already a processed dataset dictionary
        if "chosen_inputs" in preference_data or "chosen_input_ids" in preference_data:
            c_in_raw = preference_data.get("chosen_inputs", preference_data.get("chosen_input_ids"))
            c_tgt_raw = preference_data.get("chosen_targets", preference_data.get("chosen_target_ids"))
            c_m_raw = preference_data.get("chosen_mask")
            r_in_raw = preference_data.get("rejected_inputs", preference_data.get("rejected_input_ids"))
            r_tgt_raw = preference_data.get("rejected_targets", preference_data.get("rejected_target_ids"))
            r_m_raw = preference_data.get("rejected_mask")

            if any(v is None for v in (c_in_raw, c_tgt_raw, c_m_raw, r_in_raw, r_tgt_raw, r_m_raw)):
                raise ValueError("Pre-tokenized preference_data dict is missing required keys")

            c_in = np.asarray(c_in_raw, dtype=np.int64)
            c_tgt = np.asarray(c_tgt_raw, dtype=np.int64)
            c_m = np.asarray(c_m_raw, dtype=np.float32)
            r_in = np.asarray(r_in_raw, dtype=np.int64)
            r_tgt = np.asarray(r_tgt_raw, dtype=np.int64)
            r_m = np.asarray(r_m_raw, dtype=np.float32)

            for arr_name, arr in (
                ("chosen_inputs", c_in),
                ("chosen_targets", c_tgt),
                ("chosen_mask", c_m),
                ("rejected_inputs", r_in),
                ("rejected_targets", r_tgt),
                ("rejected_mask", r_m),
            ):
                if arr.ndim != 2:
                    raise ValueError(
                        f"Pre-tokenized {arr_name} must be 2D (B, T), got {arr.ndim}D with shape {arr.shape}"
                    )

            B, T_c = c_in.shape
            B_r, T_r = r_in.shape
            if B == 0 or B_r == 0:
                raise ValueError("preference_data cannot be empty")
            if B != B_r:
                raise ValueError(f"Pre-tokenized batch size mismatch: chosen={B} vs rejected={B_r}")
            if T_c < 1 or T_r < 1:
                raise ValueError(f"Pre-tokenized sequence lengths must be >= 1, got T_c={T_c}, T_r={T_r}")
            if c_tgt.shape != (B, T_c) or c_m.shape != (B, T_c):
                raise ValueError(
                    f"Pre-tokenized chosen_targets {c_tgt.shape} and chosen_mask {c_m.shape} "
                    f"must match chosen_inputs {(B, T_c)}"
                )
            if r_tgt.shape != (B, T_r) or r_m.shape != (B, T_r):
                raise ValueError(
                    f"Pre-tokenized rejected_targets {r_tgt.shape} and rejected_mask {r_m.shape} "
                    f"must match rejected_inputs {(B, T_r)}"
                )

            if max_length is not None:
                c_in, c_tgt, c_m = _truncate_pretokenized(c_in, c_tgt, c_m, max_length)
                r_in, r_tgt, r_m = _truncate_pretokenized(r_in, r_tgt, r_m, max_length)

            return {
                "chosen_inputs": c_in,
                "chosen_targets": c_tgt,
                "chosen_mask": c_m,
                "rejected_inputs": r_in,
                "rejected_targets": r_tgt,
                "rejected_mask": r_m,
                "chosen_input_ids": c_in,
                "rejected_input_ids": r_in,
                "chosen_target_ids": c_tgt,
                "rejected_target_ids": r_tgt,
            }
        data_list: List[Any] = [preference_data]
    elif isinstance(preference_data, tuple):
        if len(preference_data) in (2, 3) and all(_is_single_pair_element(el) for el in preference_data):
            data_list = [preference_data]
        else:
            data_list = list(preference_data)
    elif isinstance(preference_data, list):
        data_list = preference_data
    else:
        raise TypeError(f"Unsupported preference_data type: {type(preference_data).__name__}")

    if not data_list:
        raise ValueError("preference_data cannot be empty")
    if tokenizer is None:
        raise ValueError("tokenizer is required for raw preference_data")

    pad_id = _resolve_pad_token_id(tokenizer, pad_token_id)
    target_tokens = (max_length + 1) if max_length is not None else None

    processed_samples = []
    for item in data_list:
        if isinstance(item, dict):
            prompt_val = item.get("prompt", item.get("instruction", item.get("context", "")))
            chosen_val = item.get("chosen", item.get("chosen_response", item.get("chosen_text", None)))
            rejected_val = item.get("rejected", item.get("rejected_response", item.get("rejected_text", None)))
            if chosen_val is None:
                raise ValueError(f"Preference item missing chosen response: {item}")
            if rejected_val is None:
                raise ValueError(f"Preference item missing rejected response: {item}")
        elif isinstance(item, (tuple, list)):
            if len(item) == 3:
                prompt_val, chosen_val, rejected_val = item[0], item[1], item[2]
            elif len(item) == 2:
                prompt_val, chosen_val, rejected_val = "", item[0], item[1]
            else:
                raise ValueError(f"Tuple preference item must have 2 or 3 elements, got {len(item)}")
            if chosen_val is None:
                raise ValueError(f"Preference item missing chosen response: {item}")
            if rejected_val is None:
                raise ValueError(f"Preference item missing rejected response: {item}")
        else:
            raise TypeError(f"Unsupported preference item type: {type(item).__name__}")

        if prompt_val is None or (isinstance(prompt_val, str) and len(prompt_val) == 0):
            p_toks = []
        else:
            p_toks = _to_token_sequence(tokenizer, prompt_val)
        c_toks = _to_token_sequence(tokenizer, chosen_val)
        r_toks = _to_token_sequence(tokenizer, rejected_val)

        if len(c_toks) == 0 or len(r_toks) == 0:
            raise ValueError("Preference item chosen/rejected response cannot be empty")

        c_inp, c_tgt, c_m = _prepare_shifted_pair(p_toks, c_toks, target_tokens)
        r_inp, r_tgt, r_m = _prepare_shifted_pair(p_toks, r_toks, target_tokens)

        processed_samples.append((c_inp, c_tgt, c_m, r_inp, r_tgt, r_m))

    if not processed_samples:
        raise ValueError("No valid preference pairs could be processed")

    B = len(processed_samples)
    T = max(max(len(s[0]), len(s[3])) for s in processed_samples)
    if max_length is not None:
        T = min(T, max_length)

    chosen_inputs = np.full((B, T), fill_value=pad_id, dtype=np.int64)
    chosen_targets = np.full((B, T), fill_value=pad_id, dtype=np.int64)
    chosen_mask = np.zeros((B, T), dtype=np.float32)

    rejected_inputs = np.full((B, T), fill_value=pad_id, dtype=np.int64)
    rejected_targets = np.full((B, T), fill_value=pad_id, dtype=np.int64)
    rejected_mask = np.zeros((B, T), dtype=np.float32)

    for b, (ci, ct, cm, ri, rt, rm) in enumerate(processed_samples):
        lc = min(len(ci), T)
        chosen_inputs[b, :lc] = ci[:lc]
        chosen_targets[b, :lc] = ct[:lc]
        chosen_mask[b, :lc] = cm[:lc]

        lr = min(len(ri), T)
        rejected_inputs[b, :lr] = ri[:lr]
        rejected_targets[b, :lr] = rt[:lr]
        rejected_mask[b, :lr] = rm[:lr]

    return {
        "chosen_inputs": chosen_inputs,
        "chosen_targets": chosen_targets,
        "chosen_mask": chosen_mask,
        "rejected_inputs": rejected_inputs,
        "rejected_targets": rejected_targets,
        "rejected_mask": rejected_mask,
        "chosen_input_ids": chosen_inputs,
        "rejected_input_ids": rejected_inputs,
        "chosen_target_ids": chosen_targets,
        "rejected_target_ids": rejected_targets,
    }


def evaluate_simpo(
    model: Any,
    loss_fn: Optional[SimPOLoss],
    preference_data: Any,
    tokenizer: Any = None,
    max_length: Optional[int] = None,
    batch_size: Optional[int] = None,
) -> Dict[str, float]:
    """
    Evaluates SimPO preference metrics on a validation dataset without mutating
    model weights or gradients. Preserves and restores model training/eval mode.

    Args:
        model: MiniTransformer instance (or compatible model with forward/eval/train).
        loss_fn: SimPOLoss instance (defaults to SimPOLoss() if None).
        preference_data: Raw preference list (dicts or tuples) or pre-tokenized dict.
        tokenizer: Tokenizer instance (required when preference_data is not pre-tokenized).
        max_length: Optional sequence length constraint.
        batch_size: Optional evaluation micro-batch size.

    Returns:
        Dict with validation metrics:
            'val_loss', 'val_win_rate', 'val_margin', 'val_perplexity',
            'val_avg_chosen_length', 'val_avg_rejected_length',
            'val_reward_chosen', 'val_reward_rejected'
    """
    if loss_fn is None:
        loss_fn = SimPOLoss()

    if batch_size is not None and batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    max_length = _validate_max_length(max_length)

    model_block_size = getattr(model, "block_size", None)
    if max_length is not None and model_block_size is not None:
        effective_max_len: Optional[int] = min(max_length, int(model_block_size))
    elif max_length is not None:
        effective_max_len = max_length
    else:
        effective_max_len = int(model_block_size) if model_block_size is not None else None

    dataset = create_preference_dataset(
        preference_data=preference_data,
        tokenizer=tokenizer,
        max_length=effective_max_len,
    )

    c_inp = dataset["chosen_inputs"]
    r_inp = dataset["rejected_inputs"]
    c_tgt = dataset["chosen_targets"]
    r_tgt = dataset["rejected_targets"]
    c_mask = dataset["chosen_mask"]
    r_mask = dataset["rejected_mask"]

    B = c_inp.shape[0]
    if B == 0:
        raise ValueError("preference_data cannot be empty")

    def _eval_chunk(
        ci: np.ndarray,
        ct: np.ndarray,
        cm: np.ndarray,
        ri: np.ndarray,
        rt: np.ndarray,
        rm: np.ndarray,
    ) -> float:
        bs = ci.shape[0]
        if ci.shape[1] == ri.shape[1]:
            comb_inp = np.concatenate([ci, ri], axis=0)
            comb_logits = model.forward(comb_inp)
            c_logits = comb_logits[:bs]
            r_logits = comb_logits[bs:]
        else:
            c_logits = model.forward(ci)
            r_logits = model.forward(ri)
        return loss_fn.forward(c_logits, ct, cm, r_logits, rt, rm)

    was_training = getattr(model, "training", True)
    if hasattr(model, "eval"):
        model.eval()

    try:
        if batch_size is None or batch_size >= B:
            _eval_chunk(c_inp, c_tgt, c_mask, r_inp, r_tgt, r_mask)
            m = loss_fn.last_metrics
            return {
                "val_loss": float(m["loss"]),
                "val_win_rate": float(m["win_rate"]),
                "val_margin": float(m["mean_margin"]),
                "val_perplexity": float(m["perplexity"]),
                "val_avg_chosen_length": float(m["avg_chosen_length"]),
                "val_avg_rejected_length": float(m["avg_rejected_length"]),
                "val_reward_chosen": float(m["mean_reward_chosen"]),
                "val_reward_rejected": float(m["mean_reward_rejected"]),
            }

        total_loss = 0.0
        all_delta_r: List[np.ndarray] = []
        all_r_w: List[np.ndarray] = []
        all_r_l: List[np.ndarray] = []
        all_c_avg_lp: List[np.ndarray] = []
        all_c_lens: List[np.ndarray] = []
        all_r_lens: List[np.ndarray] = []

        for start in range(0, B, batch_size):
            end = min(start + batch_size, B)
            bs = end - start
            b_loss = _eval_chunk(
                c_inp[start:end],
                c_tgt[start:end],
                c_mask[start:end],
                r_inp[start:end],
                r_tgt[start:end],
                r_mask[start:end],
            )
            total_loss += b_loss * bs
            all_delta_r.append(loss_fn.delta_r.copy())
            all_r_w.append(loss_fn.r_w.copy())
            all_r_l.append(loss_fn.r_l.copy())
            all_c_avg_lp.append(loss_fn.c_avg_logp.copy())
            all_c_lens.append(loss_fn.c_lens.copy())
            all_r_lens.append(loss_fn.r_lens.copy())

        delta_r = np.concatenate(all_delta_r, axis=0)
        r_w = np.concatenate(all_r_w, axis=0)
        r_l = np.concatenate(all_r_l, axis=0)
        c_avg_lp = np.concatenate(all_c_avg_lp, axis=0)
        c_lens = np.concatenate(all_c_lens, axis=0)
        r_lens = np.concatenate(all_r_lens, axis=0)
        mean_chosen_nll = float(-np.mean(c_avg_lp))

        return {
            "val_loss": float(total_loss / B),
            "val_win_rate": float(np.mean(delta_r > 0.0)),
            "val_margin": float(np.mean(delta_r)),
            "val_perplexity": float(np.exp(min(mean_chosen_nll, 700.0))),
            "val_avg_chosen_length": float(np.mean(c_lens)),
            "val_avg_rejected_length": float(np.mean(r_lens)),
            "val_reward_chosen": float(np.mean(r_w)),
            "val_reward_rejected": float(np.mean(r_l)),
        }
    finally:
        if was_training:
            if hasattr(model, "train"):
                model.train()
        else:
            if hasattr(model, "eval"):
                model.eval()


def train_simpo(
    model: Any,
    tokenizer: Any,
    preference_data: Any,
    optimizer: Optional[Any] = None,
    num_steps: int = 20,
    beta: float = 2.0,
    gamma: float = 1.0,
    lr: float = 1e-3,
    max_length: Optional[int] = None,
    verbose: bool = False,
    label_smoothing: float = 0.0,
    sft_weight: float = 0.0,
    kl_weight: float = 0.0,
    val_data: Any = None,
    eval_every: int = 5,
) -> Dict[str, Any]:
    """
    Executes SimPO preference alignment training loop on MiniTransformer or LoRA-adapted model.

    Preserves activation cache by concatenating chosen and rejected inputs along the batch dimension
    for single forward and backward passes. Base weights remain frozen when LoRA adapters are present.

    Args:
        model: MiniTransformer instance (or LoRA-adapted model).
        tokenizer: Tokenizer instance.
        preference_data: Preference dialogue dataset (raw List[Dict/Tuple] or pre-created dataset Dict).
        optimizer: Optimizer instance (e.g. Adam). Auto-created if None.
        num_steps: Number of training steps.
        beta: SimPO reward scaling factor.
        gamma: SimPO target reward margin.
        lr: Learning rate if optimizer is auto-created.
        max_length: Optional sequence length constraint.
        verbose: If True, prints training metrics each step.
        label_smoothing: Optional label smoothing in [0.0, 0.5).
        sft_weight: Optional chosen NLL anchor weight >= 0.0.
        kl_weight: Optional reference-free margin/confidence penalty weight >= 0.0.
        val_data: Optional held-out validation preference dataset (raw or pre-tokenized).
        eval_every: Validation evaluation cadence in training steps (used when val_data is provided).

    Returns:
        Dict with training and optional validation metrics.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if val_data is not None and eval_every < 1:
        raise ValueError(f"eval_every must be >= 1, got {eval_every}")
    max_length = _validate_max_length(max_length)

    effective_max_len = getattr(model, "block_size", 256)
    if max_length is not None:
        effective_max_len = min(effective_max_len, max_length)

    dataset = create_preference_dataset(
        preference_data=preference_data,
        tokenizer=tokenizer,
        max_length=effective_max_len,
    )

    val_dataset: Optional[Dict[str, np.ndarray]] = None
    if val_data is not None:
        val_dataset = create_preference_dataset(
            preference_data=val_data,
            tokenizer=tokenizer,
            max_length=effective_max_len,
        )

    # Auto-initialize optimizer if None
    if optimizer is None:
        from mini_transformer.optimizer import Adam

        # Check for LoRA / PEFT adapters first
        lora_params = []
        try:
            from mini_transformer.lora import get_lora_params_and_grads

            if hasattr(model, "blocks"):
                lora_params = get_lora_params_and_grads(model)
        except ImportError:
            lora_params = []

        if lora_params:
            optimizer = Adam(lora_params, lr=lr)
        else:
            param_fn = getattr(
                model, "get_all_params_and_grads", getattr(model, "get_params_and_grads", None)
            )
            if param_fn is not None:
                optimizer = Adam(param_fn(), lr=lr)
            else:
                raise ValueError("Model does not expose get_all_params_and_grads or get_params_and_grads")

    loss_fn = SimPOLoss(
        beta=beta,
        gamma=gamma,
        label_smoothing=label_smoothing,
        sft_weight=sft_weight,
        kl_weight=kl_weight,
    )
    eval_loss_fn = SimPOLoss(
        beta=beta,
        gamma=gamma,
        label_smoothing=label_smoothing,
        sft_weight=sft_weight,
        kl_weight=kl_weight,
    )

    losses: List[float] = []
    margins: List[float] = []
    win_rates: List[float] = []
    perplexities: List[float] = []
    avg_chosen_lengths: List[float] = []
    avg_rejected_lengths: List[float] = []
    mean_rewards_chosen: List[float] = []
    mean_rewards_rejected: List[float] = []

    val_steps: List[int] = []
    val_losses: List[float] = []
    val_win_rates: List[float] = []
    val_margins: List[float] = []
    val_perplexities: List[float] = []
    val_avg_chosen_lengths: List[float] = []
    val_avg_rejected_lengths: List[float] = []
    val_rewards_chosen: List[float] = []
    val_rewards_rejected: List[float] = []

    c_inp = dataset["chosen_inputs"]
    r_inp = dataset["rejected_inputs"]
    c_tgt = dataset["chosen_targets"]
    r_tgt = dataset["rejected_targets"]
    c_mask = dataset["chosen_mask"]
    r_mask = dataset["rejected_mask"]

    B = c_inp.shape[0]
    if c_inp.shape[1] != r_inp.shape[1]:
        T_w = c_inp.shape[1]
        T_l = r_inp.shape[1]
        T_max = max(T_w, T_l)
        pad_id = 0 if tokenizer is None else int(getattr(tokenizer, "pad_token_id", 0) or 0)
        if T_w < T_max:
            pad_len = T_max - T_w
            c_inp = np.pad(c_inp, ((0, 0), (0, pad_len)), mode="constant", constant_values=pad_id)
            c_tgt = np.pad(c_tgt, ((0, 0), (0, pad_len)), mode="constant", constant_values=pad_id)
            c_mask = np.pad(c_mask, ((0, 0), (0, pad_len)), mode="constant", constant_values=0.0)
        if T_l < T_max:
            pad_len = T_max - T_l
            r_inp = np.pad(r_inp, ((0, 0), (0, pad_len)), mode="constant", constant_values=pad_id)
            r_tgt = np.pad(r_tgt, ((0, 0), (0, pad_len)), mode="constant", constant_values=pad_id)
            r_mask = np.pad(r_mask, ((0, 0), (0, pad_len)), mode="constant", constant_values=0.0)

    last_rewards_chosen = np.zeros((B,), dtype=np.float64)
    last_rewards_rejected = np.zeros((B,), dtype=np.float64)

    if hasattr(model, "train"):
        model.train()

    for step in range(num_steps):
        # Single forward/backward pass via batch concatenation (aligns dropout masks cleanly)
        comb_inp = np.concatenate([c_inp, r_inp], axis=0)
        comb_logits = model.forward(comb_inp)
        c_logits = comb_logits[:B]
        r_logits = comb_logits[B:]

        loss = loss_fn.forward(c_logits, c_tgt, c_mask, r_logits, r_tgt, r_mask)
        grad_c, grad_r = loss_fn.backward()
        comb_grad = np.concatenate([grad_c, grad_r], axis=0)

        model.zero_grad()
        if hasattr(optimizer, "zero_grad"):
            optimizer.zero_grad()
        model.backward(comb_grad)
        optimizer.step()

        m = loss_fn.last_metrics
        losses.append(loss)
        margins.append(float(m["mean_margin"]))
        win_rates.append(float(m["win_rate"]))
        perplexities.append(float(m["perplexity"]))
        avg_chosen_lengths.append(float(m["avg_chosen_length"]))
        avg_rejected_lengths.append(float(m["avg_rejected_length"]))
        mean_rewards_chosen.append(float(m["mean_reward_chosen"]))
        mean_rewards_rejected.append(float(m["mean_reward_rejected"]))
        last_rewards_chosen = loss_fn.rewards_chosen.copy()
        last_rewards_rejected = loss_fn.rewards_rejected.copy()

        if val_dataset is not None and (((step + 1) % eval_every == 0) or (step + 1 == num_steps)):
            val_metrics = evaluate_simpo(
                model=model,
                loss_fn=eval_loss_fn,
                preference_data=val_dataset,
                tokenizer=tokenizer,
                max_length=effective_max_len,
            )
            val_steps.append(step + 1)
            val_losses.append(val_metrics["val_loss"])
            val_win_rates.append(val_metrics["val_win_rate"])
            val_margins.append(val_metrics["val_margin"])
            val_perplexities.append(val_metrics["val_perplexity"])
            val_avg_chosen_lengths.append(val_metrics["val_avg_chosen_length"])
            val_avg_rejected_lengths.append(val_metrics["val_avg_rejected_length"])
            val_rewards_chosen.append(val_metrics["val_reward_chosen"])
            val_rewards_rejected.append(val_metrics["val_reward_rejected"])

        if verbose:
            msg = (
                f"SimPO Step {step + 1}/{num_steps} - "
                f"Loss: {losses[-1]:.4f} - Margin: {margins[-1]:.4f} - "
                f"WinRate: {win_rates[-1]:.3f} - PPL: {perplexities[-1]:.2f}"
            )
            if val_steps and val_steps[-1] == step + 1:
                msg += f" - ValLoss: {val_losses[-1]:.4f} - ValWinRate: {val_win_rates[-1]:.3f}"
            print(msg)

    initial_loss = losses[0]
    final_loss = losses[-1]
    initial_margin = margins[0]
    final_margin = margins[-1]

    result: Dict[str, Any] = {
        "losses": losses,
        "loss": final_loss,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "margins": margins,
        "margin": final_margin,
        "initial_margin": initial_margin,
        "final_margin": final_margin,
        "rewards_chosen": last_rewards_chosen,
        "rewards_rejected": last_rewards_rejected,
        "loss_decreased": bool(final_loss < initial_loss),
        "margin_increased": bool(final_margin > initial_margin),
        "num_steps": num_steps,
        "win_rates": win_rates,
        "win_rate": win_rates[-1],
        "perplexities": perplexities,
        "perplexity": perplexities[-1],
        "avg_chosen_lengths": avg_chosen_lengths,
        "avg_chosen_length": avg_chosen_lengths[-1],
        "avg_rejected_lengths": avg_rejected_lengths,
        "avg_rejected_length": avg_rejected_lengths[-1],
        "mean_rewards_chosen": mean_rewards_chosen,
        "mean_rewards_rejected": mean_rewards_rejected,
    }

    if val_data is not None:
        result.update(
            {
                "val_steps": val_steps,
                "val_losses": val_losses,
                "val_win_rates": val_win_rates,
                "val_margins": val_margins,
                "val_perplexities": val_perplexities,
                "val_avg_chosen_lengths": val_avg_chosen_lengths,
                "val_avg_rejected_lengths": val_avg_rejected_lengths,
                "val_rewards_chosen": val_rewards_chosen,
                "val_rewards_rejected": val_rewards_rejected,
            }
        )

    return result
