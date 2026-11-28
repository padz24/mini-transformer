"""
Multi-Head Latent Attention (MLA) Architecture implemented in pure NumPy.
Adopted from DeepSeek-V2 / DeepSeek-V3:
- Low-Rank Key-Value Compression into latent vector c_t^{KV} in R^{d_c}
- Low-Rank Query Compression into latent vector c_t^Q in R^{d_cq}
- Decoupled Rotary Position Embedding (RoPE) keeping position decoupled from content
- LatentKVCache storing only (c_t^{KV}, k_t^R), achieving ~93% cache memory reduction
- Analytical backward pass with exact gradient propagation
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union
import numpy as np

from mini_transformer.layers import (
    Module,
    Linear,
    Dropout,
    precompute_rope_freqs,
    apply_rotary_emb,
    backward_rotary_emb,
)


@dataclass
class MLAConfig:
    d_model: int = 64
    n_heads: int = 4
    d_head: int = 16
    d_c: int = 16        # Low-rank KV compression dimension
    d_cq: int = 16       # Low-rank Query compression dimension
    d_r: int = 16        # Decoupled RoPE dimension
    max_seq_len: int = 2048
    rope_base: float = 10000.0
    dropout: float = 0.0
    init_scale: float = 0.02

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")


class LatentKVCache:
    """
    Ultra-compact Key-Value cache that stores only compressed latent vectors:
    - Latent KV vector c_kv: shape (batch_size, seq_len, d_c)
    - Decoupled Key RoPE vector k_r: shape (batch_size, seq_len, d_r)
    
    Compared to standard Multi-Head Attention (which caches 2 * n_heads * d_head floats/token),
    LatentKVCache caches only (d_c + d_r) floats/token, slashing memory by ~90-93%.
    """
    def __init__(
        self,
        batch_size: int,
        max_len: int,
        d_c: int,
        d_r: int,
        dtype: np.dtype = np.float64,
    ):
        self.batch_size = int(batch_size)
        self.max_len = int(max_len)
        self.d_c = int(d_c)
        self.d_r = int(d_r)
        self.dtype = dtype

        self.c_kv = np.zeros((self.batch_size, self.max_len, self.d_c), dtype=dtype)
        self.k_r = np.zeros((self.batch_size, self.max_len, self.d_r), dtype=dtype)
        self.current_len = 0

    def update(self, new_c_kv: np.ndarray, new_k_r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Appends new latent vectors and returns views up to current sequence length.
        new_c_kv: (batch_size, seq_len, d_c)
        new_k_r: (batch_size, seq_len, d_r)
        """
        t = new_c_kv.shape[1]
        start = self.current_len
        end = start + t
        if end > self.max_len:
            raise ValueError(f"LatentKVCache overflow: {end} > max_len {self.max_len}")

        self.c_kv[:, start:end, :] = new_c_kv
        self.k_r[:, start:end, :] = new_k_r
        self.current_len = end

        return self.c_kv[:, :end, :], self.k_r[:, :end, :]

    def reset(self):
        self.current_len = 0

    @property
    def memory_footprint_bytes(self) -> int:
        return self.c_kv.nbytes + self.k_r.nbytes

    @staticmethod
    def calculate_compression_ratio(d_model: int, n_heads: int, d_head: int, d_c: int, d_r: int) -> float:
        """Calculates memory footprint reduction compared to standard MHA KV-Cache."""
        mha_per_token = 2 * n_heads * d_head
        mla_per_token = d_c + d_r
        return 1.0 - (mla_per_token / mha_per_token)


class MultiHeadLatentAttention(Module):
    """
    Multi-Head Latent Attention (MLA) Layer.
    """
    def __init__(
        self,
        d_model: Union[int, MLAConfig],
        n_heads: int = 4,
        d_head: Optional[int] = None,
        d_c: Optional[int] = None,
        d_cq: Optional[int] = None,
        d_r: Optional[int] = None,
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
        dropout: float = 0.0,
        init_scale: float = 0.02,
        **kwargs,
    ):
        super().__init__()
        if isinstance(d_model, MLAConfig):
            cfg = d_model
            self.d_model = int(cfg.d_model)
            self.n_heads = int(cfg.n_heads)
            self.d_head = int(cfg.d_head)
            self.d_c = int(cfg.d_c)
            self.d_cq = int(cfg.d_cq)
            self.d_r = int(cfg.d_r)
            self.max_seq_len = int(cfg.max_seq_len)
            self.rope_base = float(cfg.rope_base)
            self.dropout_p = float(cfg.dropout)
            self.init_scale = float(cfg.init_scale)
        else:
            self.d_model = int(d_model)
            self.n_heads = int(n_heads)
            self.d_head = int(d_head) if d_head is not None else (self.d_model // self.n_heads)
            self.d_c = int(d_c) if d_c is not None else max(16, self.d_model // 4)
            self.d_cq = int(d_cq) if d_cq is not None else max(16, self.d_model // 4)
            self.d_r = int(d_r) if d_r is not None else max(8, self.d_head // 2)
            self.max_seq_len = int(max_seq_len)
            self.rope_base = float(rope_base)
            self.dropout_p = float(dropout)
            self.init_scale = float(init_scale)

        if self.d_r % 2 != 0:
            self.d_r += 1  # RoPE requires even dimension

        # 1. Down-Projections
        self.w_dkv = Linear(self.d_model, self.d_c, bias=False, init_scale=self.init_scale)
        self.w_dq = Linear(self.d_model, self.d_cq, bias=False, init_scale=self.init_scale)
        self.w_kr = Linear(self.d_model, self.d_r, bias=False, init_scale=self.init_scale)

        # 2. Up-Projections
        self.w_uk = Linear(self.d_c, self.n_heads * self.d_head, bias=False, init_scale=self.init_scale)
        self.w_uv = Linear(self.d_c, self.n_heads * self.d_head, bias=False, init_scale=self.init_scale)
        self.w_uq = Linear(self.d_cq, self.n_heads * self.d_head, bias=False, init_scale=self.init_scale)
        self.w_qr = Linear(self.d_cq, self.n_heads * self.d_r, bias=False, init_scale=self.init_scale)

        # 3. Output Projection
        self.w_o = Linear(self.n_heads * self.d_head, self.d_model, bias=False, init_scale=self.init_scale)

        # 4. RoPE Frequencies for Decoupled Position
        self.cos, self.sin = precompute_rope_freqs(self.d_r, max_seq_len=self.max_seq_len, base=self.rope_base)

        # 5. Regularization & Scaling
        self.dropout = Dropout(self.dropout_p) if self.dropout_p > 0.0 else None
        self.scale = 1.0 / np.sqrt(self.d_head + self.d_r)

        # Register parameters
        for prefix, module in [
            ("w_dkv", self.w_dkv),
            ("w_dq", self.w_dq),
            ("w_kr", self.w_kr),
            ("w_uk", self.w_uk),
            ("w_uv", self.w_uv),
            ("w_uq", self.w_uq),
            ("w_qr", self.w_qr),
            ("w_o", self.w_o),
        ]:
            for p_name, p_val in module.params.items():
                self.params[f"{prefix}.{p_name}"] = p_val
            for g_name, g_val in module.grads.items():
                self.grads[f"{prefix}.{g_name}"] = g_val

    def forward(
        self,
        x: np.ndarray,
        cache: Optional[LatentKVCache] = None,
        offset: int = 0,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Forward pass for Multi-Head Latent Attention.
        x: (batch_size, seq_len, d_model)
        cache: optional LatentKVCache for inference
        offset: sequence position offset for RoPE
        """
        B, T, D = x.shape
        self.cache["x"] = x
        self.cache["offset"] = offset

        # 1. Low-Rank KV & Q Projections
        c_kv = self.w_dkv.forward(x)        # (B, T, d_c)
        c_q = self.w_dq.forward(x)          # (B, T, d_cq)
        k_r_raw = self.w_kr.forward(x)      # (B, T, d_r)

        # 2. Decoupled RoPE for Key
        k_r = apply_rotary_emb(k_r_raw, self.cos, self.sin, offset=offset)  # (B, T, d_r)

        # 3. Cache Management
        if cache is not None:
            c_kv_full, k_r_full = cache.update(c_kv, k_r)
            S = c_kv_full.shape[1]
        else:
            c_kv_full, k_r_full = c_kv, k_r
            S = T

        # 4. Decompress Key & Value
        # k_c: (B, S, n_heads * d_head) -> (B, n_heads, S, d_head)
        k_c = self.w_uk.forward(c_kv_full).reshape(B, S, self.n_heads, self.d_head).swapaxes(1, 2)
        # v: (B, S, n_heads * d_head) -> (B, n_heads, S, d_head)
        v = self.w_uv.forward(c_kv_full).reshape(B, S, self.n_heads, self.d_head).swapaxes(1, 2)

        # Key RoPE broadcast across heads: (B, 1, S, d_r)
        k_r_head = k_r_full[:, np.newaxis, :, :]

        # Full Key for attention: (B, n_heads, S, d_head + d_r)
        k_full = np.concatenate([k_c, np.broadcast_to(k_r_head, (B, self.n_heads, S, self.d_r))], axis=-1)

        # 5. Up-project Query & apply Query RoPE
        # q_c: (B, T, n_heads * d_head) -> (B, n_heads, T, d_head)
        q_c = self.w_uq.forward(c_q).reshape(B, T, self.n_heads, self.d_head).swapaxes(1, 2)
        # q_r_raw: (B, T, n_heads * d_r) -> (B, n_heads, T, d_r)
        q_r_raw = self.w_qr.forward(c_q).reshape(B, T, self.n_heads, self.d_r).swapaxes(1, 2)
        q_r = apply_rotary_emb(q_r_raw, self.cos, self.sin, offset=offset)

        # Full Query for attention: (B, n_heads, T, d_head + d_r)
        q_full = np.concatenate([q_c, q_r], axis=-1)

        # 6. Attention Score Computation
        # scores: (B, n_heads, T, S)
        scores = np.matmul(q_full, k_full.swapaxes(-1, -2)) * self.scale

        # Causal mask for autoregressive training/prompt evaluation
        if S == T and cache is None:
            causal_mask = np.triu(np.full((T, S), -1e9, dtype=scores.dtype), k=1)
            scores = scores + causal_mask[np.newaxis, np.newaxis, :, :]
        elif mask is not None:
            scores = scores + mask

        # Softmax normalization
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        attn_weights = exp_scores / (np.sum(exp_scores, axis=-1, keepdims=True) + 1e-12)

        # Optional dropout
        if self.dropout is not None and self.training:
            attn_weights_drop = self.dropout.forward(attn_weights)
        else:
            attn_weights_drop = attn_weights

        # 7. Output context accumulation
        # context: (B, n_heads, T, d_head)
        context = np.matmul(attn_weights_drop, v)
        # Reshape to (B, T, n_heads * d_head)
        context_flat = context.swapaxes(1, 2).reshape(B, T, self.n_heads * self.d_head)

        # 8. Final Output Projection
        out = self.w_o.forward(context_flat)

        # Save caches for backward pass
        self.cache["c_kv"] = c_kv
        self.cache["c_q"] = c_q
        self.cache["k_r_raw"] = k_r_raw
        self.cache["k_r"] = k_r
        self.cache["k_c"] = k_c
        self.cache["v"] = v
        self.cache["k_full"] = k_full
        self.cache["q_c"] = q_c
        self.cache["q_r_raw"] = q_r_raw
        self.cache["q_r"] = q_r
        self.cache["q_full"] = q_full
        self.cache["scores"] = scores
        self.cache["attn_weights"] = attn_weights
        self.cache["attn_weights_drop"] = attn_weights_drop
        self.cache["context"] = context
        self.cache["context_flat"] = context_flat

        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """
        Exact analytical backward pass for Multi-Head Latent Attention.
        grad_out: (B, T, d_model)
        returns dx: (B, T, d_model)
        """
        B, T, D = grad_out.shape
        S = T
        offset = self.cache["offset"]

        # 1. Backprop through output projection
        dcontext_flat = self.w_o.backward(grad_out)  # (B, T, n_heads * d_head)
        dcontext = dcontext_flat.reshape(B, T, self.n_heads, self.d_head).swapaxes(1, 2)

        # 2. Backprop through context = attn_weights @ v
        attn_weights_drop = self.cache["attn_weights_drop"]
        v = self.cache["v"]
        dv = np.matmul(attn_weights_drop.swapaxes(-1, -2), dcontext)  # (B, n_heads, S, d_head)
        dattn_weights_drop = np.matmul(dcontext, v.swapaxes(-1, -2))  # (B, n_heads, T, S)

        # Dropout backward
        if self.dropout is not None and self.training:
            dattn_weights = self.dropout.backward(dattn_weights_drop)
        else:
            dattn_weights = dattn_weights_drop

        # 3. Softmax backward
        attn_weights = self.cache["attn_weights"]
        sum_grad_p = np.sum(dattn_weights * attn_weights, axis=-1, keepdims=True)
        dscores = attn_weights * (dattn_weights - sum_grad_p) * self.scale  # (B, n_heads, T, S)

        # 4. Backprop through scores = q_full @ k_full.T
        q_full = self.cache["q_full"]
        k_full = self.cache["k_full"]
        dq_full = np.matmul(dscores, k_full)                      # (B, n_heads, T, d_head + d_r)
        dk_full = np.matmul(dscores.swapaxes(-1, -2), q_full)     # (B, n_heads, S, d_head + d_r)

        # 5. Split dq_full into content dq_c and rope dq_r
        dq_c = dq_full[..., :self.d_head]                         # (B, n_heads, T, d_head)
        dq_r = dq_full[..., self.d_head:]                         # (B, n_heads, T, d_r)

        # Backprop through q_r RoPE
        dq_r_raw = backward_rotary_emb(dq_r, self.cos, self.sin, offset=offset)

        # Reshape for up-projections
        dq_c_flat = dq_c.swapaxes(1, 2).reshape(B, T, self.n_heads * self.d_head)
        dq_r_flat = dq_r_raw.swapaxes(1, 2).reshape(B, T, self.n_heads * self.d_r)

        # Up-projection backward for Q
        dc_q_from_c = self.w_uq.backward(dq_c_flat)
        dc_q_from_r = self.w_qr.backward(dq_r_flat)
        dc_q = dc_q_from_c + dc_q_from_r  # (B, T, d_cq)

        # Down-projection backward for Q
        dx_q = self.w_dq.backward(dc_q)   # (B, T, d_model)

        # 6. Split dk_full into content dk_c and rope dk_r
        dk_c = dk_full[..., :self.d_head]                         # (B, n_heads, S, d_head)
        dk_r_head = dk_full[..., self.d_head:]                    # (B, n_heads, S, d_r)

        # Sum dk_r across heads (since k_r is shared across heads)
        dk_r = np.sum(dk_r_head, axis=1)                          # (B, S, d_r)
        dk_r_raw = backward_rotary_emb(dk_r, self.cos, self.sin, offset=offset)
        dx_kr = self.w_kr.backward(dk_r_raw)                      # (B, T, d_model)

        # Up-projection backward for K and V
        dk_c_flat = dk_c.swapaxes(1, 2).reshape(B, S, self.n_heads * self.d_head)
        dv_flat = dv.swapaxes(1, 2).reshape(B, S, self.n_heads * self.d_head)

        dc_kv_from_k = self.w_uk.backward(dk_c_flat)
        dc_kv_from_v = self.w_uv.backward(dv_flat)
        dc_kv = dc_kv_from_k + dc_kv_from_v                       # (B, S, d_c)

        # Down-projection backward for KV
        dx_kv = self.w_dkv.backward(dc_kv)                        # (B, T, d_model)

        # 7. Total gradient with respect to input x
        dx = dx_q + dx_kv + dx_kr
        return dx

    def zero_grad(self):
        for module in [
            self.w_dkv,
            self.w_dq,
            self.w_kr,
            self.w_uk,
            self.w_uv,
            self.w_uq,
            self.w_qr,
            self.w_o,
        ]:
            module.zero_grad()
