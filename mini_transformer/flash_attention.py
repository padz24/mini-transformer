"""
Tiled FlashAttention-2 CPU Emulation implemented in pure NumPy.
Adopted from Tri Dao (FlashAttention-2):
- Online Softmax Tiling with running maximum m_i and running sum l_i
- Memory footprint O(1) buffer (B_r x B_c), avoiding O(T^2) attention matrix materialization
- Exact analytical backward pass using saved log-sum-exp L_i
- 100% numerical parity with standard scaled dot-product attention
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from mini_transformer.layers import Module


@dataclass
class FlashAttention2Config:
    block_r: int = 64
    block_c: int = 64
    causal: bool = True
    scale: Optional[float] = None


def flash_attention_2_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = True,
    block_r: int = 64,
    block_c: int = 64,
    scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tiled FlashAttention-2 forward pass with online softmax.
    q: (B, H, T_q, d)
    k: (B, H, T_k, d)
    v: (B, H, T_k, d)
    returns:
      out: (B, H, T_q, d)
      lse: (B, H, T_q) log-sum-exp per query token
    """
    B, H, T_q, d = q.shape
    _, _, T_k, _ = k.shape
    if scale is None:
        scale = 1.0 / np.sqrt(d)

    out = np.zeros_like(q)
    lse = np.zeros((B, H, T_q), dtype=q.dtype)

    num_blocks_r = int(np.ceil(T_q / block_r))
    num_blocks_c = int(np.ceil(T_k / block_c))

    for i in range(num_blocks_r):
        r_start = i * block_r
        r_end = min((i + 1) * block_r, T_q)
        q_block = q[:, :, r_start:r_end, :]  # (B, H, B_r_curr, d)
        B_r_curr = r_end - r_start

        # Initialize online softmax accumulators for this row block
        m_i = np.full((B, H, B_r_curr), -1e30, dtype=q.dtype)
        l_i = np.zeros((B, H, B_r_curr), dtype=q.dtype)
        o_i = np.zeros((B, H, B_r_curr, d), dtype=q.dtype)

        # Determine column block limit for causal attention
        max_j = num_blocks_c
        if causal:
            # If causal, only consider key blocks up to the rightmost query token
            max_j = min(num_blocks_c, int(np.ceil(r_end / block_c)))

        for j in range(max_j):
            c_start = j * block_c
            c_end = min((j + 1) * block_c, T_k)
            k_block = k[:, :, c_start:c_end, :]  # (B, H, B_c_curr, d)
            v_block = v[:, :, c_start:c_end, :]  # (B, H, B_c_curr, d)
            B_c_curr = c_end - c_start

            # 1. Compute sub-block score: (B, H, B_r_curr, B_c_curr)
            s_ij = np.matmul(q_block, k_block.swapaxes(-1, -2)) * scale

            # 2. Causal masking within block
            if causal:
                # Mask out positions where global key index > global query index
                row_idx = np.arange(r_start, r_end)[:, np.newaxis]
                col_idx = np.arange(c_start, c_end)[np.newaxis, :]
                mask = col_idx > row_idx
                if np.any(mask):
                    s_ij[:, :, mask] = -1e30

            # 3. Online Softmax update
            m_ij = np.max(s_ij, axis=-1)  # (B, H, B_r_curr)
            m_new = np.maximum(m_i, m_ij)

            # Scaling factor for previous accumulator
            alpha = np.exp(m_i - m_new)

            # Exponentiated probabilities for current block
            p_ij = np.exp(s_ij - m_new[:, :, :, np.newaxis])  # (B, H, B_r_curr, B_c_curr)

            # Update normalizer l_i
            l_new = alpha * l_i + np.sum(p_ij, axis=-1)

            # Update output accumulator o_i
            # o_i = alpha * o_i + p_ij @ v_block
            o_i = alpha[:, :, :, np.newaxis] * o_i + np.matmul(p_ij, v_block)

            m_i = m_new
            l_i = l_new

        # 4. Final normalization for query block
        l_i_safe = np.maximum(l_i, 1e-12)
        out[:, :, r_start:r_end, :] = o_i / l_i_safe[:, :, :, np.newaxis]
        lse[:, :, r_start:r_end] = m_i + np.log(l_i_safe)

    return out, lse


def flash_attention_2_backward(
    dout: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    out: np.ndarray,
    lse: np.ndarray,
    causal: bool = True,
    block_r: int = 64,
    block_c: int = 64,
    scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tiled FlashAttention-2 backward pass.
    dout: (B, H, T_q, d)
    returns dq, dk, dv with matching shapes.
    """
    B, H, T_q, d = q.shape
    _, _, T_k, _ = k.shape
    if scale is None:
        scale = 1.0 / np.sqrt(d)

    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    dv = np.zeros_like(v)

    # Precompute delta = sum(dout * out, axis=-1): (B, H, T_q)
    delta = np.sum(dout * out, axis=-1)

    num_blocks_r = int(np.ceil(T_q / block_r))
    num_blocks_c = int(np.ceil(T_k / block_c))

    for i in range(num_blocks_r):
        r_start = i * block_r
        r_end = min((i + 1) * block_r, T_q)
        q_block = q[:, :, r_start:r_end, :]
        dout_block = dout[:, :, r_start:r_end, :]
        lse_block = lse[:, :, r_start:r_end]
        delta_block = delta[:, :, r_start:r_end]

        max_j = num_blocks_c
        if causal:
            max_j = min(num_blocks_c, int(np.ceil(r_end / block_c)))

        for j in range(max_j):
            c_start = j * block_c
            c_end = min((j + 1) * block_c, T_k)
            k_block = k[:, :, c_start:c_end, :]
            v_block = v[:, :, c_start:c_end, :]

            # Recompute S_ij and P_ij using saved LSE
            s_ij = np.matmul(q_block, k_block.swapaxes(-1, -2)) * scale
            if causal:
                row_idx = np.arange(r_start, r_end)[:, np.newaxis]
                col_idx = np.arange(c_start, c_end)[np.newaxis, :]
                mask = col_idx > row_idx
                if np.any(mask):
                    s_ij[:, :, mask] = -1e30

            p_ij = np.exp(s_ij - lse_block[:, :, :, np.newaxis])

            # Gradient wrt V: dv += P_ij^T @ dout_block
            dv[:, :, c_start:c_end, :] += np.matmul(p_ij.swapaxes(-1, -2), dout_block)

            # Gradient wrt P: dP = dout_block @ V^T
            dp_ij = np.matmul(dout_block, v_block.swapaxes(-1, -2))

            # Gradient wrt S: dS = P_ij * (dP_ij - delta) * scale
            ds_ij = p_ij * (dp_ij - delta_block[:, :, :, np.newaxis]) * scale

            # Gradient wrt Q: dq += dS_ij @ K
            dq[:, :, r_start:r_end, :] += np.matmul(ds_ij, k_block)

            # Gradient wrt K: dk += dS_ij^T @ Q
            dk[:, :, c_start:c_end, :] += np.matmul(ds_ij.swapaxes(-1, -2), q_block)

    return dq, dk, dv


class FlashAttention2(Module):
    """
    FlashAttention-2 Module for pure NumPy causal self-attention.
    Provides identical outputs to standard CausalSelfAttention while eliminating O(T^2) memory spikes.
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        block_r: int = 64,
        block_c: int = 64,
        causal: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.block_r = int(block_r)
        self.block_c = int(block_c)
        self.causal = bool(causal)
        self.scale = 1.0 / np.sqrt(self.d_head)

    def forward(
        self,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
    ) -> np.ndarray:
        """
        q, k, v: (B, H, T, d_head) or (B, T, d_model)
        """
        reshaped = False
        if q.ndim == 3:
            B, T, D = q.shape
            q = q.reshape(B, T, self.n_heads, self.d_head).swapaxes(1, 2)
            k = k.reshape(B, T, self.n_heads, self.d_head).swapaxes(1, 2)
            v = v.reshape(B, T, self.n_heads, self.d_head).swapaxes(1, 2)
            reshaped = True

        out, lse = flash_attention_2_forward(
            q, k, v,
            causal=self.causal,
            block_r=self.block_r,
            block_c=self.block_c,
            scale=self.scale,
        )

        self.cache["q"] = q
        self.cache["k"] = k
        self.cache["v"] = v
        self.cache["out"] = out
        self.cache["lse"] = lse
        self.cache["reshaped"] = reshaped

        if reshaped:
            B, H, T, d = out.shape
            return out.swapaxes(1, 2).reshape(B, T, B * 0 + H * d)
        return out

    def backward(self, grad_out: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Analytical backward pass for FlashAttention-2.
        """
        reshaped = self.cache["reshaped"]
        q = self.cache["q"]
        k = self.cache["k"]
        v = self.cache["v"]
        out = self.cache["out"]
        lse = self.cache["lse"]

        if reshaped:
            B, T, D = grad_out.shape
            grad_out = grad_out.reshape(B, T, self.n_heads, self.d_head).swapaxes(1, 2)

        dq, dk, dv = flash_attention_2_backward(
            grad_out, q, k, v, out, lse,
            causal=self.causal,
            block_r=self.block_r,
            block_c=self.block_c,
            scale=self.scale,
        )

        if reshaped:
            B, H, T, d = dq.shape
            dq = dq.swapaxes(1, 2).reshape(B, T, H * d)
            dk = dk.swapaxes(1, 2).reshape(B, T, H * d)
            dv = dv.swapaxes(1, 2).reshape(B, T, H * d)

        return dq, dk, dv

    @staticmethod
    def get_peak_memory_bytes(seq_len: int, d_model: int, block_r: int = 64, block_c: int = 64) -> int:
        """Returns peak attention matrix allocation size: O(block_r * block_c) vs O(seq_len^2)."""
        flash_peak = block_r * block_c * 8  # float64
        standard_peak = seq_len * seq_len * 8
        return flash_peak, standard_peak
