"""
Transformer Block implemented in pure NumPy.
Fulfills Unsur 4 and Unsur 5 of AGENT.md, upgraded in v0.2.0:
- Pre-LN / Pre-RMSNorm Transformer Block with Residual Connections:
    x1 = x + SelfAttention(Norm1(x))
    x2 = x1 + FeedForward(Norm2(x1))
- Supports LayerNorm or modern RMSNorm (LLaMA style).
- Supports KV-Cache during autoregressive generation.
"""

from typing import Optional
import numpy as np
from mini_transformer.layers import Module, LayerNorm, RMSNorm, FeedForward, SwiGLU, Dropout
from mini_transformer.attention import CausalSelfAttention, KVCache


class TransformerBlock(Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int = 2,
        d_ff: int = None,
        activation: str = "relu",
        norm_type: str = "layernorm",
        init_scale: float = 0.02,
        use_rope: bool = False,
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
        dropout: float = 0.0,
        n_kv_heads: Optional[int] = None,
        window_size: Optional[int] = None,
        sink_tokens: int = 0,
        **kwargs,
    ):
        super().__init__()
        if "max_len" in kwargs:
            max_seq_len = kwargs["max_len"]
        if "n_kv_head" in kwargs and n_kv_heads is None:
            n_kv_heads = kwargs["n_kv_head"]
        if "window_size" in kwargs and window_size is None:
            window_size = kwargs["window_size"]
        if "sink_tokens" in kwargs and sink_tokens == 0:
            sink_tokens = kwargs["sink_tokens"]
        if isinstance(window_size, bool) or (window_size is not None and window_size <= 0):
            raise ValueError(f"window_size must be a positive integer, got {window_size}")
        if isinstance(sink_tokens, bool) or not isinstance(sink_tokens, (int, np.integer)) or int(sink_tokens) < 0:
            raise ValueError(f"sink_tokens must be a non-negative integer, got {sink_tokens!r}")

        self.window_size = int(window_size) if window_size is not None else None
        self.sink_tokens = int(sink_tokens)
        self.attention_type = (
            "global"
            if self.window_size is None
            else ("swa+sink" if self.sink_tokens > 0 else "swa")
        )

        self.d_model = d_model
        self.norm_type = norm_type.lower()
        self.activation = activation.lower()
        self.use_rope = use_rope
        self.dropout_p = float(dropout)

        if self.norm_type == "rmsnorm":
            self.ln1 = RMSNorm(d_model)
            self.ln2 = RMSNorm(d_model)
        else:
            self.ln1 = LayerNorm(d_model)
            self.ln2 = LayerNorm(d_model)

        attn_mode = kwargs.get("attention_type", "global")
        if attn_mode == "mla" or kwargs.get("use_mla"):
            from mini_transformer.mla import MultiHeadLatentAttention, MLAConfig
            mla_cfg = kwargs.get("mla_config")
            if mla_cfg is None:
                d_c = kwargs.get("d_c", max(16, d_model // 4))
                d_r = kwargs.get("d_r", max(8, d_model // 8))
                mla_cfg = MLAConfig(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_c=d_c,
                    d_r=d_r,
                    init_scale=init_scale,
                    max_seq_len=max_seq_len,
                    rope_base=rope_base,
                )
            self.attn = MultiHeadLatentAttention(mla_cfg)
            self.n_kv_heads = n_heads
            self.num_groups = 1
            self.is_mla = True
        else:
            self.is_mla = False
            self.attn = CausalSelfAttention(
                d_model,
                n_heads=n_heads,
                bias=False,
                init_scale=init_scale,
                use_rope=use_rope,
                max_seq_len=max_seq_len,
                rope_base=rope_base,
                dropout=dropout,
                n_kv_heads=n_kv_heads,
                window_size=self.window_size,
                sink_tokens=self.sink_tokens,
            )
            self.n_kv_heads = self.attn.n_kv_heads
            self.num_groups = self.attn.num_groups

        if self.activation == "swiglu":
            self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, bias=False, init_scale=init_scale)
        elif self.activation in ("moe", "sparse_moe"):
            from mini_transformer.moe import SparseMoE
            num_experts = int(kwargs.get("num_experts", 8))
            top_k = int(kwargs.get("top_k", 2))
            capacity_factor = float(kwargs.get("capacity_factor", 1.25))
            aux_loss_weight = float(kwargs.get("aux_loss_weight", 0.01))
            self.ffn = SparseMoE(
                d_model=d_model,
                d_ff=d_ff,
                num_experts=num_experts,
                top_k=top_k,
                capacity_factor=capacity_factor,
                aux_loss_weight=aux_loss_weight,
            )
        else:
            self.ffn = FeedForward(d_model=d_model, d_ff=d_ff, activation=activation, init_scale=init_scale)

        self.ffn_dropout = Dropout(p=dropout)

    @staticmethod
    def _clear_module_caches(mod: Module) -> None:
        if hasattr(mod, "cache") and isinstance(mod.cache, dict):
            mod.cache.clear()
        for attr_name in ("fc1", "act", "fc2", "w_gate", "w_up", "w_down", "q_proj", "k_proj", "v_proj", "out_proj", "dropout"):
            sub = getattr(mod, attr_name, None)
            if sub is not None and hasattr(sub, "cache") and isinstance(sub.cache, dict):
                sub.cache.clear()

    def forward(self, X: np.ndarray, past_kv=None, use_cache: bool = False, attn_mask: Optional[np.ndarray] = None, **kwargs):
        """
        Forward pass with Pre-Normalization and residual connections.
        Supports KV-Cache when use_cache=True.
        """
        # Sublayer 1: Attention
        norm1 = self.ln1.forward(X)
        if not self.training:
            self.ln1.cache.clear()

        if use_cache:
            if getattr(self, "is_mla", False):
                attn_out = self.attn.forward(norm1, cache=past_kv, offset=kwargs.get("offset", 0))
                next_kv = past_kv
            else:
                attn_out, next_kv = self.attn.forward(norm1, past_kv=past_kv, use_cache=True, attn_mask=attn_mask, **kwargs)
        else:
            if getattr(self, "is_mla", False):
                attn_out = self.attn.forward(norm1, offset=kwargs.get("offset", 0))
            else:
                attn_out = self.attn.forward(norm1, attn_mask=attn_mask, **kwargs)
            next_kv = None

        X1 = X + attn_out

        # Sublayer 2: Feed-Forward
        norm2 = self.ln2.forward(X1)
        if not self.training:
            self.ln2.cache.clear()

        T = norm2.shape[1]
        if not self.training and T > 512:
            chunk_size = 256
            ffn_out = np.empty_like(norm2)
            for s in range(0, T, chunk_size):
                e = min(s + chunk_size, T)
                ffn_out[:, s:e, :] = self.ffn.forward(norm2[:, s:e, :])
                self._clear_module_caches(self.ffn)
        else:
            ffn_out = self.ffn.forward(norm2)
            if not self.training:
                self._clear_module_caches(self.ffn)

        ffn_dropped = self.ffn_dropout.forward(ffn_out)
        if not self.training:
            self.ffn_dropout.cache.clear()
            self._clear_module_caches(self.attn)
            self.cache.clear()

        X2 = X1 + ffn_dropped

        if use_cache:
            return X2, next_kv
        return X2

    def forward_with_cache(self, X: np.ndarray, past_kv=None):
        """Convenience wrapper for cached forward pass."""
        return self.forward(X, past_kv=past_kv, use_cache=True)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """Backward pass through residuals and normalizations."""
        # Sublayer 2 backward
        grad_ffn_dropped = self.ffn_dropout.backward(grad_out)
        grad_norm2 = self.ffn.backward(grad_ffn_dropped)
        dX1_from_ln2 = self.ln2.backward(grad_norm2)
        grad_X1 = grad_out + dX1_from_ln2

        # Sublayer 1 backward
        grad_norm1 = self.attn.backward(grad_X1)
        dX_from_ln1 = self.ln1.backward(grad_norm1)
        grad_X = grad_X1 + dX_from_ln1

        return grad_X

    def get_params(self):
        params = []
        for item in self.ln1.get_params():
            params.append(("ln1." + item[0], item[1], item[2]))
        for item in self.attn.get_params():
            params.append(("attn." + item[0], item[1], item[2]))
        for item in self.ln2.get_params():
            params.append(("ln2." + item[0], item[1], item[2]))
        for item in self.ffn.get_params():
            params.append(("ffn." + item[0], item[1], item[2]))
        return params

    def get_grads(self):
        grads = []
        for name, g in self.ln1.get_grads():
            grads.append(("ln1." + name, g))
        for name, g in self.attn.get_grads():
            grads.append(("attn." + name, g))
        for name, g in self.ln2.get_grads():
            grads.append(("ln2." + name, g))
        for name, g in self.ffn.get_grads():
            grads.append(("ffn." + name, g))
        return grads

    def zero_grad(self):
        self.ln1.zero_grad()
        self.attn.zero_grad()
        self.ln2.zero_grad()
        self.ffn.zero_grad()
