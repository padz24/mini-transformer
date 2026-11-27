"""
Causal Self-Attention Layer implemented in pure NumPy.
Fulfills Unsur 3 and Tahap 3 of AGENT.md, upgraded in v0.2.0/v0.3.0/v0.5.0:
- Multi-Head Causal Self-Attention with Q, K, V projection matrices.
- Grouped-Query Attention (GQA) supporting configurable ratio of Q heads to KV heads.
- KV-Cache support storing only n_kv_heads for accelerated O(1) query inference generation on CPU.
- Analytical backward pass with exact gradient computation and group summation over query heads.
"""

from typing import Optional, Tuple
import numpy as np
from mini_transformer.layers import (
    Module,
    Linear,
    Dropout,
    precompute_rope_freqs,
    rotate_half,
    apply_rotary_emb,
    backward_rotary_emb,
)

# Enhance Module and Linear for seamless compatibility
if not hasattr(Module, "parameters"):
    Module.parameters = lambda self: [p for _, p, _ in self.get_params()]
if not hasattr(Linear, "w"):
    Linear.w = property(lambda self: self.params["W"], lambda self, val: self.params.__setitem__("W", val))
if not hasattr(Linear, "dw"):
    Linear.dw = property(lambda self: self.grads["W"], lambda self, val: self.grads.__setitem__("W", val))
if not hasattr(Linear, "b"):
    Linear.b = property(lambda self: self.params.get("b"), lambda self, val: self.params.__setitem__("b", val))
if not hasattr(Linear, "db"):
    Linear.db = property(lambda self: self.grads.get("b"), lambda self, val: self.grads.__setitem__("b", val))


class KVCache:
    """
    Pre-allocated fixed-buffer Key-Value Cache for fast, zero-reallocation autoregressive inference.
    
    Eliminates dynamic array concatenation (np.concatenate) by maintaining fixed contiguous
    NumPy arrays on the heap and performing in-place index assignment. Slices returned
    for attention score computations are non-copying zero-overhead views.
    Supports Grouped-Query Attention (GQA) by pre-allocating buffer for n_kv_heads.
    """
    def __init__(
        self,
        batch_size: int,
        n_heads: int,
        max_len: int,
        d_k: int,
        dtype: np.dtype = np.float64,
        n_kv_heads: Optional[int] = None,
    ):
        if n_kv_heads is not None:
            n_heads = n_kv_heads
        self.batch_size = int(batch_size)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_heads)
        self.max_len = int(max_len)
        self.d_k = int(d_k)
        self.dtype = dtype

        self.k_buffer = np.zeros((self.batch_size, self.n_heads, self.max_len, self.d_k), dtype=dtype)
        self.v_buffer = np.zeros((self.batch_size, self.n_heads, self.max_len, self.d_k), dtype=dtype)
        self.current_len = 0

    @property
    def k(self) -> np.ndarray:
        return self.k_buffer

    @property
    def v(self) -> np.ndarray:
        return self.v_buffer

    @property
    def length(self) -> int:
        return self.current_len

    @property
    def curr_len(self) -> int:
        return self.current_len

    @property
    def pos(self) -> int:
        return self.current_len

    @property
    def seq_len(self) -> int:
        return self.current_len

    @property
    def memory_bytes(self) -> int:
        return int(self.k_buffer.nbytes + self.v_buffer.nbytes)

    def get_positions(self) -> np.ndarray:
        """Returns 1D int64 global token positions currently stored in cache."""
        return np.arange(self.current_len, dtype=np.int64)

    def reset(self) -> None:
        """Resets the active sequence length pointer to 0."""
        self.current_len = 0

    def update(self, k_new: np.ndarray, v_new: np.ndarray) -> tuple:
        """
        In-place updates the cache buffer with newly computed Key and Value tensors.
        
        Args:
            k_new: np.ndarray of shape (B, n_kv_heads, T_new, d_k)
            v_new: np.ndarray of shape (B, n_kv_heads, T_new, d_k)
            
        Returns:
            Tuple of non-copying views (k_view, v_view) spanning active length [0:current_len].
        """
        assert k_new.shape == v_new.shape, f"k_new and v_new shapes must match: {k_new.shape} vs {v_new.shape}"
        assert k_new.shape[0] == self.batch_size, f"Batch size mismatch: {k_new.shape[0]} vs {self.batch_size}"
        assert k_new.shape[1] == self.n_heads, f"n_heads mismatch: {k_new.shape[1]} vs {self.n_heads}"
        assert k_new.shape[3] == self.d_k, f"d_k mismatch: {k_new.shape[3]} vs {self.d_k}"

        t_new = k_new.shape[2]
        start = self.current_len
        end = start + t_new

        if end > self.max_len:
            raise ValueError(
                f"KV cache overflow: requested sequence length {end} exceeds max_len {self.max_len}."
            )

        # In-place index assignment: zero heap array allocation
        self.k_buffer[:, :, start:end, :] = k_new
        self.v_buffer[:, :, start:end, :] = v_new
        self.current_len = end

        # Return non-copying slice views of active sequence length
        return self.k_buffer[:, :, :end, :], self.v_buffer[:, :, :end, :]

    def get_views(self) -> tuple:
        """Returns non-copying views of the active key and value buffers."""
        return self.k_buffer[:, :, :self.current_len, :], self.v_buffer[:, :, :self.current_len, :]

    @property
    def k_view(self) -> np.ndarray:
        return self.k_buffer[:, :, :self.current_len, :]

    @property
    def v_view(self) -> np.ndarray:
        return self.v_buffer[:, :, :self.current_len, :]

    def __len__(self) -> int:
        return self.current_len

    def __getitem__(self, idx: int) -> np.ndarray:
        if idx == 0:
            return self.k_buffer[:, :, :self.current_len, :]
        elif idx == 1:
            return self.v_buffer[:, :, :self.current_len, :]
        raise IndexError(f"KVCache index out of range: {idx}")

    def __iter__(self):
        return iter((self.k_buffer[:, :, :self.current_len, :], self.v_buffer[:, :, :self.current_len, :]))

    def __repr__(self) -> str:
        return (
            f"KVCache(batch_size={self.batch_size}, n_heads={self.n_heads}, "
            f"max_len={self.max_len}, d_k={self.d_k}, current_len={self.current_len})"
        )


class RingBufferKVCache:
    """
    Fixed-capacity circular Key-Value Cache for Sliding Window Attention with optional Attention Sinks.
    Pins the first `sink_tokens` entries permanently in dedicated sink buffers and maintains
    O(W) constant memory on CPU by writing subsequent tokens to in-place circular slots
    ((pos - sink_tokens) % window_size).
    """
    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int = 1,
        window_size: int = 128,
        d_k: int = 64,
        sink_tokens: int = 0,
        dtype: np.dtype = np.float32,
        **kwargs,
    ):
        if "n_heads" in kwargs and n_kv_heads == 1:
            n_kv_heads = kwargs["n_heads"]
        # Positional compatibility guard for legacy 5th-arg `dtype`
        if isinstance(sink_tokens, (type, np.dtype)):
            dtype = sink_tokens
            sink_tokens = kwargs.pop("sink_tokens", 0)
        elif "sink_tokens" in kwargs and sink_tokens == 0:
            sink_tokens = kwargs["sink_tokens"]

        if isinstance(window_size, bool) or window_size is None or int(window_size) <= 0:
            raise ValueError(f"window_size must be a positive integer, got {window_size}")
        if isinstance(sink_tokens, bool) or not isinstance(sink_tokens, (int, np.integer)) or int(sink_tokens) < 0:
            raise ValueError(f"sink_tokens must be a non-negative integer, got {sink_tokens!r}")

        self.batch_size = int(batch_size)
        self.n_kv_heads = int(n_kv_heads)
        self.n_heads = int(n_kv_heads)
        self.window_size = int(window_size)
        self.d_k = int(d_k)
        self.sink_tokens = int(sink_tokens)
        self.dtype = dtype

        self.k_buffer = np.zeros((self.batch_size, self.n_kv_heads, self.window_size, self.d_k), dtype=self.dtype)
        self.v_buffer = np.zeros((self.batch_size, self.n_kv_heads, self.window_size, self.d_k), dtype=self.dtype)
        self.sink_k_buffer = np.zeros((self.batch_size, self.n_kv_heads, self.sink_tokens, self.d_k), dtype=self.dtype)
        self.sink_v_buffer = np.zeros((self.batch_size, self.n_kv_heads, self.sink_tokens, self.d_k), dtype=self.dtype)
        self.k_cache = self.k_buffer
        self.v_cache = self.v_buffer
        self.total_tokens = 0

    @property
    def current_len(self) -> int:
        if self.sink_tokens == 0:
            return min(self.total_tokens, self.window_size)
        n_sinks = min(self.total_tokens, self.sink_tokens)
        n_ring = min(max(0, self.total_tokens - self.sink_tokens), self.window_size)
        return n_sinks + n_ring

    @property
    def length(self) -> int:
        return self.current_len

    @property
    def curr_len(self) -> int:
        return self.current_len

    @property
    def pos(self) -> int:
        return self.total_tokens

    @property
    def seq_len(self) -> int:
        return self.total_tokens

    @property
    def memory_bytes(self) -> int:
        return int(
            self.k_buffer.nbytes
            + self.v_buffer.nbytes
            + self.sink_k_buffer.nbytes
            + self.sink_v_buffer.nbytes
        )

    @property
    def global_pos(self) -> int:
        return self.total_tokens

    @global_pos.setter
    def global_pos(self, val: int) -> None:
        self.total_tokens = int(val)

    @property
    def k(self) -> np.ndarray:
        return self.k_buffer

    @property
    def v(self) -> np.ndarray:
        return self.v_buffer

    def reset(self) -> None:
        """Resets the cumulative sequence length pointer to 0."""
        self.total_tokens = 0

    def update(
        self,
        k_new: np.ndarray,
        v_new: np.ndarray,
        global_pos: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Updates the sink and circular buffers with newly arrived key and value tensors.

        Args:
            k_new: np.ndarray of shape (B, n_kv_heads, T_new, d_k)
            v_new: np.ndarray of shape (B, n_kv_heads, T_new, d_k)
            global_pos: Optional explicit global token index for start of k_new.

        Returns:
            Tuple of active key and value views in strictly chronological order ([sinks, ring]).
        """
        assert k_new.shape == v_new.shape, f"k_new and v_new shapes must match: {k_new.shape} vs {v_new.shape}"
        assert k_new.shape[0] == self.batch_size, f"Batch size mismatch: {k_new.shape[0]} vs {self.batch_size}"
        assert k_new.shape[1] == self.n_kv_heads, f"n_kv_heads mismatch: {k_new.shape[1]} vs {self.n_kv_heads}"
        assert k_new.shape[3] == self.d_k, f"d_k mismatch: {k_new.shape[3]} vs {self.d_k}"

        t_new = k_new.shape[2]
        if t_new == 0:
            return self.get_view()
        start_pos = self.total_tokens if global_pos is None else int(global_pos)
        S = self.sink_tokens
        W = self.window_size

        if S > 0 and start_pos < S:
            sink_take = min(t_new, S - start_pos)
            self.sink_k_buffer[:, :, start_pos:start_pos + sink_take, :] = k_new[:, :, :sink_take, :]
            self.sink_v_buffer[:, :, start_pos:start_pos + sink_take, :] = v_new[:, :, :sink_take, :]
            rem_k = k_new[:, :, sink_take:, :]
            rem_v = v_new[:, :, sink_take:, :]
            ring_start = 0
        else:
            rem_k = k_new
            rem_v = v_new
            ring_start = start_pos - S

        rem_len = rem_k.shape[2]
        if rem_len > 0:
            if rem_len == 1:
                slot = ring_start % W
                self.k_buffer[:, :, slot:slot + 1, :] = rem_k
                self.v_buffer[:, :, slot:slot + 1, :] = rem_v
            elif rem_len <= W:
                slots = (ring_start + np.arange(rem_len)) % W
                self.k_buffer[:, :, slots, :] = rem_k
                self.v_buffer[:, :, slots, :] = rem_v
            else:
                k_tail = rem_k[:, :, -W:, :]
                v_tail = rem_v[:, :, -W:, :]
                tail_start = ring_start + rem_len - W
                slots = (tail_start + np.arange(W)) % W
                self.k_buffer[:, :, slots, :] = k_tail
                self.v_buffer[:, :, slots, :] = v_tail

        self.total_tokens = start_pos + t_new
        return self.get_view()

    def get_view(self) -> Tuple[np.ndarray, np.ndarray]:
        """Returns active keys and values in strictly chronological order ([sinks, ring])."""
        if self.total_tokens == 0:
            return self.k_buffer[:, :, :0, :], self.v_buffer[:, :, :0, :]

        if self.sink_tokens == 0:
            active_len = min(self.total_tokens, self.window_size)
            if self.total_tokens <= self.window_size:
                return self.k_buffer[:, :, :active_len, :], self.v_buffer[:, :, :active_len, :]
            oldest_slot = self.total_tokens % self.window_size
            if oldest_slot == 0:
                return self.k_buffer[:, :, :self.window_size, :], self.v_buffer[:, :, :self.window_size, :]
            k_view = np.concatenate([self.k_buffer[:, :, oldest_slot:, :], self.k_buffer[:, :, :oldest_slot, :]], axis=2)
            v_view = np.concatenate([self.v_buffer[:, :, oldest_slot:, :], self.v_buffer[:, :, :oldest_slot, :]], axis=2)
            return k_view, v_view

        n_sinks = min(self.total_tokens, self.sink_tokens)
        n_ring_total = max(0, self.total_tokens - self.sink_tokens)
        s_k = self.sink_k_buffer[:, :, :n_sinks, :]
        s_v = self.sink_v_buffer[:, :, :n_sinks, :]
        if n_ring_total == 0:
            return s_k, s_v

        if n_ring_total <= self.window_size:
            r_k = self.k_buffer[:, :, :n_ring_total, :]
            r_v = self.v_buffer[:, :, :n_ring_total, :]
        else:
            oldest_slot = n_ring_total % self.window_size
            if oldest_slot == 0:
                r_k = self.k_buffer[:, :, :self.window_size, :]
                r_v = self.v_buffer[:, :, :self.window_size, :]
            else:
                r_k = np.concatenate([self.k_buffer[:, :, oldest_slot:, :], self.k_buffer[:, :, :oldest_slot, :]], axis=2)
                r_v = np.concatenate([self.v_buffer[:, :, oldest_slot:, :], self.v_buffer[:, :, :oldest_slot, :]], axis=2)

        return np.concatenate([s_k, r_k], axis=2), np.concatenate([s_v, r_v], axis=2)

    def get_positions(self) -> np.ndarray:
        """Returns 1D int64 global token positions of entries returned by get_view()."""
        if self.total_tokens == 0:
            return np.empty((0,), dtype=np.int64)
        if self.sink_tokens == 0:
            n = min(self.total_tokens, self.window_size)
            return np.arange(self.total_tokens - n, self.total_tokens, dtype=np.int64)
        n_sinks = min(self.total_tokens, self.sink_tokens)
        n_ring_total = max(0, self.total_tokens - self.sink_tokens)
        n_ring = min(n_ring_total, self.window_size)
        sink_pos = np.arange(0, n_sinks, dtype=np.int64)
        if n_ring == 0:
            return sink_pos
        ring_pos = np.arange(self.total_tokens - n_ring, self.total_tokens, dtype=np.int64)
        return np.concatenate([sink_pos, ring_pos])

    def get_views(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.get_view()

    @property
    def k_view(self) -> np.ndarray:
        return self.get_view()[0]

    @property
    def v_view(self) -> np.ndarray:
        return self.get_view()[1]

    def __len__(self) -> int:
        return self.current_len

    def __getitem__(self, idx: int) -> np.ndarray:
        return self.get_view()[idx]

    def __iter__(self):
        return iter(self.get_view())

    def __repr__(self) -> str:
        return (
            f"RingBufferKVCache(batch_size={self.batch_size}, n_kv_heads={self.n_kv_heads}, "
            f"window_size={self.window_size}, d_k={self.d_k}, sink_tokens={self.sink_tokens}, "
            f"total_tokens={self.total_tokens})"
        )


class _AttnParamsProxy(dict):
    """Proxy dictionary mapping parameter names to underlying projection matrices."""
    def __init__(self, attn):
        super().__init__()
        self._attn = attn
        self._refresh()

    def _refresh(self):
        super().clear()
        for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            proj = getattr(self._attn, proj_name, None)
            if proj is not None and hasattr(proj, "params") and hasattr(proj.params, "items"):
                for p_key, p_val in proj.params.items():
                    super().__setitem__(f"{proj_name}.{p_key}", p_val)

    def __getitem__(self, key):
        self._refresh()
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._refresh()
        return super().get(key, default)

    def __contains__(self, key):
        self._refresh()
        return super().__contains__(key)

    def __len__(self):
        self._refresh()
        return super().__len__()

    def items(self):
        self._refresh()
        return super().items()

    def values(self):
        self._refresh()
        return super().values()

    def keys(self):
        self._refresh()
        return super().keys()

    def __iter__(self):
        self._refresh()
        return super().__iter__()

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        parts = key.split(".", 1) if isinstance(key, str) else []
        if len(parts) == 2:
            mod_name, param_name = parts
            mod = getattr(self._attn, mod_name, None)
            if mod is not None and hasattr(mod, "params"):
                if param_name == "w" and "W" in mod.params:
                    target_name = "W"
                elif param_name == "B" and "b" in mod.params:
                    target_name = "b"
                else:
                    target_name = param_name
                mod.params[target_name] = value
                if hasattr(mod, "grads") and hasattr(mod.grads, "__contains__") and target_name in mod.grads:
                    mod.grads[target_name] = np.zeros_like(value)
                self._refresh()

    def update(self, *args, **kwargs):
        if len(args) == 1 and isinstance(args[0], _AttnParamsProxy):
            args[0]._refresh()
        other = dict(*args, **kwargs)
        for k, v in other.items():
            self[k] = v
        self._refresh()

    def setdefault(self, key, default=None):
        self._refresh()
        if super().__contains__(key):
            return super().__getitem__(key)
        self[key] = default
        return self[key]

    def __ior__(self, other):
        self.update(other)
        return self

    def __or__(self, other):
        self._refresh()
        if isinstance(other, _AttnParamsProxy):
            other._refresh()
        return super().__or__(other)

    def __ror__(self, other):
        self._refresh()
        if isinstance(other, _AttnParamsProxy):
            other._refresh()
        return super().__ror__(other)

    def copy(self):
        self._refresh()
        return dict(super().items())

    def __repr__(self):
        self._refresh()
        return super().__repr__()

    def __eq__(self, other):
        self._refresh()
        if isinstance(other, _AttnParamsProxy):
            other._refresh()
        return super().__eq__(other)

    def __ne__(self, other):
        self._refresh()
        if isinstance(other, _AttnParamsProxy):
            other._refresh()
        return super().__ne__(other)

    def __delitem__(self, key):
        self._refresh()
        if not super().__contains__(key):
            raise KeyError(key)
        parts = key.split(".", 1) if isinstance(key, str) else []
        if len(parts) == 2:
            mod_name, param_name = parts
            mod = getattr(self._attn, mod_name, None)
            if mod is not None and hasattr(mod, "params") and param_name in mod.params:
                del mod.params[param_name]
        self._refresh()

    def pop(self, key, *args):
        if len(args) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {1 + len(args)}")
        self._refresh()
        if super().__contains__(key):
            val = super().__getitem__(key)
            del self[key]
            return val
        if args:
            return args[0]
        raise KeyError(key)

    def popitem(self):
        self._refresh()
        if not super().__len__():
            raise KeyError("popitem(): dictionary is empty")
        key = next(reversed(super().keys()))
        val = super().__getitem__(key)
        del self[key]
        return key, val

    def clear(self):
        for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            proj = getattr(self._attn, proj_name, None)
            if proj is not None and hasattr(proj, "params") and hasattr(proj.params, "clear"):
                proj.params.clear()
        self._refresh()


class CausalSelfAttention(Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int = 2,
        bias: bool = False,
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
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        if n_kv_heads is None:
            n_kv_heads = n_heads
        assert 1 <= n_kv_heads <= n_heads, f"n_kv_heads ({n_kv_heads}) must be between 1 and n_heads ({n_heads})"
        assert n_heads % n_kv_heads == 0, f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.num_groups = n_heads // n_kv_heads
        self.d_k = d_model // n_heads
        self.scale = 1.0 / np.sqrt(self.d_k)
        self.use_rope = use_rope
        self.max_seq_len = max_seq_len
        self.rope_base = rope_base
        self.dropout_p = float(dropout)
        self.dropout = Dropout(p=dropout)

        if self.use_rope:
            assert self.d_k % 2 == 0, f"Head dimension d_k ({self.d_k}) must be even for RoPE"
            self.cos, self.sin = precompute_rope_freqs(self.d_k, max_seq_len=max_seq_len, base=rope_base)
        else:
            self.cos = None
            self.sin = None

        # Q, K, V linear projections
        # Q projects to (n_heads * d_k) == d_model
        # K and V project to (n_kv_heads * d_k)
        self.q_proj = Linear(d_model, d_model, bias=bias, init_scale=init_scale)
        self.k_proj = Linear(d_model, self.n_kv_heads * self.d_k, bias=bias, init_scale=init_scale)
        self.v_proj = Linear(d_model, self.n_kv_heads * self.d_k, bias=bias, init_scale=init_scale)

        # Output projection
        self.out_proj = Linear(d_model, d_model, bias=True, init_scale=init_scale)

        # Inspectable attributes for tests and introspection
        self.last_k_rep = None
        self.last_attn_weights = None
        self.params = _AttnParamsProxy(self)

    def init_cache(self, batch_size: int = 1, max_len: Optional[int] = None, dtype: Optional[np.dtype] = None):
        if dtype is None:
            dtype = np.float32 if self.window_size is not None else np.float64
        if self.window_size is not None:
            return RingBufferKVCache(
                batch_size=batch_size,
                n_kv_heads=self.n_kv_heads,
                window_size=self.window_size,
                d_k=self.d_k,
                sink_tokens=self.sink_tokens,
                dtype=dtype,
            )
        if max_len is None:
            max_len = self.max_seq_len
        return KVCache(
            batch_size=batch_size,
            n_heads=self.n_heads,
            max_len=max_len,
            d_k=self.d_k,
            dtype=dtype,
            n_kv_heads=self.n_kv_heads,
        )

    def _build_mask(self, q_pos: np.ndarray, k_pos: np.ndarray) -> np.ndarray:
        """Builds causal (+ optional sliding window & attention sink) boolean mask."""
        diff = q_pos - k_pos
        if self.window_size is not None:
            if self.sink_tokens > 0:
                return (diff >= 0) & ((diff < self.window_size) | (k_pos < self.sink_tokens))
            return (diff >= 0) & (diff < self.window_size)
        return diff >= 0

    def _clear_eval_caches(self) -> None:
        self.cache.clear()
        self.dropout.cache.clear()
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            if hasattr(proj, "cache") and isinstance(proj.cache, dict):
                proj.cache.clear()

    def _tiled_attention_forward(
        self,
        Q_mh: np.ndarray,
        K_mh: np.ndarray,
        V_mh: np.ndarray,
        q_pos_1d: np.ndarray,
        k_pos_1d: np.ndarray,
        store_lse: bool = False,
        chunk_q: int = 256,
        chunk_k: int = 512,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Memory-efficient tiled online-softmax attention without materializing (B, n_heads, T_q, T_k).
        Skips key blocks strictly outside causal / window+sink bounds.
        """
        B, H, T_q, d_k = Q_mh.shape
        T_k = K_mh.shape[2]
        use_f32 = (not self.training) and (K_mh.dtype == np.float32 or (T_q * T_k > 1024 * 1024))
        tile_dtype = np.float32 if use_f32 else np.float64
        scale_val = tile_dtype(self.scale)

        context_mh = np.empty((B, H, T_q, d_k), dtype=np.float64)
        L_logsumexp = np.empty((B, H, T_q, 1), dtype=np.float64) if store_lse else None

        for q_start in range(0, T_q, chunk_q):
            q_end = min(q_start + chunk_q, T_q)
            q_len = q_end - q_start
            q_pos_blk = q_pos_1d[q_start:q_end]
            q_pos_min = int(q_pos_blk[0])
            q_pos_max = int(q_pos_blk[-1])
            q_pos_col = q_pos_blk[:, None]

            Q_blk = np.ascontiguousarray(Q_mh[:, :, q_start:q_end, :], dtype=tile_dtype)

            m_i = np.full((B, H, q_len, 1), -np.inf, dtype=tile_dtype)
            l_i = np.zeros((B, H, q_len, 1), dtype=tile_dtype)
            acc = np.zeros((B, H, q_len, d_k), dtype=tile_dtype)

            for k_start in range(0, T_k, chunk_k):
                k_end = min(k_start + chunk_k, T_k)
                k_pos_blk = k_pos_1d[k_start:k_end]
                k_pos_min = int(k_pos_blk[0])
                k_pos_max = int(k_pos_blk[-1])

                # Skip strictly future key blocks
                if k_pos_min > q_pos_max:
                    break
                # Skip key blocks strictly outside sliding window and not sinks
                if (
                    self.window_size is not None
                    and k_pos_min >= self.sink_tokens
                    and (q_pos_min - k_pos_max) >= self.window_size
                ):
                    continue

                K_blk = K_mh[:, :, k_start:k_end, :]
                V_blk = V_mh[:, :, k_start:k_end, :]
                if self.num_groups > 1:
                    K_blk = np.repeat(K_blk, self.num_groups, axis=1)
                    V_blk = np.repeat(V_blk, self.num_groups, axis=1)
                K_blk = np.ascontiguousarray(K_blk, dtype=tile_dtype)
                V_blk = np.ascontiguousarray(V_blk, dtype=tile_dtype)

                scores_blk = np.matmul(Q_blk, K_blk.transpose(0, 1, 3, 2))
                scores_blk *= scale_val

                all_valid = (k_pos_max <= q_pos_min) and (
                    self.window_size is None
                    or k_pos_max < self.sink_tokens
                    or (q_pos_max - k_pos_min) < self.window_size
                )

                if all_valid:
                    m_blk = np.max(scores_blk, axis=-1, keepdims=True)
                    m_new = np.maximum(m_i, m_blk)
                    alpha = np.where(np.isfinite(m_i), np.exp(m_i - m_new), tile_dtype(0.0))
                    scores_blk -= m_new
                    np.exp(scores_blk, out=scores_blk)
                    l_i = l_i * alpha + np.sum(scores_blk, axis=-1, keepdims=True)
                    acc = acc * alpha + np.matmul(scores_blk, V_blk)
                    m_i = m_new
                else:
                    mask_blk = self._build_mask(q_pos_col, k_pos_blk[None, :])
                    scores_blk = np.where(mask_blk, scores_blk, tile_dtype(-np.inf))
                    m_blk = np.max(scores_blk, axis=-1, keepdims=True)
                    m_new = np.maximum(m_i, m_blk)
                    valid = np.isfinite(m_new)
                    safe_m_new = np.where(valid, m_new, tile_dtype(0.0))
                    alpha = np.where(np.isfinite(m_i), np.exp(m_i - safe_m_new), tile_dtype(0.0))
                    safe_scores = np.where(mask_blk, scores_blk - safe_m_new, tile_dtype(-np.inf))
                    p_blk = np.exp(safe_scores)
                    l_i = l_i * alpha + np.sum(p_blk, axis=-1, keepdims=True)
                    acc = acc * alpha + np.matmul(p_blk, V_blk)
                    m_i = m_new

            context_mh[:, :, q_start:q_end, :] = acc / np.maximum(l_i, tile_dtype(1e-12))
            if store_lse:
                L_logsumexp[:, :, q_start:q_end, :] = np.where(
                    np.isfinite(m_i), m_i + np.log(np.maximum(l_i, 1e-12)), -np.inf
                )

        return context_mh, L_logsumexp

    def forward(self, X: np.ndarray, past_kv=None, use_cache: bool = False, cache=None, attn_mask: Optional[np.ndarray] = None, **kwargs):
        """
        Forward pass for Causal Self-Attention with GQA support.
        X shape: (B, T, d_model)
        If use_cache is True:
          - If past_kv is a KVCache: updates cache in-place and returns (out, past_kv)
          - If past_kv is a (K_past, V_past) tuple: concatenates and returns (out, (K_mh, V_mh))
          - If past_kv is None: computes full context and returns (out, (K_mh, V_mh))
        """
        self.dropout.training = self.training
        cache_kwarg_used = cache is not None
        if cache is not None:
            past_kv = cache
            use_cache = True

        B, T, C = X.shape

        if past_kv is not None and use_cache:
            if isinstance(past_kv, (KVCache, RingBufferKVCache)):
                # -------------------------------------------------------------
                # Optimized Pre-allocated Fixed-Buffer KV-Cache (v0.3.0 / v0.5.0 GQA / v0.6.0 SWA / v0.7.0 Hybrid)
                # -------------------------------------------------------------
                t_past = getattr(past_kv, "pos", past_kv.current_len)

                Q = self.q_proj.forward(X)  # (B, T, d_model)
                k_new = self.k_proj.forward(X)  # (B, T, n_kv_heads * d_k)
                v_new = self.v_proj.forward(X)  # (B, T, n_kv_heads * d_k)

                Q_mh = Q.reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
                k_new_mh = k_new.reshape(B, T, self.n_kv_heads, self.d_k).transpose(0, 2, 1, 3)
                v_new_mh = v_new.reshape(B, T, self.n_kv_heads, self.d_k).transpose(0, 2, 1, 3)

                if self.use_rope:
                    needed_len = t_past + T
                    if self.cos is None or needed_len > self.cos.shape[-2]:
                        new_len = max(needed_len + 1024, (self.cos.shape[-2] * 2 if self.cos is not None else 2048))
                        self.cos, self.sin = precompute_rope_freqs(self.d_k, max_seq_len=new_len, base=self.rope_base)
                        self.max_seq_len = new_len
                    Q_mh = apply_rotary_emb(Q_mh, self.cos, self.sin, offset=t_past)
                    k_new_mh = apply_rotary_emb(k_new_mh, self.cos, self.sin, offset=t_past)

                if isinstance(past_kv, RingBufferKVCache) and T > 1:
                    # Multi-token prefill into RingBufferKVCache:
                    # Capture exact global key positions BEFORE updating cache (handles sink+ring gap).
                    k_prev_pos = past_kv.get_positions()
                    K_prev, V_prev = past_kv.get_view()
                    k_prev_len = K_prev.shape[2]
                    if k_prev_len > 0:
                        K_all = np.concatenate([K_prev, k_new_mh], axis=2)
                        V_all = np.concatenate([V_prev, v_new_mh], axis=2)
                    else:
                        K_all = k_new_mh
                        V_all = v_new_mh

                    q_pos_1d = np.arange(t_past, t_past + T, dtype=np.int64)
                    k_pos_1d = np.concatenate([k_prev_pos, q_pos_1d]) if k_prev_len > 0 else q_pos_1d
                    past_kv.update(k_new_mh, v_new_mh, global_pos=t_past)

                    t_k_all = K_all.shape[2]
                    use_tiled = (T * t_k_all > 512 * 512) or (not self.training and (T > 256 or t_k_all > 256))
                    if use_tiled:
                        context_mh, _ = self._tiled_attention_forward(
                            Q_mh, K_all, V_all, q_pos_1d, k_pos_1d, store_lse=False
                        )
                        self.last_k_rep = None
                        self.last_attn_weights = None
                    else:
                        if self.num_groups > 1:
                            K_view_rep = np.repeat(K_all, self.num_groups, axis=1)
                            V_view_rep = np.repeat(V_all, self.num_groups, axis=1)
                        else:
                            K_view_rep = K_all
                            V_view_rep = V_all

                        scores = np.matmul(Q_mh, K_view_rep.transpose(0, 1, 3, 2)) * self.scale
                        mask = self._build_mask(q_pos_1d[:, None], k_pos_1d[None, :])
                        scores_masked = np.where(mask, scores, -np.inf)

                        scores_max = np.max(scores_masked, axis=-1, keepdims=True)
                        exp_scores = np.exp(scores_masked - scores_max)
                        attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
                        attn_weights_dropped = self.dropout.forward(attn_weights)
                        context_mh = np.matmul(attn_weights_dropped, V_view_rep)

                        self.last_k_rep = K_view_rep
                        self.last_attn_weights = attn_weights
                else:
                    # In-place index assignment into pre-allocated buffer
                    K_view, V_view = past_kv.update(k_new_mh, v_new_mh)
                    t_total = past_kv.current_len

                    use_tiled = (
                        isinstance(past_kv, KVCache)
                        and ((T * t_total > 512 * 512) or (not self.training and T > 256))
                    )
                    if use_tiled:
                        q_pos_1d = np.arange(t_past, t_total, dtype=np.int64)
                        k_pos_1d = np.arange(0, t_total, dtype=np.int64)
                        context_mh, _ = self._tiled_attention_forward(
                            Q_mh, K_view, V_view, q_pos_1d, k_pos_1d, store_lse=False
                        )
                        self.last_k_rep = None
                        self.last_attn_weights = None
                    else:
                        # Repeat KV heads for GQA if num_groups > 1
                        if self.num_groups > 1:
                            K_view_rep = np.repeat(K_view, self.num_groups, axis=1)
                            V_view_rep = np.repeat(V_view, self.num_groups, axis=1)
                        else:
                            K_view_rep = K_view
                            V_view_rep = V_view

                        # Scaled dot-product: (B, n_heads, T, t_total)
                        scores = np.matmul(Q_mh, K_view_rep.transpose(0, 1, 3, 2)) * self.scale

                        if T == 1:
                            # Single-token decoding: query attends to all active cached keys
                            if isinstance(past_kv, KVCache) and self.window_size is not None and t_total > self.window_size:
                                k_pos = np.arange(0, t_total, dtype=np.int64)[None, :]
                                q_pos = np.array([[t_past]], dtype=np.int64)
                                mask = self._build_mask(q_pos, k_pos)
                                scores_masked = np.where(mask, scores, -np.inf)
                            else:
                                scores_masked = scores
                        else:
                            # Multi-token decoding / prompt in KVCache: causal mask or custom attn_mask
                            if attn_mask is not None:
                                causal_mask = attn_mask
                            else:
                                q_pos = np.arange(t_past, t_total, dtype=np.int64)[:, None]
                                k_pos = np.arange(0, t_total, dtype=np.int64)[None, :]
                                causal_mask = self._build_mask(q_pos, k_pos)
                            scores_masked = np.where(causal_mask, scores, -np.inf)

                        scores_max = np.max(scores_masked, axis=-1, keepdims=True)
                        exp_scores = np.exp(scores_masked - scores_max)
                        attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
                        attn_weights_dropped = self.dropout.forward(attn_weights)

                        context_mh = np.matmul(attn_weights_dropped, V_view_rep)

                        if not self.training and t_total > 256:
                            self.last_k_rep = None
                            self.last_attn_weights = None
                        else:
                            self.last_k_rep = K_view_rep
                            self.last_attn_weights = attn_weights

                context = context_mh.transpose(0, 2, 1, 3).reshape(B, T, C)
                out = self.out_proj.forward(context)

                if not self.training:
                    self._clear_eval_caches()

                if cache_kwarg_used:
                    return out
                return out, past_kv

            else:
                # -------------------------------------------------------------
                # Legacy Dynamic Concatenation Cache (v0.2.0 compatibility)
                # -------------------------------------------------------------
                K_past, V_past = past_kv  # shapes: (B, n_kv_heads, T_past, d_k)
                Q = self.q_proj.forward(X)  # (B, T, d_model)
                k_new = self.k_proj.forward(X)  # (B, T, n_kv_heads * d_k)
                v_new = self.v_proj.forward(X)  # (B, T, n_kv_heads * d_k)

                Q_mh = Q.reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
                k_new_mh = k_new.reshape(B, T, self.n_kv_heads, self.d_k).transpose(0, 2, 1, 3)
                v_new_mh = v_new.reshape(B, T, self.n_kv_heads, self.d_k).transpose(0, 2, 1, 3)

                t_past = K_past.shape[2]
                if self.use_rope:
                    needed_len = t_past + T
                    if self.cos is None or needed_len > self.cos.shape[-2]:
                        new_len = max(needed_len + 1024, (self.cos.shape[-2] * 2 if self.cos is not None else 2048))
                        self.cos, self.sin = precompute_rope_freqs(self.d_k, max_seq_len=new_len, base=self.rope_base)
                        self.max_seq_len = new_len
                    Q_mh = apply_rotary_emb(Q_mh, self.cos, self.sin, offset=t_past)
                    k_new_mh = apply_rotary_emb(k_new_mh, self.cos, self.sin, offset=t_past)

                # Concatenate along sequence dimension (axis 2)
                K_mh = np.concatenate([K_past, k_new_mh], axis=2)
                V_mh = np.concatenate([V_past, v_new_mh], axis=2)
                t_total = K_mh.shape[2]

                if self.num_groups > 1:
                    K_mh_rep = np.repeat(K_mh, self.num_groups, axis=1)
                    V_mh_rep = np.repeat(V_mh, self.num_groups, axis=1)
                else:
                    K_mh_rep = K_mh
                    V_mh_rep = V_mh

                scores = np.matmul(Q_mh, K_mh_rep.transpose(0, 1, 3, 2)) * self.scale

                if T == 1:
                    if self.window_size is not None and t_total > self.window_size:
                        k_pos = np.arange(0, t_total, dtype=np.int64)[None, :]
                        q_pos = np.array([[t_past]], dtype=np.int64)
                        mask = self._build_mask(q_pos, k_pos)
                        scores_masked = np.where(mask, scores, -np.inf)
                    else:
                        scores_masked = scores
                else:
                    q_pos = np.arange(t_past, t_total, dtype=np.int64)[:, None]
                    k_pos = np.arange(0, t_total, dtype=np.int64)[None, :]
                    causal_mask = self._build_mask(q_pos, k_pos)
                    scores_masked = np.where(causal_mask, scores, -np.inf)

                scores_max = np.max(scores_masked, axis=-1, keepdims=True)
                exp_scores = np.exp(scores_masked - scores_max)
                attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
                attn_weights_dropped = self.dropout.forward(attn_weights)

                context_mh = np.matmul(attn_weights_dropped, V_mh_rep)
                context = context_mh.transpose(0, 2, 1, 3).reshape(B, T, C)
                out = self.out_proj.forward(context)

                self.last_k_rep = K_mh_rep
                self.last_attn_weights = attn_weights

                if not self.training:
                    self._clear_eval_caches()

                if cache_kwarg_used:
                    return out
                return out, (K_mh, V_mh)

        # Full context forward pass (training or initial prompt evaluation)
        # 1. Project to Q, K, V
        Q = self.q_proj.forward(X)  # (B, T, d_model)
        K = self.k_proj.forward(X)  # (B, T, n_kv_heads * d_k)
        V = self.v_proj.forward(X)  # (B, T, n_kv_heads * d_k)

        # 2. Reshape into multi-head format: Q -> (B, n_heads, T, d_k), K/V -> (B, n_kv_heads, T, d_k)
        Q_mh = Q.reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        K_mh = K.reshape(B, T, self.n_kv_heads, self.d_k).transpose(0, 2, 1, 3)
        V_mh = V.reshape(B, T, self.n_kv_heads, self.d_k).transpose(0, 2, 1, 3)

        if self.use_rope:
            if self.cos is None or T > self.cos.shape[-2]:
                new_len = max(T + 1024, (self.cos.shape[-2] * 2 if self.cos is not None else 2048))
                self.cos, self.sin = precompute_rope_freqs(self.d_k, max_seq_len=new_len, base=self.rope_base)
                self.max_seq_len = new_len
            Q_mh_rot = apply_rotary_emb(Q_mh, self.cos, self.sin)
            K_mh_rot = apply_rotary_emb(K_mh, self.cos, self.sin)
        else:
            Q_mh_rot = Q_mh
            K_mh_rot = K_mh

        use_tiled = (
            attn_mask is None
            and (
                (T * T > 512 * 512 and (not self.training or self.dropout_p == 0.0))
                or (not self.training and T > 256)
            )
        )

        if use_tiled:
            pos_1d = np.arange(T, dtype=np.int64)
            context_mh, L_logsumexp = self._tiled_attention_forward(
                Q_mh_rot, K_mh_rot, V_mh, pos_1d, pos_1d, store_lse=self.training
            )
            context = context_mh.transpose(0, 2, 1, 3).reshape(B, T, C)
            out = self.out_proj.forward(context)

            self.last_k_rep = None
            self.last_attn_weights = None

            if self.training:
                self.cache.clear()
                self.cache["tiled"] = True
                self.cache["Q_mh"] = Q_mh_rot
                self.cache["K_mh"] = K_mh_rot
                self.cache["V_mh"] = V_mh
                self.cache["context_mh"] = context_mh
                self.cache["L_logsumexp"] = L_logsumexp
                self.cache["B"] = B
                self.cache["T"] = T
                self.cache["C"] = C
            else:
                self._clear_eval_caches()

            if use_cache:
                return out, (K_mh_rot, V_mh)
            return out

        # 3. Repeat K and V along head dimension if num_groups > 1
        if self.num_groups > 1:
            K_rep = np.repeat(K_mh_rot, self.num_groups, axis=1)
            V_rep = np.repeat(V_mh, self.num_groups, axis=1)
        else:
            K_rep = K_mh_rot
            V_rep = V_mh

        # 4. Scaled dot-product: (B, n_heads, T, T)
        scores = np.matmul(Q_mh_rot, K_rep.transpose(0, 1, 3, 2)) * self.scale

        # 5. Causal mask (band + sink mask if window_size is specified and < T, else lower triangular)
        if attn_mask is not None:
            causal_mask = attn_mask
        elif self.window_size is not None and self.window_size < T:
            q_pos = np.arange(T, dtype=np.int64)[:, None]
            k_pos = np.arange(T, dtype=np.int64)[None, :]
            causal_mask = self._build_mask(q_pos, k_pos)
        else:
            causal_mask = np.tril(np.ones((T, T), dtype=bool))
        scores_masked = np.where(causal_mask, scores, -np.inf)

        # 6. Numerically stable softmax along last axis
        scores_max = np.max(scores_masked, axis=-1, keepdims=True)
        exp_scores = np.exp(scores_masked - scores_max)
        attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        attn_weights_dropped = self.dropout.forward(attn_weights)

        # 7. Context vector: (B, n_heads, T, d_k)
        context_mh = np.matmul(attn_weights_dropped, V_rep)

        # 8. Concatenate heads back to (B, T, d_model)
        context = context_mh.transpose(0, 2, 1, 3).reshape(B, T, C)

        # 9. Output projection
        out = self.out_proj.forward(context)

        self.last_k_rep = K_rep
        self.last_attn_weights = attn_weights

        if self.training:
            # Cache variables for backward pass
            self.cache["tiled"] = False
            self.cache["Q_mh"] = Q_mh_rot
            self.cache["K_rep"] = K_rep
            self.cache["V_rep"] = V_rep
            self.cache["attn_weights"] = attn_weights
            self.cache["attn_weights_dropped"] = attn_weights_dropped
            self.cache["causal_mask"] = causal_mask
            self.cache["B"] = B
            self.cache["T"] = T
            self.cache["C"] = C
        else:
            self._clear_eval_caches()

        if use_cache:
            return out, (K_mh_rot, V_mh)
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """
        Analytical backward pass for Causal Self-Attention with GQA.
        Supports both dense backward and FlashAttention-recompute tiled backward.
        grad_out shape: (B, T, d_model)
        Returns: grad_X of shape (B, T, d_model)
        """
        self.dropout.training = self.training
        B = self.cache["B"]
        T = self.cache["T"]
        C = self.cache["C"]

        # 1. Output projection backward
        d_context = self.out_proj.backward(grad_out)  # (B, T, d_model)

        # 2. Reshape d_context to multi-head: (B, n_heads, T, d_k)
        d_context_mh = d_context.reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)

        if self.cache.get("tiled", False):
            # FlashAttention-recompute tiled backward (zero (B, H, T, T) allocation)
            Q_mh = self.cache["Q_mh"]
            K_mh = self.cache["K_mh"]
            V_mh = self.cache["V_mh"]
            context_mh = self.cache["context_mh"]
            L_logsumexp = self.cache["L_logsumexp"]

            d_Q_mh = np.zeros_like(Q_mh, dtype=np.float64)
            d_K_mh = np.zeros_like(K_mh, dtype=np.float64)
            d_V_mh = np.zeros_like(V_mh, dtype=np.float64)

            D_all = np.sum(d_context_mh * context_mh, axis=-1, keepdims=True)
            pos_1d = np.arange(T, dtype=np.int64)
            chunk_q = 128
            chunk_k = 256

            for q_start in range(0, T, chunk_q):
                q_end = min(q_start + chunk_q, T)
                q_pos_blk = pos_1d[q_start:q_end]
                q_pos_min = int(q_pos_blk[0])
                q_pos_max = int(q_pos_blk[-1])
                q_pos_col = q_pos_blk[:, None]

                Q_blk = Q_mh[:, :, q_start:q_end, :]
                dO_blk = d_context_mh[:, :, q_start:q_end, :]
                L_blk = L_logsumexp[:, :, q_start:q_end, :]
                D_blk = D_all[:, :, q_start:q_end, :]
                dQ_blk = np.zeros_like(Q_blk, dtype=np.float64)

                for k_start in range(0, T, chunk_k):
                    k_end = min(k_start + chunk_k, T)
                    k_pos_blk = pos_1d[k_start:k_end]
                    k_pos_min = int(k_pos_blk[0])
                    k_pos_max = int(k_pos_blk[-1])

                    if k_pos_min > q_pos_max:
                        break
                    if (
                        self.window_size is not None
                        and k_pos_min >= self.sink_tokens
                        and (q_pos_min - k_pos_max) >= self.window_size
                    ):
                        continue

                    K_blk = K_mh[:, :, k_start:k_end, :]
                    V_blk = V_mh[:, :, k_start:k_end, :]
                    if self.num_groups > 1:
                        K_blk_rep = np.repeat(K_blk, self.num_groups, axis=1)
                        V_blk_rep = np.repeat(V_blk, self.num_groups, axis=1)
                    else:
                        K_blk_rep = K_blk
                        V_blk_rep = V_blk

                    scores_blk = np.matmul(Q_blk, K_blk_rep.transpose(0, 1, 3, 2)) * self.scale
                    mask_blk = self._build_mask(q_pos_col, k_pos_blk[None, :])
                    safe_diff = np.where(mask_blk, scores_blk - L_blk, -np.inf)
                    P_blk = np.exp(safe_diff)

                    dP_blk = np.matmul(dO_blk, V_blk_rep.transpose(0, 1, 3, 2))
                    dS_blk = P_blk * (dP_blk - D_blk) * self.scale

                    dQ_blk += np.matmul(dS_blk, K_blk_rep)
                    dK_blk_rep = np.matmul(dS_blk.transpose(0, 1, 3, 2), Q_blk)
                    dV_blk_rep = np.matmul(P_blk.transpose(0, 1, 3, 2), dO_blk)

                    k_len = k_end - k_start
                    if self.num_groups > 1:
                        d_K_mh[:, :, k_start:k_end, :] += np.sum(
                            dK_blk_rep.reshape(B, self.n_kv_heads, self.num_groups, k_len, self.d_k),
                            axis=2,
                        )
                        d_V_mh[:, :, k_start:k_end, :] += np.sum(
                            dV_blk_rep.reshape(B, self.n_kv_heads, self.num_groups, k_len, self.d_k),
                            axis=2,
                        )
                    else:
                        d_K_mh[:, :, k_start:k_end, :] += dK_blk_rep
                        d_V_mh[:, :, k_start:k_end, :] += dV_blk_rep

                d_Q_mh[:, :, q_start:q_end, :] = dQ_blk
        else:
            Q_mh = self.cache["Q_mh"]
            K_rep = self.cache["K_rep"]
            V_rep = self.cache["V_rep"]
            attn_weights = self.cache["attn_weights"]
            causal_mask = self.cache["causal_mask"]

            # 3. Gradients w.r.t attention weights and V_rep
            attn_weights_dropped = self.cache.get("attn_weights_dropped", attn_weights)
            d_attn_weights_dropped = np.matmul(d_context_mh, V_rep.transpose(0, 1, 3, 2))  # (B, n_heads, T, T)
            d_V_rep = np.matmul(attn_weights_dropped.transpose(0, 1, 3, 2), d_context_mh)  # (B, n_heads, T, d_k)

            # Backward through attention dropout
            d_attn_weights = self.dropout.backward(d_attn_weights_dropped)

            # 4. Backward through softmax
            sum_dP_P = np.sum(d_attn_weights * attn_weights, axis=-1, keepdims=True)
            d_scores = attn_weights * (d_attn_weights - sum_dP_P)

            # Zero out gradients for masked positions
            d_scores = np.where(causal_mask, d_scores, 0.0)

            # 5. Scale gradient
            d_scores = d_scores * self.scale

            # 6. Gradients w.r.t Q_mh and K_rep
            d_Q_mh = np.matmul(d_scores, K_rep)  # (B, n_heads, T, d_k)
            d_K_rep = np.matmul(d_scores.transpose(0, 1, 3, 2), Q_mh)  # (B, n_heads, T, d_k)

            # 7. Sum gradients over group dimension for GQA
            if self.num_groups > 1:
                d_K_mh = np.sum(d_K_rep.reshape(B, self.n_kv_heads, self.num_groups, T, self.d_k), axis=2)
                d_V_mh = np.sum(d_V_rep.reshape(B, self.n_kv_heads, self.num_groups, T, self.d_k), axis=2)
            else:
                d_K_mh = d_K_rep
                d_V_mh = d_V_rep

        # 8. Backward through RoPE if enabled
        if self.use_rope:
            d_Q_mh = backward_rotary_emb(d_Q_mh, self.cos, self.sin)
            d_K_mh = backward_rotary_emb(d_K_mh, self.cos, self.sin)

        # 9. Reshape d_Q, d_K, d_V to 3D token sequences
        d_Q = d_Q_mh.transpose(0, 2, 1, 3).reshape(B, T, C)
        d_K = d_K_mh.transpose(0, 2, 1, 3).reshape(B, T, self.n_kv_heads * self.d_k)
        d_V = d_V_mh.transpose(0, 2, 1, 3).reshape(B, T, self.n_kv_heads * self.d_k)

        # 10. Backward through Q, K, V projections
        dX_q = self.q_proj.backward(d_Q)
        dX_k = self.k_proj.backward(d_K)
        dX_v = self.v_proj.backward(d_V)

        # 11. Total gradient w.r.t input X
        grad_X = dX_q + dX_k + dX_v
        return grad_X

    def get_params(self):
        params = []
        for item in self.q_proj.get_params():
            params.append(("q_proj." + item[0], item[1], item[2]))
        for item in self.k_proj.get_params():
            params.append(("k_proj." + item[0], item[1], item[2]))
        for item in self.v_proj.get_params():
            params.append(("v_proj." + item[0], item[1], item[2]))
        for item in self.out_proj.get_params():
            params.append(("out_proj." + item[0], item[1], item[2]))
        return params

    def get_grads(self):
        grads = []
        for name, g in self.q_proj.get_grads():
            grads.append(("q_proj." + name, g))
        for name, g in self.k_proj.get_grads():
            grads.append(("k_proj." + name, g))
        for name, g in self.v_proj.get_grads():
            grads.append(("v_proj." + name, g))
        for name, g in self.out_proj.get_grads():
            grads.append(("out_proj." + name, g))
        return grads

    def zero_grad(self):
        self.q_proj.zero_grad()
        self.k_proj.zero_grad()
        self.v_proj.zero_grad()
        self.out_proj.zero_grad()
