"""
Full MiniTransformer Architecture implemented in pure NumPy.
Upgraded in v0.2.0:
- LayerNorm and modern RMSNorm support (Llama style).
- Integrated Model Persistence: model.save() and MiniTransformer.load_pretrained()
  bundling weights, hyperparameters, and vocabulary in self-contained .npz format.
- KV-Cache acceleration for fast CPU autoregressive text generation.
- Integrated generate() and generate_with_cache() instance methods.
"""

import collections.abc
import json
import types
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import numpy as np

if not hasattr(types, "IteratorType"):
    types.IteratorType = collections.abc.Iterator
from mini_transformer.layers import (
    Module,
    Embedding,
    PositionalEmbedding,
    LayerNorm,
    RMSNorm,
    Linear,
    TiedLinear,
)
from mini_transformer.attention import KVCache, RingBufferKVCache
from mini_transformer.block import TransformerBlock
from mini_transformer.tokenizer import CharacterTokenizer, BPETokenizer
from mini_transformer.sampler import sample_next_token, sample_token, generate
from mini_transformer.quantization import quantize_weights, dequantize_weights


class ModelBundle(tuple):
    """
    A 2-tuple of (model, tokenizer) that also delegates attribute access to model.
    Enables both `model, tokenizer = load_pretrained(...)` and `model = load_pretrained(...)`.
    """
    def __new__(cls, model, tokenizer):
        return super().__new__(cls, (model, tokenizer))

    def __getattr__(self, name):
        return getattr(self[0], name)

    def __setattr__(self, name, value):
        if name in ("__dict__", "_model", "_tokenizer"):
            super().__setattr__(name, value)
        else:
            setattr(self[0], name, value)


class MiniTransformer(Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int = 64,
        n_layer: int = 2,
        n_head: int = 2,
        d_model: int = 64,
        d_ff: int = None,
        activation: str = "relu",
        norm_type: str = "layernorm",
        init_scale: float = 0.02,
        use_rope: bool = False,
        tie_weights: bool = False,
        dropout: float = 0.0,
        n_kv_head: Optional[int] = None,
        n_kv_heads: Optional[int] = None,
        window_size: Optional[int] = None,
        global_attn_every: Optional[int] = None,
        global_layers: Optional[Any] = None,
        sink_tokens: int = 0,
        rope_base: float = 10000.0,
        **kwargs,
    ):
        super().__init__()
        if "weight_tying" in kwargs:
            tie_weights = kwargs["weight_tying"]
        if "n_heads" in kwargs:
            n_head = kwargs["n_heads"]
        if "n_layers" in kwargs:
            n_layer = kwargs["n_layers"]
        if "max_len" in kwargs:
            block_size = kwargs["max_len"]
        elif "max_seq_len" in kwargs:
            block_size = kwargs["max_seq_len"]
        if "window_size" in kwargs and window_size is None:
            window_size = kwargs["window_size"]
        if "global_attn_every" in kwargs and global_attn_every is None:
            global_attn_every = kwargs["global_attn_every"]
        if "global_layers" in kwargs and global_layers is None:
            global_layers = kwargs["global_layers"]
        if "sink_tokens" in kwargs and sink_tokens == 0:
            sink_tokens = kwargs["sink_tokens"]
        if "rope_base" in kwargs and rope_base == 10000.0:
            rope_base = kwargs["rope_base"]

        if isinstance(window_size, bool) or (window_size is not None and window_size <= 0):
            raise ValueError(f"window_size must be a positive integer, got {window_size}")
        if isinstance(sink_tokens, bool) or not isinstance(sink_tokens, (int, np.integer)) or int(sink_tokens) < 0:
            raise ValueError(f"sink_tokens must be a non-negative integer, got {sink_tokens!r}")
        if global_attn_every is not None:
            if (
                isinstance(global_attn_every, bool)
                or not isinstance(global_attn_every, (int, np.integer))
                or int(global_attn_every) <= 0
            ):
                raise ValueError(f"global_attn_every must be a positive integer, got {global_attn_every!r}")
            global_attn_every = int(global_attn_every)

        resolved_global_layers: Optional[List[int]] = None
        if global_layers is not None:
            if isinstance(global_layers, (str, bytes)) or not isinstance(global_layers, collections.abc.Iterable):
                raise ValueError(f"global_layers must be an iterable of layer indices, got {global_layers!r}")
            cleaned_layers = []
            for idx_l in global_layers:
                if isinstance(idx_l, bool) or not isinstance(idx_l, (int, np.integer)):
                    raise ValueError(f"global_layers entries must be integers, got {idx_l!r}")
                l_int = int(idx_l)
                if l_int < 0 or l_int >= n_layer:
                    raise ValueError(f"global_layers index {l_int} out of range [0, {n_layer})")
                cleaned_layers.append(l_int)
            resolved_global_layers = sorted(set(cleaned_layers))

        self.window_size = int(window_size) if window_size is not None else None
        self.global_attn_every = global_attn_every
        self.global_layers = resolved_global_layers
        self.sink_tokens = int(sink_tokens)
        self.rope_base = float(rope_base)

        resolved_kv = n_kv_heads if n_kv_heads is not None else n_kv_head
        if resolved_kv is None:
            resolved_kv = kwargs.get("n_kv_heads", kwargs.get("n_kv_head", None))
        if resolved_kv is None:
            resolved_kv = n_head

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_kv_head = resolved_kv
        self.n_kv_heads = resolved_kv
        self.d_model = d_model
        self.activation = activation.lower()
        self.norm_type = norm_type.lower()
        self.init_scale = init_scale
        self.use_rope = use_rope
        self.tie_weights = tie_weights
        self.dropout = float(dropout)

        if d_ff is not None:
            self.d_ff = d_ff
        elif self.activation == "swiglu":
            d_ff_calc = int(8 * d_model / 3)
            self.d_ff = ((d_ff_calc + 15) // 16) * 16
        else:
            self.d_ff = 4 * d_model

        # 1. Token & Positional Embeddings
        self.tok_emb = Embedding(vocab_size, d_model, init_scale=init_scale)
        if self.use_rope:
            self.pos_emb = None
        else:
            self.pos_emb = PositionalEmbedding(block_size, d_model, init_scale=init_scale)

        # 2. Transformer Blocks (with per-layer hybrid global / SWA / SWA+sink scheduling)
        global_set = set(self.global_layers) if self.global_layers is not None else set()
        self.layer_attention_types: List[str] = []
        self.blocks = []
        for l in range(n_layer):
            is_global = (
                self.window_size is None
                or (l in global_set)
                or (self.global_attn_every is not None and (l + 1) % self.global_attn_every == 0)
            )
            if is_global:
                layer_window = None
                layer_sink = 0
                layer_type = "global"
            else:
                layer_window = self.window_size
                layer_sink = self.sink_tokens
                layer_type = "swa+sink" if self.sink_tokens > 0 else "swa"
            self.layer_attention_types.append(layer_type)
            if kwargs.get("attention_type") == "mla" or kwargs.get("use_mla"):
                block_attn_type = "mla"
            else:
                block_attn_type = layer_type
            self.blocks.append(
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_head,
                    d_ff=self.d_ff,
                    activation=self.activation,
                    norm_type=self.norm_type,
                    init_scale=init_scale,
                    use_rope=self.use_rope,
                    max_seq_len=max(block_size, 2048) if self.use_rope else block_size,
                    rope_base=self.rope_base,
                    dropout=self.dropout,
                    n_kv_heads=self.n_kv_heads,
                    window_size=layer_window,
                    sink_tokens=layer_sink,
                    attention_type=block_attn_type,
                    mla_config=kwargs.get("mla_config"),
                    d_c=kwargs.get("d_c"),
                    d_r=kwargs.get("d_r"),
                    use_flash_attn=kwargs.get("use_flash_attn", False),
                )
            )

        # 3. Final Normalization
        if self.norm_type == "rmsnorm":
            self.ln_f = RMSNorm(d_model)
        else:
            self.ln_f = LayerNorm(d_model)

        # 4. Language Modeling Output Head
        if self.tie_weights:
            self.lm_head = TiedLinear(self.tok_emb)
        else:
            self.lm_head = Linear(d_model, vocab_size, bias=False, init_scale=init_scale)

    def init_kv_cache(
        self,
        batch_size: int = 1,
        max_seq_len: Optional[int] = None,
        dtype: np.dtype = np.float32,
    ) -> List[Any]:
        """Initializes per-layer KV caches (KVCache for global layers, RingBufferKVCache for SWA layers)."""
        effective_max_len = self.block_size if max_seq_len is None else int(max_seq_len)
        d_k = self.d_model // self.n_head
        caches: List[Any] = []
        for block in self.blocks:
            if block.window_size is not None:
                caches.append(
                    RingBufferKVCache(
                        batch_size=batch_size,
                        n_kv_heads=self.n_kv_heads,
                        window_size=block.window_size,
                        d_k=d_k,
                        sink_tokens=block.sink_tokens,
                        dtype=dtype,
                    )
                )
            else:
                caches.append(
                    KVCache(
                        batch_size=batch_size,
                        n_heads=self.n_kv_heads,
                        max_len=effective_max_len,
                        d_k=d_k,
                        dtype=dtype,
                        n_kv_heads=self.n_kv_heads,
                    )
                )
        return caches

    def _clear_eval_caches(self) -> None:
        self.cache.clear()
        self.tok_emb.cache.clear()
        if self.pos_emb is not None:
            self.pos_emb.cache.clear()
        self.ln_f.cache.clear()
        self.lm_head.cache.clear()

    def forward(
        self,
        idx: np.ndarray,
        past_kvs=None,
        use_cache: bool = False,
        attn_mask: Optional[np.ndarray] = None,
        return_hidden_state: bool = False,
        **kwargs,
    ):
        """
        Forward pass of MiniTransformer.
        idx: (B, T) integer array of token IDs.
        If use_cache is True: returns (logits, next_kvs) or (logits, next_kvs, hidden_state)
        If past_kvs is provided: decodes single new token (T=1) or chunk using past KV caches.
        If attn_mask is provided: applies custom attention mask (e.g. Medusa tree attention).
        If return_hidden_state is True: also returns post-norm hidden representations.
        """
        B, T = idx.shape

        if past_kvs is not None and use_cache:
            # Incremental single-token or cached multi-token decoding
            tok_embeddings = self.tok_emb.forward(idx)
            if self.pos_emb is not None:
                first_cache = past_kvs[0]
                t_past = getattr(first_cache, "pos", getattr(first_cache, "current_len", None))
                if t_past is None:
                    t_past = first_cache[0].shape[2]
                if T == 1:
                    pos = np.array([min(t_past, self.block_size - 1)], dtype=np.int64)
                else:
                    pos = np.minimum(np.arange(t_past, t_past + T, dtype=np.int64), self.block_size - 1)
                pos_embeddings = self.pos_emb.forward(pos)
                x = tok_embeddings + pos_embeddings
            else:
                x = tok_embeddings

            next_kvs = []
            for block, p_kv in zip(self.blocks, past_kvs):
                x, n_kv = block.forward(x, past_kv=p_kv, use_cache=True, attn_mask=attn_mask, **kwargs)
                next_kvs.append(n_kv)

            x = self.ln_f.forward(x)
            logits = self.lm_head.forward(x)
            if not self.training:
                self._clear_eval_caches()
            if return_hidden_state:
                return logits, next_kvs, x
            return logits, next_kvs

        assert T <= self.block_size, f"Sequence length T={T} exceeds block_size={self.block_size}"

        # Full context forward pass
        tok_embeddings = self.tok_emb.forward(idx)  # (B, T, d_model)
        if self.pos_emb is not None:
            positions = np.arange(T, dtype=np.int64)
            pos_embeddings = self.pos_emb.forward(positions)  # (1, T, d_model)
            x = tok_embeddings + pos_embeddings
        else:
            x = tok_embeddings

        next_kvs = []
        for block in self.blocks:
            if use_cache:
                x, n_kv = block.forward(x, past_kv=None, use_cache=True, attn_mask=attn_mask, **kwargs)
                next_kvs.append(n_kv)
            else:
                x = block.forward(x, attn_mask=attn_mask, **kwargs)

        x = self.ln_f.forward(x)
        logits = self.lm_head.forward(x)

        if not self.training:
            self._clear_eval_caches()

        if return_hidden_state:
            if use_cache:
                return logits, next_kvs, x
            return logits, x

        if use_cache:
            return logits, next_kvs
        return logits

    def forward_with_cache(self, idx: np.ndarray, past_kvs=None):
        """Convenience wrapper for cached forward pass."""
        return self.forward(idx, past_kvs=past_kvs, use_cache=True)

    def backward(self, grad_logits: np.ndarray):
        """End-to-end backward pass through all layers back to embeddings."""
        grad_x = self.lm_head.backward(grad_logits)
        grad_x = self.ln_f.backward(grad_x)
        for block in reversed(self.blocks):
            grad_x = block.backward(grad_x)
        if self.pos_emb is not None:
            self.pos_emb.backward(grad_x)
        self.tok_emb.backward(grad_x)
        return None

    def train(self, mode: bool = True):
        self.training = bool(mode)
        self.tok_emb.train(mode)
        if self.pos_emb is not None:
            self.pos_emb.train(mode)
        for block in self.blocks:
            block.train(mode)
        self.ln_f.train(mode)
        self.lm_head.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def get_all_params_and_grads(self):
        """Returns list of (name, param_array, grad_array) tuples for all parameters."""
        items = []

        def add_module(prefix, mod):
            for item in mod.get_params():
                name = item[0]
                p = item[1]
                g = item[2] if len(item) > 2 else mod.grads.get(name)
                items.append((f"{prefix}.{name}", p, g))

        add_module("tok_emb", self.tok_emb)
        if self.pos_emb is not None:
            add_module("pos_emb", self.pos_emb)
        for i, block in enumerate(self.blocks):
            add_module(f"blocks.{i}", block)
        add_module("ln_f", self.ln_f)
        if not self.tie_weights:
            add_module("lm_head", self.lm_head)

        return items

    def zero_grad(self):
        """Zeros all parameter gradients in-place."""
        self.tok_emb.zero_grad()
        if self.pos_emb is not None:
            self.pos_emb.zero_grad()
        for block in self.blocks:
            block.zero_grad()
        self.ln_f.zero_grad()
        if not self.tie_weights:
            self.lm_head.zero_grad()

    def count_parameters(self) -> int:
        total = 0
        for _, p, _ in self.get_all_params_and_grads():
            total += p.size
        return total

    def parameters(self):
        """Returns all parameter arrays in the model."""
        return [p for _, p, _ in self.get_all_params_and_grads()]

    # -------------------------------------------------------------
    # Persistence Methods (v0.2.1 Requirement, v0.5.0 Quantization)
    # -------------------------------------------------------------
    def save(self, filepath: str, tokenizer: Any = None, quantize_int8: bool = False) -> None:
        """
        Saves model weights, hyperparameter configuration, and optional tokenizer
        into a single self-contained compressed NumPy bundle (.npz).
        Supports both CharacterTokenizer and BPETokenizer.
        When quantize_int8=True, 2D weight matrices are quantized to per-row INT8
        with float32 scale factors, achieving ~3.7x to 4x checkpoint compression.
        """
        if isinstance(tokenizer, bool):
            quantize_int8 = tokenizer
            tokenizer = None

        save_dict = {}
        for name, param, _ in self.get_all_params_and_grads():
            if quantize_int8 and param.ndim == 2:
                w_int8, scales = quantize_weights(param)
                save_dict[f"param_{name}_qint8"] = w_int8
                save_dict[f"param_{name}_scale"] = scales
            else:
                save_dict[f"param_{name}"] = param

        config = {
            "version": "0.6.0",
            "vocab_size": self.vocab_size,
            "block_size": self.block_size,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "n_kv_heads": self.n_kv_heads,
            "n_kv_head": self.n_kv_heads,
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "activation": self.activation,
            "norm_type": self.norm_type,
            "init_scale": self.init_scale,
            "use_rope": self.use_rope,
            "tie_weights": self.tie_weights,
            "dropout": self.dropout,
            "quantized_int8": quantize_int8,
            "window_size": self.window_size,
            "global_attn_every": self.global_attn_every,
            "global_layers": self.global_layers,
            "sink_tokens": self.sink_tokens,
            "rope_base": self.rope_base,
        }
        save_dict["__config__"] = np.array(json.dumps(config))

        if tokenizer is not None:
            if hasattr(tokenizer, "to_dict"):
                save_dict["__tokenizer_meta__"] = np.array(json.dumps(tokenizer.to_dict()))
            if hasattr(tokenizer, "chars"):
                save_dict["__tokenizer_type__"] = np.array("character")
                save_dict["__chars__"] = np.array(tokenizer.chars)
            elif hasattr(tokenizer, "merges"):
                save_dict["__tokenizer_type__"] = np.array("bpe")
                save_dict["__bpe_vocab__"] = np.array(json.dumps({str(k): v for k, v in tokenizer.vocab.items()}))
                save_dict["__bpe_merges__"] = np.array(json.dumps([f"{p[0]},{p[1]}:{nid}" for p, nid in tokenizer.merges.items()]))
                save_dict["__bpe_target_vocab_size__"] = np.array(tokenizer.target_vocab_size)

        np.savez_compressed(filepath, **save_dict)

    def load(self, filepath: str) -> None:
        """Loads weights from .npz file into this existing model instance."""
        data = np.load(filepath, allow_pickle=True)
        param_dict = {name: p for name, p, _ in self.get_all_params_and_grads()}
        for name, p in param_dict.items():
            alt_names = [name]
            if name.endswith(".W"):
                alt_names.append(name[:-2] + ".w")
            elif name.endswith(".w"):
                alt_names.append(name[:-2] + ".W")

            for cand_name in alt_names:
                qint8_key = f"param_{cand_name}_qint8"
                scale_key = f"param_{cand_name}_scale"
                direct_key = f"param_{cand_name}"

                if qint8_key in data.files:
                    if scale_key not in data.files:
                        raise ValueError(f"Corrupt checkpoint: missing scale array {scale_key} for {qint8_key}")
                    p[...] = dequantize_weights(data[qint8_key], data[scale_key])
                    break
                elif direct_key in data.files:
                    p[...] = data[direct_key]
                    break

    @classmethod
    def load_pretrained(cls, filepath: str):
        """
        Class method to load a self-contained pre-trained model bundle.
        Returns: (model, tokenizer) if tokenizer metadata was stored, else model.
        Supports both CharacterTokenizer and BPETokenizer.
        """
        data = np.load(filepath, allow_pickle=True)
        if "__config__" in data.files:
            config = json.loads(str(data["__config__"]))
        elif "config_vocab_size" in data.files:
            config = {
                "vocab_size": int(data["config_vocab_size"]),
                "d_model": int(data["config_d_model"]),
                "n_head": int(data.get("config_n_heads", data.get("config_n_head", 2))),
                "n_kv_heads": int(data.get("config_n_kv_heads", data.get("config_n_kv_head", 2))) if ("config_n_kv_heads" in data.files or "config_n_kv_head" in data.files) else None,
                "n_layer": int(data.get("config_n_layers", data.get("config_n_layer", 2))),
                "block_size": int(data.get("config_max_seq_len", data.get("config_block_size", 64))),
                "quantized_int8": bool(data.get("config_quantized_int8", False)),
            }
        else:
            raise ValueError(f"File {filepath} is missing '__config__' metadata.")

        resolved_kv = config.get("n_kv_heads", config.get("n_kv_head", None))
        model = cls(
            vocab_size=config["vocab_size"],
            block_size=config["block_size"],
            n_layer=config["n_layer"],
            n_head=config["n_head"],
            n_kv_heads=resolved_kv,
            d_model=config["d_model"],
            d_ff=config.get("d_ff"),
            activation=config.get("activation", "relu"),
            norm_type=config.get("norm_type", "layernorm"),
            init_scale=config.get("init_scale", 0.02),
            use_rope=config.get("use_rope", False),
            tie_weights=config.get("tie_weights", False),
            dropout=config.get("dropout", 0.0),
            window_size=config.get("window_size", None),
            global_attn_every=config.get("global_attn_every", None),
            global_layers=config.get("global_layers", None),
            sink_tokens=config.get("sink_tokens", 0),
            rope_base=config.get("rope_base", 10000.0),
        )
        model.load(filepath)

        # 1. First priority: __tokenizer_meta__
        if "__tokenizer_meta__" in data.files:
            meta = json.loads(str(data["__tokenizer_meta__"]))
            tok_type = meta.get("type")
            if tok_type == "bpe":
                tokenizer = BPETokenizer.from_dict(meta)
                return ModelBundle(model, tokenizer)
            elif tok_type == "character":
                tokenizer = CharacterTokenizer.from_dict(meta)
                return ModelBundle(model, tokenizer)

        # 2. Second priority: __tokenizer_type__
        if "__tokenizer_type__" in data.files:
            tok_type = str(data["__tokenizer_type__"])
            if tok_type == "bpe":
                bpe_dict = {
                    "type": "bpe",
                    "vocab": json.loads(str(data["__bpe_vocab__"])),
                    "merges": json.loads(str(data["__bpe_merges__"])),
                    "target_vocab_size": int(data["__bpe_target_vocab_size__"]),
                }
                tokenizer = BPETokenizer.from_dict(bpe_dict)
                return ModelBundle(model, tokenizer)
            elif tok_type == "character" and "__chars__" in data.files:
                chars = list(data["__chars__"])
                tokenizer = CharacterTokenizer(chars=chars)
                return ModelBundle(model, tokenizer)

        # 3. Third priority: legacy __chars__
        if "__chars__" in data.files:
            chars = list(data["__chars__"])
            tokenizer = CharacterTokenizer(chars=chars)
            return ModelBundle(model, tokenizer)

        return model

    # -------------------------------------------------------------
    # Fast Inference with Pre-allocated KV-Cache (v0.3.0 Feature)
    # -------------------------------------------------------------
    def generate_with_cache(
        self,
        tokenizer: Any,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = None,
        stream: bool = False,
        eos_token_id: Optional[int] = None,
        include_prompt: bool = True,
        prefill_chunk_size: int = 128,
    ) -> Union[str, Iterator[str]]:
        """
        Generates text autoregressively using pre-allocated Key-Value Cache.
        Supports hybrid Global + Sliding Window (+ Attention Sinks) KV caches and
        chunked prompt prefill for memory-efficient long-context generation (4k-8k+ tokens).
        Supports real-time generator token streaming (stream=True).
        """
        if seed is not None:
            np.random.seed(seed)

        if prompt is None:
            raise ValueError("Prompt must not be None.")

        if isinstance(prefill_chunk_size, bool) or int(prefill_chunk_size) <= 0:
            raise ValueError(f"prefill_chunk_size must be a positive integer, got {prefill_chunk_size!r}")
        prefill_chunk_size = int(prefill_chunk_size)

        encoded = tokenizer.encode(prompt)
        idx = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
        if len(idx) == 0:
            raise ValueError("Prompt must contain at least one valid token.")

        # Resolve EOS token ID
        if eos_token_id is None:
            if hasattr(tokenizer, "special_tokens") and isinstance(tokenizer.special_tokens, dict) and "<|endoftext|>" in tokenizer.special_tokens:
                eos_token_id = tokenizer.special_tokens["<|endoftext|>"]
            elif hasattr(tokenizer, "vocab") and isinstance(tokenizer.vocab, dict) and "<|endoftext|>" in tokenizer.vocab:
                eos_token_id = tokenizer.vocab["<|endoftext|>"]

        context = idx[-self.block_size:]
        if hasattr(self, "vocab_size") and self.vocab_size is not None:
            context = [min(max(0, int(t)), self.vocab_size - 1) for t in context]
        prompt_len = len(context)
        max_len = max(self.block_size, prompt_len + max_new_tokens)

        # Pre-allocate per-layer KV caches (KVCache for global layers, RingBufferKVCache for SWA layers)
        cache_dtype = np.float32 if (self.window_size is not None or max_len > 1024) else np.float64
        kv_caches = self.init_kv_cache(batch_size=1, max_seq_len=max_len, dtype=cache_dtype)

        def _prefill_chunked(token_seq, caches):
            last_logits = None
            n_tok = len(token_seq)
            for s in range(0, n_tok, prefill_chunk_size):
                e = min(s + prefill_chunk_size, n_tok)
                x_chunk = np.array([token_seq[s:e]], dtype=np.int64)
                logits_chunk, caches = self.forward(x_chunk, past_kvs=caches, use_cache=True)
                last_logits = logits_chunk[0, -1, :]
            return last_logits, caches

        if stream:
            def _stream_cache_gen():
                if max_new_tokens <= 0:
                    return

                # 1. Chunked prompt prefill into pre-allocated KV caches
                last_logits, past_kvs = _prefill_chunked(context, kv_caches)
                next_tok = sample_token(
                    last_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    token_history=idx,
                )
                if eos_token_id is not None and next_tok == eos_token_id:
                    return
                piece = tokenizer.decode([next_tok])
                idx.append(next_tok)
                yield piece

                # 2. Incremental single-token decoding loop
                for _ in range(max_new_tokens - 1):
                    curr_token_id = min(max(0, int(next_tok)), self.vocab_size - 1) if hasattr(self, "vocab_size") and self.vocab_size is not None else int(next_tok)
                    curr_x = np.array([[curr_token_id]], dtype=np.int64)

                    if self.window_size is None and past_kvs[0].current_len >= self.block_size:
                        ctx = idx[-self.block_size:]
                        if hasattr(self, "vocab_size") and self.vocab_size is not None:
                            ctx = [min(max(0, int(t)), self.vocab_size - 1) for t in ctx]
                        for cache in past_kvs:
                            cache.reset()
                        last_logits, past_kvs = _prefill_chunked(ctx, past_kvs)
                    else:
                        logits, past_kvs = self.forward(curr_x, past_kvs=past_kvs, use_cache=True)
                        last_logits = logits[0, -1, :]

                    next_tok = sample_token(
                        last_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        token_history=idx,
                    )
                    if eos_token_id is not None and next_tok == eos_token_id:
                        break
                    piece = tokenizer.decode([next_tok])
                    idx.append(next_tok)
                    yield piece

            return _stream_cache_gen()

        # Non-streaming execution
        gen_tokens = []
        if max_new_tokens > 0:
            last_logits, kv_caches = _prefill_chunked(context, kv_caches)
            next_tok = sample_token(
                last_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                token_history=idx,
            )
            if eos_token_id is None or next_tok != eos_token_id:
                gen_tokens.append(next_tok)
                idx.append(next_tok)

                for _ in range(max_new_tokens - 1):
                    curr_token_id = min(max(0, int(next_tok)), self.vocab_size - 1) if hasattr(self, "vocab_size") and self.vocab_size is not None else int(next_tok)
                    curr_x = np.array([[curr_token_id]], dtype=np.int64)

                    if self.window_size is None and kv_caches[0].current_len >= self.block_size:
                        ctx = idx[-self.block_size:]
                        if hasattr(self, "vocab_size") and self.vocab_size is not None:
                            ctx = [min(max(0, int(t)), self.vocab_size - 1) for t in ctx]
                        for cache in kv_caches:
                            cache.reset()
                        last_logits, kv_caches = _prefill_chunked(ctx, kv_caches)
                    else:
                        logits, kv_caches = self.forward(curr_x, past_kvs=kv_caches, use_cache=True)
                        last_logits = logits[0, -1, :]

                    next_tok = sample_token(
                        last_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        token_history=idx,
                    )
                    if eos_token_id is not None and next_tok == eos_token_id:
                        break
                    gen_tokens.append(next_tok)
                    idx.append(next_tok)

        if include_prompt:
            return tokenizer.decode(idx)
        return tokenizer.decode(gen_tokens)

    def generate(
        self,
        *args,
        tokenizer: Any = None,
        prompt: Optional[str] = None,
        max_new_tokens: int = 50,
        temperature: float = 0.8,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        stream: bool = False,
        eos_token_id: Optional[int] = None,
        use_cache: bool = False,
        seed: Optional[int] = None,
        **kwargs,
    ) -> Union[str, Iterator[str]]:
        """Convenience method wrapping sampler.generate with full parameter forwarding."""
        # Argument resolution
        positional_prompt = False
        if len(args) >= 2:
            tokenizer = args[0]
            prompt = args[1]
            positional_prompt = True
        elif len(args) == 1:
            if isinstance(args[0], str):
                prompt = args[0]
                positional_prompt = True
            else:
                tokenizer = args[0]

        if prompt is None:
            prompt = kwargs.pop("prompt", None)
        if tokenizer is None:
            tokenizer = kwargs.pop("tokenizer", getattr(self, "tokenizer", None))

        if prompt is None:
            raise ValueError("Prompt must not be None.")

        # Fallback tokenizer for standalone model calls (e.g. model.generate("Hello"))
        if tokenizer is None:
            class _FallbackTokenizer:
                def __init__(self, vocab_size: int):
                    self.vocab_size = vocab_size
                    self.chars = [chr(ord('a') + (i % 26)) for i in range(vocab_size)]

                def encode(self, text: str) -> np.ndarray:
                    if not text:
                        return np.array([], dtype=np.int64)
                    return np.array([ord(c) % self.vocab_size for c in text], dtype=np.int64)

                def decode(self, indices) -> str:
                    if isinstance(indices, (int, np.integer)):
                        indices = [int(indices)]
                    elif isinstance(indices, (list, tuple)):
                        indices = list(indices)
                    elif isinstance(indices, np.ndarray):
                        indices = indices.flatten().tolist()
                    return "".join(self.chars[int(i) % self.vocab_size] for i in indices)

            tokenizer = _FallbackTokenizer(self.vocab_size)

        if "include_prompt" in kwargs:
            include_prompt = kwargs.pop("include_prompt")
        else:
            include_prompt = not positional_prompt

        return generate(
            model=self,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            use_cache=use_cache,
            stream=stream,
            eos_token_id=eos_token_id,
            include_prompt=include_prompt,
            **kwargs,
        )
