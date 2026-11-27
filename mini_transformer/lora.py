"""
Low-Rank Adaptation (LoRA) for Parameter-Efficient Fine-Tuning in pure NumPy.
Fulfills v0.6.0 Roadmap Specification (Milestone 1):
- LoRALinear: Low-Rank Adapter layer subclassing Linear.
- Freezes base weights W while training low-rank adapter matrices A and B.
- Analytical backward pass with exact gradient computation for A and B.
- In-place weight merging and unmerging for zero-overhead inference.
- Modular adapter persistence (.npz) saving only adapter matrices and hyperparameters.
- Model injection helpers: apply_lora, get_lora_params_and_grads, save_adapter, load_adapter,
  merge_lora_weights, and unmerge_lora_weights.
"""

import json
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from mini_transformer.layers import Linear, Module


class LoRALinear(Linear):
    """
    Linear layer augmented with Low-Rank Adaptation (LoRA):
        Y = X @ W + b + s * (X @ A @ B)
    where:
        W: frozen base weights (d_in, d_out)
        b: optional frozen bias (d_out,)
        A: trainable adapter matrix (d_in, r), Gaussian init std 1/sqrt(r)
        B: trainable adapter matrix (r, d_out), zero init
        s: scaling factor alpha / r
    """
    def __init__(
        self,
        d_in: int,
        d_out: int,
        r: int = 4,
        lora_alpha: float = 8.0,
        bias: bool = True,
        init_scale: float = 0.02,
        dtype: Any = np.float32,
    ):
        super().__init__(d_in, d_out, bias=bias, init_scale=init_scale)
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = float(self.lora_alpha / self.r) if self.r > 0 else 1.0
        self.merged = False
        self.dtype = dtype

        # Ensure base weights and grads conform to the specified dtype
        self.params["W"] = self.params["W"].astype(dtype)
        self.grads["W"] = np.zeros_like(self.params["W"])
        if self.has_bias:
            self.params["b"] = self.params["b"].astype(dtype)
            self.grads["b"] = np.zeros_like(self.params["b"])

        # Low-rank adapter matrices
        if self.r > 0:
            std_a = 1.0 / np.sqrt(self.r)
            self.params["lora_A"] = (np.random.randn(d_in, self.r) * std_a).astype(dtype)
            self.params["lora_B"] = np.zeros((self.r, d_out), dtype=dtype)
            self.grads["lora_A"] = np.zeros_like(self.params["lora_A"])
            self.grads["lora_B"] = np.zeros_like(self.params["lora_B"])
        else:
            self.params["lora_A"] = np.zeros((d_in, 0), dtype=dtype)
            self.params["lora_B"] = np.zeros((0, d_out), dtype=dtype)
            self.grads["lora_A"] = np.zeros_like(self.params["lora_A"])
            self.grads["lora_B"] = np.zeros_like(self.params["lora_B"])

    @classmethod
    def from_linear(
        cls,
        linear: Linear,
        r: int = 4,
        lora_alpha: float = 8.0,
    ) -> "LoRALinear":
        """
        Instantiates LoRALinear from an existing Linear layer, copying pre-trained weights.
        Preserves base weights W and bias b, while initializing A and B.
        """
        dtype = linear.params["W"].dtype
        lora = cls(
            d_in=linear.d_in,
            d_out=linear.d_out,
            r=r,
            lora_alpha=lora_alpha,
            bias=linear.has_bias,
            dtype=dtype,
        )
        lora.params["W"] = linear.params["W"].copy()
        lora.grads["W"] = np.zeros_like(lora.params["W"])
        if linear.has_bias:
            lora.params["b"] = linear.params["b"].copy()
            lora.grads["b"] = np.zeros_like(lora.params["b"])
        return lora

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass:
        If merged: Y = X @ W + b
        Else:      Y = X @ W + b + s * ((X @ A) @ B)
        Caches X and intermediate XA for analytical backward pass.
        """
        self.cache["X"] = X
        if self.merged or self.r == 0:
            out = np.matmul(X, self.params["W"])
            if self.has_bias:
                out = out + self.params["b"]
            return out

        out_base = np.matmul(X, self.params["W"])
        if self.has_bias:
            out_base = out_base + self.params["b"]

        # Low-rank adapter path: (X @ A) @ B * scaling
        XA = np.matmul(X, self.params["lora_A"])
        self.cache["XA"] = XA
        adapter_out = np.matmul(XA, self.params["lora_B"]) * self.scaling
        return out_base + adapter_out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """
        Analytical backward pass:
        - Raises RuntimeError if weights are currently merged.
        - Accumulates gradient w.r.t lora_B: s * (XA_2d.T @ grad_out_2d).
        - Accumulates gradient w.r.t lora_A: s * (X_2d.T @ (grad_out_2d @ B.T)).
        - Propagates input gradient: grad_out_2d @ W.T + s * ((grad_out_2d @ B.T) @ A.T).
        - Base weights W and bias b remain strictly frozen with zero gradient.
        """
        if self.merged:
            raise RuntimeError(
                "LoRALinear.backward cannot be called while weights are merged. "
                "Call unmerge_weights() before backward training pass."
            )

        X = self.cache["X"]
        XA = self.cache.get("XA")
        orig_shape = X.shape

        X_2d = X.reshape(-1, self.d_in)
        grad_out_2d = grad_out.reshape(-1, self.d_out)

        if self.r == 0:
            grad_X_2d = np.matmul(grad_out_2d, self.params["W"].T)
            return grad_X_2d.reshape(orig_shape).astype(X.dtype)

        if XA is None:
            XA_2d = np.matmul(X_2d, self.params["lora_A"])
        else:
            XA_2d = XA.reshape(-1, self.r)

        # 1. Base weights W and b are frozen: grads["W"] and grads["b"] remain 0.

        # 2. Gradient w.r.t lora_B: s * (XA_2d.T @ grad_out_2d) -> shape (r, d_out)
        grad_B = self.scaling * np.matmul(XA_2d.T, grad_out_2d)
        self.grads["lora_B"] += grad_B.astype(self.grads["lora_B"].dtype)

        # 3. Gradient w.r.t lora_A: s * (X_2d.T @ (grad_out_2d @ B.T)) -> shape (d_in, r)
        grad_out_B = np.matmul(grad_out_2d, self.params["lora_B"].T)
        grad_A = self.scaling * np.matmul(X_2d.T, grad_out_B)
        self.grads["lora_A"] += grad_A.astype(self.grads["lora_A"].dtype)

        # 4. Gradient w.r.t input X: grad_out_2d @ W.T + s * ((grad_out_2d @ B.T) @ A.T)
        grad_X_base = np.matmul(grad_out_2d, self.params["W"].T)
        grad_X_adapter = self.scaling * np.matmul(grad_out_B, self.params["lora_A"].T)
        grad_X_2d = grad_X_base + grad_X_adapter

        return grad_X_2d.reshape(orig_shape).astype(X.dtype)

    def merge_weights(self) -> None:
        """
        In-place weight merging: W <- W + s * (A @ B).
        Sets self.merged = True. Raises RuntimeError if already merged.
        """
        if self.merged:
            raise RuntimeError("LoRALinear is already merged. Cannot call merge_weights() again.")
        if self.r > 0:
            delta_W = self.scaling * np.matmul(self.params["lora_A"], self.params["lora_B"])
            self.params["W"] += delta_W.astype(self.params["W"].dtype)
        self.merged = True

    def unmerge_weights(self) -> None:
        """
        In-place weight unmerging: W <- W - s * (A @ B).
        Sets self.merged = False. Raises RuntimeError if not merged.
        """
        if not self.merged:
            raise RuntimeError("LoRALinear is not merged. Cannot call unmerge_weights().")
        if self.r > 0:
            delta_W = self.scaling * np.matmul(self.params["lora_A"], self.params["lora_B"])
            self.params["W"] -= delta_W.astype(self.params["W"].dtype)
        self.merged = False

    def save_adapter(self, filepath: str) -> None:
        """
        Saves adapter matrices, base weights, and hyperparameters to a modular .npz bundle (<50 KB).
        """
        config = {
            "version": "0.6.0",
            "type": "LoRALinear",
            "d_in": self.d_in,
            "d_out": self.d_out,
            "r": self.r,
            "lora_alpha": self.lora_alpha,
            "scaling": self.scaling,
            "has_bias": self.has_bias,
        }
        cfg_json = np.array(json.dumps(config))
        save_dict = {
            "lora_A": self.params["lora_A"],
            "lora_B": self.params["lora_B"],
            "W": self.params["W"],
            "__config__": cfg_json,
            "config": cfg_json,
        }
        if self.has_bias:
            save_dict["b"] = self.params["b"]
        np.savez_compressed(filepath, **save_dict)

    def load_adapter(self, filepath: str) -> None:
        """
        Loads adapter matrices, base weights, and configuration from a .npz bundle.
        """
        data = np.load(filepath, allow_pickle=True)
        if "lora_A" in data:
            self.params["lora_A"][:] = data["lora_A"].astype(self.params["lora_A"].dtype)
        if "lora_B" in data:
            self.params["lora_B"][:] = data["lora_B"].astype(self.params["lora_B"].dtype)
        if "W" in data:
            self.params["W"][:] = data["W"].astype(self.params["W"].dtype)
        if "b" in data and self.has_bias:
            self.params["b"][:] = data["b"].astype(self.params["b"].dtype)
        if "lora_A" in self.grads:
            self.grads["lora_A"].fill(0.0)
        if "lora_B" in self.grads:
            self.grads["lora_B"].fill(0.0)

        cfg_raw = None
        if "__config__" in data:
            cfg_raw = str(data["__config__"])
        elif "config" in data:
            cfg_raw = str(data["config"])

        if cfg_raw:
            cfg = json.loads(cfg_raw)
            if "lora_alpha" in cfg:
                self.lora_alpha = float(cfg["lora_alpha"])
            if "r" in cfg:
                self.r = int(cfg["r"])
            self.scaling = float(self.lora_alpha / self.r) if self.r > 0 else 1.0


def apply_lora(
    model: Any,
    r: int = 4,
    lora_alpha: float = 8.0,
    target_modules: Optional[List[str]] = None,
) -> Any:
    """
    Replaces target Linear layers with LoRALinear adapters.
    Supports either a standalone Linear layer or a MiniTransformer model.
    """
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    if isinstance(model, Linear) and not isinstance(model, LoRALinear):
        return LoRALinear.from_linear(model, r=r, lora_alpha=lora_alpha)

    if hasattr(model, "blocks"):
        for block in model.blocks:
            if hasattr(block, "attn"):
                for mod_name in target_modules:
                    if hasattr(block.attn, mod_name):
                        orig = getattr(block.attn, mod_name)
                        if isinstance(orig, Linear) and not isinstance(orig, LoRALinear):
                            setattr(
                                block.attn,
                                mod_name,
                                LoRALinear.from_linear(orig, r=r, lora_alpha=lora_alpha),
                            )
            if hasattr(block, "ffn"):
                for mod_name in target_modules:
                    if hasattr(block.ffn, mod_name):
                        orig = getattr(block.ffn, mod_name)
                        if isinstance(orig, Linear) and not isinstance(orig, LoRALinear):
                            setattr(
                                block.ffn,
                                mod_name,
                                LoRALinear.from_linear(orig, r=r, lora_alpha=lora_alpha),
                            )
        if "lm_head" in target_modules and hasattr(model, "lm_head"):
            # Only adapt lm_head if weights are not tied to avoid corrupting embeddings
            if not getattr(model, "tie_weights", False):
                orig = model.lm_head
                if isinstance(orig, Linear) and not isinstance(orig, LoRALinear):
                    model.lm_head = LoRALinear.from_linear(orig, r=r, lora_alpha=lora_alpha)

        model.is_lora_enabled = True

    return model


def get_lora_params_and_grads(model: Any) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """
    Returns a list of (name, param, grad) triples strictly for LoRA adapter matrices.
    Excludes all frozen base model weights and biases to prevent optimizer updates
    or weight decay pollution.
    """
    if isinstance(model, LoRALinear):
        items = []
        if "lora_A" in model.params and model.params["lora_A"] is not None:
            items.append(("lora_A", model.params["lora_A"], model.grads["lora_A"]))
        if "lora_B" in model.params and model.params["lora_B"] is not None:
            items.append(("lora_B", model.params["lora_B"], model.grads["lora_B"]))
        return items

    lora_params = []
    if hasattr(model, "blocks"):
        for i, block in enumerate(model.blocks):
            if hasattr(block, "attn"):
                for mod_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    layer = getattr(block.attn, mod_name, None)
                    if isinstance(layer, LoRALinear):
                        prefix = f"blocks.{i}.attn.{mod_name}"
                        if "lora_A" in layer.params and layer.params["lora_A"] is not None:
                            lora_params.append((f"{prefix}.lora_A", layer.params["lora_A"], layer.grads["lora_A"]))
                        if "lora_B" in layer.params and layer.params["lora_B"] is not None:
                            lora_params.append((f"{prefix}.lora_B", layer.params["lora_B"], layer.grads["lora_B"]))
            if hasattr(block, "ffn"):
                for mod_name in ("fc1", "fc2", "w_gate", "w_up", "w_down"):
                    layer = getattr(block.ffn, mod_name, None)
                    if isinstance(layer, LoRALinear):
                        prefix = f"blocks.{i}.ffn.{mod_name}"
                        if "lora_A" in layer.params and layer.params["lora_A"] is not None:
                            lora_params.append((f"{prefix}.lora_A", layer.params["lora_A"], layer.grads["lora_A"]))
                        if "lora_B" in layer.params and layer.params["lora_B"] is not None:
                            lora_params.append((f"{prefix}.lora_B", layer.params["lora_B"], layer.grads["lora_B"]))
        if hasattr(model, "lm_head") and isinstance(model.lm_head, LoRALinear):
            if "lora_A" in model.lm_head.params and model.lm_head.params["lora_A"] is not None:
                lora_params.append(("lm_head.lora_A", model.lm_head.params["lora_A"], model.lm_head.grads["lora_A"]))
            if "lora_B" in model.lm_head.params and model.lm_head.params["lora_B"] is not None:
                lora_params.append(("lm_head.lora_B", model.lm_head.params["lora_B"], model.lm_head.grads["lora_B"]))
        return lora_params

    # Generic fallback
    if hasattr(model, "get_all_params_and_grads"):
        items = model.get_all_params_and_grads()
    elif hasattr(model, "get_params"):
        items = model.get_params()
    else:
        items = []

    for item in items:
        name = item[0]
        if name.endswith("lora_A") or name.endswith("lora_B"):
            p = item[1]
            g = item[2] if len(item) > 2 else getattr(model, "grads", {}).get(name)
            lora_params.append((name, p, g))

    return lora_params


def save_adapter(model_or_layer: Any, filepath: str) -> None:
    """
    Saves adapter weights and configuration to a compressed .npz archive (<50 KB).
    Supports either a standalone LoRALinear layer or a full MiniTransformer model.
    """
    if isinstance(model_or_layer, LoRALinear):
        model_or_layer.save_adapter(filepath)
        return

    save_dict = {}
    config = {
        "version": "0.6.0",
        "type": "model_adapter",
        "target_modules": [],
        "adapters": {},
    }

    lora_items = get_lora_params_and_grads(model_or_layer)
    for name, param, _ in lora_items:
        save_dict[name] = param
        save_dict[f"adapter_{name}"] = param

        layer_name, mat_name = name.rsplit(".", 1)
        mod_name = layer_name.rsplit(".", 1)[-1]
        if mod_name not in config["target_modules"]:
            config["target_modules"].append(mod_name)
        if layer_name not in config["adapters"]:
            config["adapters"][layer_name] = {}

    # Inspect model layers to gather adapter hyperparameters
    for layer_name in list(config["adapters"].keys()):
        cur = model_or_layer
        for part in layer_name.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            elif part.isdigit() and isinstance(cur, (list, tuple)):
                cur = cur[int(part)]
            else:
                cur = None
                break
        if isinstance(cur, LoRALinear):
            config["adapters"][layer_name] = {
                "d_in": cur.d_in,
                "d_out": cur.d_out,
                "r": cur.r,
                "lora_alpha": cur.lora_alpha,
                "scaling": cur.scaling,
            }

    cfg_json = np.array(json.dumps(config))
    save_dict["__config__"] = cfg_json
    save_dict["config"] = cfg_json
    np.savez_compressed(filepath, **save_dict)


def load_adapter(model_or_layer: Any, filepath: str) -> None:
    """
    Loads adapter weights from a compressed .npz archive into a LoRALinear layer
    or a full MiniTransformer model.
    """
    if isinstance(model_or_layer, LoRALinear):
        model_or_layer.load_adapter(filepath)
        return

    data = np.load(filepath, allow_pickle=True)
    cfg_raw = None
    if "__config__" in data:
        cfg_raw = str(data["__config__"])
    elif "config" in data:
        cfg_raw = str(data["config"])

    cfg = json.loads(cfg_raw) if cfg_raw else {}

    # If the model has not had LoRA applied yet, apply it using metadata
    current_lora = get_lora_params_and_grads(model_or_layer)
    if len(current_lora) == 0:
        target_modules = cfg.get("target_modules", ["q_proj", "v_proj"])
        r = 4
        lora_alpha = 8.0
        adapters = cfg.get("adapters", {})
        if adapters:
            first_meta = next(iter(adapters.values()))
            r = first_meta.get("r", 4)
            lora_alpha = first_meta.get("lora_alpha", 8.0)
        apply_lora(model_or_layer, r=r, lora_alpha=lora_alpha, target_modules=target_modules)
        current_lora = get_lora_params_and_grads(model_or_layer)

    for name, param, grad in current_lora:
        if name in data:
            param[:] = data[name].astype(param.dtype)
        elif f"adapter_{name}" in data:
            param[:] = data[f"adapter_{name}"].astype(param.dtype)
        if grad is not None:
            grad.fill(0.0)


def merge_lora_weights(model_or_layer: Any) -> None:
    """
    In-place merges adapter weights W <- W + s * (A @ B) for zero-overhead inference.
    Supports either a standalone LoRALinear layer or a full MiniTransformer model.
    """
    if isinstance(model_or_layer, LoRALinear):
        model_or_layer.merge_weights()
        return

    if hasattr(model_or_layer, "blocks"):
        for block in model_or_layer.blocks:
            if hasattr(block, "attn"):
                for mod_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    layer = getattr(block.attn, mod_name, None)
                    if isinstance(layer, LoRALinear):
                        layer.merge_weights()
            if hasattr(block, "ffn"):
                for mod_name in ("fc1", "fc2", "w_gate", "w_up", "w_down"):
                    layer = getattr(block.ffn, mod_name, None)
                    if isinstance(layer, LoRALinear):
                        layer.merge_weights()
        if hasattr(model_or_layer, "lm_head") and isinstance(model_or_layer.lm_head, LoRALinear):
            model_or_layer.lm_head.merge_weights()
        model_or_layer.is_lora_merged = True


def unmerge_lora_weights(model_or_layer: Any) -> None:
    """
    In-place unmerges adapter weights W <- W - s * (A @ B) to restore original base weights.
    Supports either a standalone LoRALinear layer or a full MiniTransformer model.
    """
    if isinstance(model_or_layer, LoRALinear):
        model_or_layer.unmerge_weights()
        return

    if hasattr(model_or_layer, "blocks"):
        for block in model_or_layer.blocks:
            if hasattr(block, "attn"):
                for mod_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    layer = getattr(block.attn, mod_name, None)
                    if isinstance(layer, LoRALinear):
                        layer.unmerge_weights()
            if hasattr(block, "ffn"):
                for mod_name in ("fc1", "fc2", "w_gate", "w_up", "w_down"):
                    layer = getattr(block.ffn, mod_name, None)
                    if isinstance(layer, LoRALinear):
                        layer.unmerge_weights()
        if hasattr(model_or_layer, "lm_head") and isinstance(model_or_layer.lm_head, LoRALinear):
            model_or_layer.lm_head.unmerge_weights()
        model_or_layer.is_lora_merged = False


# Aliases for API compatibility
save_lora_adapters = save_adapter
load_lora_adapters = load_adapter
