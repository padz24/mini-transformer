"""
Weight-Decomposed Low-Rank Adaptation (DoRA) in pure NumPy.
Fulfills v0.8.0 Roadmap Specification (Bagian 2: Pelatihan, Adaptasi & Penyelarasan Lanjutan).

Reference:
    Liu et al., "DoRA: Weight-Decomposed Low-Rank Adaptation" (ICML 2024).
    Decomposes pre-trained weights into directional component V and magnitude component m:
        W = m * (V / ||V||_c)
    where:
        V = W_0 + (alpha / r) * (A @ B)
        m = ||W_0||_c (column-wise norm)
    Analytical backward pass computes exact gradients w.r.t m, A, B, and X.
"""

import json
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from mini_transformer.layers import Linear, Module


class DoRALinear(Linear):
    """
    Linear layer augmented with Weight-Decomposed Low-Rank Adaptation (DoRA).
    
    Attributes:
        d_in: Input dimensionality.
        d_out: Output dimensionality.
        r: Low-rank dimension.
        lora_alpha: Scaling hyperparameter.
        scaling: alpha / r.
        params["W"]: Frozen base weight matrix W_0 (d_in, d_out).
        params["dora_m"]: Trainable magnitude vector (d_out,).
        params["lora_A"]: Trainable low-rank adapter A (d_in, r).
        params["lora_B"]: Trainable low-rank adapter B (r, d_out).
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
        eps: float = 1e-12,
    ):
        super().__init__(d_in, d_out, bias=bias, init_scale=init_scale)
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = float(self.lora_alpha / self.r) if self.r > 0 else 1.0
        self.merged = False
        self.dtype = dtype
        self.eps = float(eps)

        # Ensure base weights and grads conform to dtype
        self.params["W"] = self.params["W"].astype(dtype)
        self.grads["W"] = np.zeros_like(self.params["W"])
        if self.has_bias:
            self.params["b"] = self.params["b"].astype(dtype)
            self.grads["b"] = np.zeros_like(self.params["b"])

        # Preserved copy of original base weights for unmerge
        self.base_W = self.params["W"].copy()

        # Compute initial column-wise norm: ||W_0||_c of shape (d_out,)
        init_norm = np.linalg.norm(self.params["W"], axis=0)
        init_norm = np.where(init_norm == 0.0, 1.0, init_norm).astype(dtype)

        # Trainable magnitude parameter: m
        self.params["dora_m"] = init_norm.copy()
        self.grads["dora_m"] = np.zeros_like(self.params["dora_m"])

        # Trainable low-rank adapter matrices: A and B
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
        eps: float = 1e-12,
    ) -> "DoRALinear":
        """Instantiates DoRALinear from an existing Linear layer, copying pre-trained weights."""
        dtype = linear.params["W"].dtype
        dora = cls(
            d_in=linear.d_in,
            d_out=linear.d_out,
            r=r,
            lora_alpha=lora_alpha,
            bias=linear.has_bias,
            dtype=dtype,
            eps=eps,
        )
        dora.params["W"] = linear.params["W"].copy()
        dora.base_W = linear.params["W"].copy()
        dora.grads["W"] = np.zeros_like(dora.params["W"])
        if linear.has_bias:
            dora.params["b"] = linear.params["b"].copy()
            dora.grads["b"] = np.zeros_like(dora.params["b"])

        # Recalculate magnitude norm from copied weights
        init_norm = np.linalg.norm(dora.params["W"], axis=0)
        init_norm = np.where(init_norm == 0.0, 1.0, init_norm).astype(dtype)
        dora.params["dora_m"] = init_norm.copy()
        dora.grads["dora_m"] = np.zeros_like(dora.params["dora_m"])
        return dora

    def _compute_decomposed_weight(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes effective weight matrix W = m * (V / ||V||_c).
        Returns:
            Tuple of (W, V, norm_V)
        """
        W_0 = self.base_W if self.merged else self.params["W"]
        if self.r > 0 and not self.merged:
            delta_W = np.matmul(self.params["lora_A"], self.params["lora_B"]) * self.scaling
            V = W_0 + delta_W
        else:
            V = W_0.copy()

        norm_V = np.linalg.norm(V, axis=0, keepdims=True)  # (1, d_out)
        norm_V = np.where(norm_V < self.eps, self.eps, norm_V)

        V_unit = V / norm_V  # (d_in, d_out)
        m = self.params["dora_m"][None, :]  # (1, d_out)
        W = V_unit * m  # (d_in, d_out)
        return W, V, norm_V

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass:
            Y = X @ W_eff + b
        where W_eff is computed from magnitude m and directional V.
        """
        self.cache["X"] = X
        if self.merged:
            out = np.matmul(X, self.params["W"])
            if self.has_bias:
                out = out + self.params["b"]
            return out

        W_eff, V, norm_V = self._compute_decomposed_weight()
        self.cache["W_eff"] = W_eff
        self.cache["V"] = V
        self.cache["norm_V"] = norm_V

        out = np.matmul(X, W_eff)
        if self.has_bias:
            out = out + self.params["b"]
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """
        Exact analytical backward pass for DoRA:
        Computes gradients w.r.t dora_m, lora_A, lora_B, and input X.
        Base weights params["W"] remain strictly frozen with zero gradient.
        """
        if self.merged:
            raise RuntimeError(
                "DoRALinear.backward cannot be called while weights are merged. "
                "Call unmerge_weights() before backward training pass."
            )

        X = self.cache["X"]
        W_eff = self.cache["W_eff"]
        V = self.cache["V"]
        norm_V = self.cache["norm_V"]  # (1, d_out)
        orig_shape = X.shape

        X_2d = X.reshape(-1, self.d_in)
        grad_out_2d = grad_out.reshape(-1, self.d_out)

        # 1. Gradient w.r.t effective weight W_eff: G = X_2d.T @ grad_out_2d
        G = np.matmul(X_2d.T, grad_out_2d)  # (d_in, d_out)

        # 2. Gradient w.r.t bias if present
        if self.has_bias:
            self.grads["b"] += np.sum(grad_out_2d, axis=0)

        # Base weights W_0 are frozen
        self.grads["W"] = np.zeros_like(self.params["W"])

        # 3. Unit directional matrix: V_unit = V / norm_V
        V_unit = V / norm_V  # (d_in, d_out)

        # 4. Gradient w.r.t magnitude vector m:
        # grad_m = sum_rows(G * V_unit)
        grad_m = np.sum(G * V_unit, axis=0)  # (d_out,)
        self.grads["dora_m"] += grad_m

        # 5. Gradient w.r.t directional matrix V:
        # grad_V = (m / norm_V) * [ G - V_unit * grad_m[None, :] ]
        m = self.params["dora_m"][None, :]  # (1, d_out)
        grad_m_2d = grad_m[None, :]  # (1, d_out)
        grad_V = (m / norm_V) * (G - V_unit * grad_m_2d)  # (d_in, d_out)

        # 6. Gradients w.r.t adapter matrices A and B:
        # delta_W = (alpha / r) * (A @ B) => grad_delta_W = grad_V
        if self.r > 0:
            # grad_A = scaling * (grad_V @ B.T)
            self.grads["lora_A"] += self.scaling * np.matmul(grad_V, self.params["lora_B"].T)
            # grad_B = scaling * (A.T @ grad_V)
            self.grads["lora_B"] += self.scaling * np.matmul(self.params["lora_A"].T, grad_V)

        # 7. Input gradient propagation: grad_X = grad_out @ W_eff.T
        grad_X_2d = np.matmul(grad_out_2d, W_eff.T)
        return grad_X_2d.reshape(orig_shape).astype(X.dtype)

    def merge_weights(self) -> None:
        """Folds adapter into base weight matrix params['W'] for zero-overhead inference."""
        if self.merged:
            return
        W_eff, _, _ = self._compute_decomposed_weight()
        self.params["W"] = W_eff.astype(self.dtype)
        self.merged = True

    def unmerge_weights(self) -> None:
        """Restores frozen base weights params['W'] to enable training."""
        if not self.merged:
            return
        self.params["W"] = self.base_W.copy().astype(self.dtype)
        self.merged = False


def apply_dora(
    model: Module,
    r: int = 4,
    lora_alpha: float = 8.0,
    target_modules: Optional[Union[List[str], Tuple[str, ...]]] = None,
) -> int:
    """
    Recursively replaces target Linear layers with DoRALinear adapters.
    Defaults to adapting attention projections (q_proj, k_proj, v_proj, out_proj).
    """
    if target_modules is None:
        target_modules = ["q_proj", "k_proj", "v_proj", "out_proj", "w_q", "w_k", "w_v", "w_o"]
    target_set = set(target_modules)
    adapted_count = 0

    def _replace_in_module(mod: Module) -> None:
        nonlocal adapted_count
        # Check submodules
        for attr_name in list(dir(mod)):
            if attr_name.startswith("_"):
                continue
            try:
                sub = getattr(mod, attr_name)
            except Exception:
                continue

            if isinstance(sub, Linear) and not isinstance(sub, DoRALinear):
                if attr_name in target_set or any(t in attr_name for t in target_set):
                    dora_layer = DoRALinear.from_linear(sub, r=r, lora_alpha=lora_alpha)
                    setattr(mod, attr_name, dora_layer)
                    adapted_count += 1
            elif isinstance(sub, Module):
                _replace_in_module(sub)

        # Check list of blocks if present
        if hasattr(mod, "blocks") and isinstance(mod.blocks, list):
            for block in mod.blocks:
                if isinstance(block, Module):
                    _replace_in_module(block)

    _replace_in_module(model)
    return adapted_count


def get_dora_params_and_grads(model: Module) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Retrieves all trainable DoRA parameters and their gradient arrays."""
    results = []
    visited = set()

    def _collect(mod: Module, prefix: str = ""):
        for attr_name in dir(mod):
            if attr_name.startswith("_"):
                continue
            try:
                sub = getattr(mod, attr_name)
            except Exception:
                continue

            if id(sub) in visited:
                continue

            name = f"{prefix}.{attr_name}" if prefix else attr_name

            if isinstance(sub, DoRALinear):
                visited.add(id(sub))
                results.append((f"{name}.dora_m", sub.params["dora_m"], sub.grads["dora_m"]))
                if sub.r > 0:
                    results.append((f"{name}.lora_A", sub.params["lora_A"], sub.grads["lora_A"]))
                    results.append((f"{name}.lora_B", sub.params["lora_B"], sub.grads["lora_B"]))
            elif isinstance(sub, Module):
                visited.add(id(sub))
                _collect(sub, name)

        if hasattr(mod, "blocks") and isinstance(mod.blocks, list):
            for i, blk in enumerate(mod.blocks):
                if isinstance(blk, Module) and id(blk) not in visited:
                    visited.add(id(blk))
                    _collect(blk, f"{prefix}.blocks.{i}" if prefix else f"blocks.{i}")

    _collect(model)
    return results


def merge_dora_weights(model: Module) -> None:
    """Recursively merges all DoRALinear layers in model."""
    for _, mod in _iter_all_modules(model):
        if isinstance(mod, DoRALinear):
            mod.merge_weights()


def unmerge_dora_weights(model: Module) -> None:
    """Recursively unmerges all DoRALinear layers in model."""
    for _, mod in _iter_all_modules(model):
        if isinstance(mod, DoRALinear):
            mod.unmerge_weights()


def save_dora_adapter(model: Module, filepath: str) -> None:
    """Saves DoRA adapter parameters and configuration into .npz archive."""
    dora_layers = [(name, mod) for name, mod in _iter_all_modules(model) if isinstance(mod, DoRALinear)]
    if not dora_layers:
        raise ValueError("No DoRALinear layers found in model to save.")

    save_dict: Dict[str, Any] = {}
    config_dict: Dict[str, Any] = {
        "adapter_type": "DoRA",
        "layers": {},
    }

    for name, layer in dora_layers:
        config_dict["layers"][name] = {
            "d_in": layer.d_in,
            "d_out": layer.d_out,
            "r": layer.r,
            "lora_alpha": layer.lora_alpha,
            "scaling": layer.scaling,
            "eps": layer.eps,
        }
        save_dict[f"{name}.dora_m"] = layer.params["dora_m"]
        if layer.r > 0:
            save_dict[f"{name}.lora_A"] = layer.params["lora_A"]
            save_dict[f"{name}.lora_B"] = layer.params["lora_B"]

    save_dict["__config__"] = np.array(json.dumps(config_dict))
    np.savez(filepath, **save_dict)


def load_dora_adapter(model: Module, filepath: str) -> None:
    """Loads DoRA adapter weights from .npz archive into model."""
    data = np.load(filepath, allow_pickle=True)
    for name, mod in _iter_all_modules(model):
        if isinstance(mod, DoRALinear):
            m_key = f"{name}.dora_m"
            a_key = f"{name}.lora_A"
            b_key = f"{name}.lora_B"
            if m_key in data:
                mod.params["dora_m"] = data[m_key].copy()
            if a_key in data:
                mod.params["lora_A"] = data[a_key].copy()
            if b_key in data:
                mod.params["lora_B"] = data[b_key].copy()


def _iter_all_modules(mod: Module, prefix: str = "") -> List[Tuple[str, Module]]:
    modules = []
    visited = set()

    def _walk(m: Module, p: str):
        for attr in dir(m):
            if attr.startswith("_"):
                continue
            try:
                sub = getattr(m, attr)
            except Exception:
                continue
            if isinstance(sub, Module) and id(sub) not in visited:
                visited.add(id(sub))
                sub_name = f"{p}.{attr}" if p else attr
                modules.append((sub_name, sub))
                _walk(sub, sub_name)

        if hasattr(m, "blocks") and isinstance(m.blocks, list):
            for i, blk in enumerate(m.blocks):
                if isinstance(blk, Module) and id(blk) not in visited:
                    visited.add(id(blk))
                    b_name = f"{p}.blocks.{i}" if p else f"blocks.{i}"
                    modules.append((b_name, blk))
                    _walk(blk, b_name)

    _walk(mod, prefix)
    return modules
