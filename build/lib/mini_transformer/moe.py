"""
Sparse Mixture-of-Experts (MoE) Architecture in pure NumPy.
Fulfills Milestone v1.0.0 (Production Gold Release) requirements:
- MoEGate: Top-2 gating router with softmax masking and noisy routing.
- AuxiliaryLoadBalancingLoss: Entropy and load-balancing penalty to prevent routing collapse.
- SparseMoE: Dynamically routes tokens to E=8 SwiGLU expert sub-networks with 25% active compute.
- Capacity Factor: Bounded expert capacity with residual overflow bypass.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from mini_transformer.layers import Linear, Module, SwiGLU


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def _softplus(x: np.ndarray) -> np.ndarray:
    """Numerically stable softplus: log(1 + exp(x))."""
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


class MoEConfig:
    """Configuration class for Sparse Mixture-of-Experts."""
    def __init__(
        self,
        d_model: int = 128,
        d_ff: Optional[int] = None,
        num_experts: int = 8,
        top_k: int = 2,
        capacity_factor: float = 1.25,
        aux_loss_weight: float = 0.01,
        noisy_gating: bool = True,
        noise_std: float = 0.05,
    ):
        self.d_model = d_model
        if d_ff is None:
            d_ff_calc = int(8 * d_model / 3)
            self.d_ff = ((d_ff_calc + 15) // 16) * 16
        else:
            self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.capacity_factor = capacity_factor
        self.aux_loss_weight = aux_loss_weight
        self.noisy_gating = noisy_gating
        self.noise_std = noise_std


class MoEGate(Module):
    """
    Top-K Router Gating Network for Mixture-of-Experts.
    Routes tokens to top_k experts using a linear projection and softmax.
    Computes auxiliary load-balancing loss to ensure uniform expert distribution.
    """
    def __init__(
        self,
        d_model: int,
        num_experts: int = 8,
        top_k: int = 2,
        aux_loss_weight: float = 0.01,
        noisy_gating: bool = True,
        noise_std: float = 0.05,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.aux_loss_weight = aux_loss_weight
        self.noisy_gating = noisy_gating
        self.noise_std = noise_std
        self.rng = np.random.RandomState(seed)

        # Router linear projection: (d_model, num_experts)
        scale = 1.0 / np.sqrt(d_model)
        self.params["W_g"] = self.rng.normal(0.0, scale, (d_model, num_experts)).astype(np.float32)
        self.grads["W_g"] = np.zeros_like(self.params["W_g"])

        # Cache for telemetry and backward pass
        self.last_aux_loss = 0.0
        self.last_entropy = 0.0
        self.last_expert_counts = np.zeros(num_experts, dtype=np.int64)

    def forward(
        self,
        X: np.ndarray,
        is_training: Optional[bool] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Forward pass for router gating.

        Args:
            X: Input tensor of shape (N, d_model) or (B, T, d_model).
            is_training: Whether in training mode (enables noisy routing).

        Returns:
            topk_weights: Normalized probabilities for chosen experts, shape (N, top_k).
            topk_indices: Indices of chosen experts, shape (N, top_k).
            router_probs: Full softmax distribution across all experts, shape (N, num_experts).
            aux_loss: Scalar auxiliary load-balancing loss.
        """
        if is_training is None:
            is_training = self.training

        orig_shape = X.shape
        if X.ndim == 3:
            N = orig_shape[0] * orig_shape[1]
            X_2d = X.reshape(N, self.d_model)
        else:
            N = orig_shape[0]
            X_2d = X

        # Raw router logits: (N, num_experts)
        logits = X_2d @ self.params["W_g"]

        # Add Gaussian noise during training for exploration
        if is_training and self.noisy_gating:
            noise = self.rng.normal(0.0, self.noise_std, size=logits.shape).astype(np.float32)
            noisy_logits = logits + noise
        else:
            noisy_logits = logits

        # Full softmax probability over all experts: (N, num_experts)
        router_probs = _softmax(noisy_logits, axis=-1)

        # Find Top-K experts per token
        # Using argpartition for high-efficiency top-k selection
        topk_indices_unsorted = np.argpartition(noisy_logits, -self.top_k, axis=-1)[:, -self.top_k:]
        # Sort top-k descending by logit value
        rows = np.arange(N)[:, None]
        topk_vals = noisy_logits[rows, topk_indices_unsorted]
        sort_order = np.argsort(-topk_vals, axis=-1)
        topk_indices = np.take_along_axis(topk_indices_unsorted, sort_order, axis=-1)
        topk_logits = np.take_along_axis(topk_vals, sort_order, axis=-1)

        # Softmax normalize ONLY over top-k to form routing weights (sum to 1.0)
        topk_weights = _softmax(topk_logits, axis=-1)

        # Compute Auxiliary Load-Balancing Loss:
        # L_aux = alpha * E * sum_{i=1}^E (f_i * P_i)
        # where f_i is fraction of tokens routed to expert i
        # P_i is mean router probability for expert i
        expert_mask = np.zeros((N, self.num_experts), dtype=np.float32)
        expert_mask[rows, topk_indices] = 1.0

        f = np.mean(expert_mask, axis=0)  # (num_experts,)
        P = np.mean(router_probs, axis=0)  # (num_experts,)
        aux_loss = float(self.aux_loss_weight * self.num_experts * np.sum(f * P))

        # Routing entropy: S = - sum P_i * log(P_i + eps)
        entropy = float(-np.sum(P * np.log(P + 1e-9)))

        # Cache values
        self.last_aux_loss = aux_loss
        self.last_entropy = entropy
        self.last_expert_counts = np.sum(expert_mask, axis=0).astype(np.int64)

        self.cache["X_2d"] = X_2d
        self.cache["noisy_logits"] = noisy_logits
        self.cache["router_probs"] = router_probs
        self.cache["topk_indices"] = topk_indices
        self.cache["topk_weights"] = topk_weights
        self.cache["expert_mask"] = expert_mask
        self.cache["f"] = f
        self.cache["P"] = P
        self.cache["N"] = N
        self.cache["orig_shape"] = orig_shape

        return topk_weights, topk_indices, router_probs, aux_loss

    def backward(
        self,
        grad_topk_weights: np.ndarray,
        grad_aux_loss: float = 1.0,
    ) -> np.ndarray:
        """
        Analytical backward pass for MoEGate router and auxiliary loss.

        Args:
            grad_topk_weights: Gradient from expert outputs, shape (N, top_k).
            grad_aux_loss: Scaling scalar for auxiliary loss backward.

        Returns:
            grad_X: Gradient with respect to input X, shape same as input.
        """
        X_2d = self.cache["X_2d"]
        topk_weights = self.cache["topk_weights"]
        topk_indices = self.cache["topk_indices"]
        router_probs = self.cache["router_probs"]
        f = self.cache["f"]
        N = self.cache["N"]
        orig_shape = self.cache["orig_shape"]

        # 1. Gradient from Top-K Softmax:
        # For softmax s: d_logits = s * (d_s - sum(d_s * s))
        sum_grad_s = np.sum(grad_topk_weights * topk_weights, axis=-1, keepdims=True)
        d_topk_logits = topk_weights * (grad_topk_weights - sum_grad_s)  # (N, top_k)

        # Scatter back to (N, num_experts)
        d_logits = np.zeros_like(router_probs)
        rows = np.arange(N)[:, None]
        d_logits[rows, topk_indices] += d_topk_logits

        # 2. Gradient from Auxiliary Load-Balancing Loss:
        # L_aux = alpha * E * sum_i (f_i * P_i)
        # d L_aux / d P_{t, i} = alpha * E / N * f_i
        if self.aux_loss_weight > 0.0:
            scale_aux = (self.aux_loss_weight * self.num_experts / N) * grad_aux_loss
            d_P = scale_aux * f[None, :]  # (N, num_experts)

            # Gradient of full softmax router_probs:
            # d_logits_aux = P * (d_P - sum(d_P * P))
            sum_dP_P = np.sum(d_P * router_probs, axis=-1, keepdims=True)
            d_logits_aux = router_probs * (d_P - sum_dP_P)
            d_logits += d_logits_aux

        # 3. Parameter gradients: W_g
        self.grads["W_g"] += X_2d.T @ d_logits

        # 4. Input gradient: grad_X
        grad_X_2d = d_logits @ self.params["W_g"].T

        if len(orig_shape) == 3:
            return grad_X_2d.reshape(orig_shape)
        return grad_X_2d


class SparseMoE(Module):
    """
    Sparse Mixture-of-Experts Module with SwiGLU Expert Sub-networks.
    Routes tokens dynamically to Top-K (default Top-2) experts out of E (default 8).
    Includes capacity factor management and load balancing.
    """
    def __init__(
        self,
        d_model: int = 128,
        d_ff: Optional[int] = None,
        num_experts: int = 8,
        top_k: int = 2,
        capacity_factor: float = 1.25,
        aux_loss_weight: float = 0.01,
        noisy_gating: bool = True,
        noise_std: float = 0.05,
        bias: bool = False,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        if d_ff is None:
            d_ff_calc = int(8 * d_model / 3)
            d_ff = ((d_ff_calc + 15) // 16) * 16
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.capacity_factor = capacity_factor
        self.aux_loss_weight = aux_loss_weight

        # Router Gate
        self.gate = MoEGate(
            d_model=d_model,
            num_experts=num_experts,
            top_k=top_k,
            aux_loss_weight=aux_loss_weight,
            noisy_gating=noisy_gating,
            noise_std=noise_std,
            seed=seed,
        )

        # Bank of E Expert Sub-networks (SwiGLU)
        self.experts: List[SwiGLU] = []
        for i in range(num_experts):
            expert = SwiGLU(d_model=d_model, d_ff=d_ff, bias=bias)
            self.experts.append(expert)
            # Register parameters into self.params and self.grads for optimizer integration
            for p_name, p_val in expert.params.items():
                self.params[f"expert_{i}.{p_name}"] = p_val
                self.grads[f"expert_{i}.{p_name}"] = expert.grads[p_name]

        # Register gate parameters
        for p_name, p_val in self.gate.params.items():
            self.params[f"gate.{p_name}"] = p_val
            self.grads[f"gate.{p_name}"] = self.gate.grads[p_name]

        self.last_aux_loss = 0.0
        self.last_routing_entropy = 0.0

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass for Sparse MoE.

        Args:
            X: Input tensor of shape (B, T, d_model) or (N, d_model).

        Returns:
            Y: Output tensor of same shape as X.
        """
        orig_shape = X.shape
        if X.ndim == 3:
            B, T, D = orig_shape
            N = B * T
            X_flat = X.reshape(N, D)
        else:
            N, D = orig_shape
            X_flat = X

        # 1. Routing decisions from MoEGate
        topk_weights, topk_indices, router_probs, aux_loss = self.gate.forward(
            X_flat, is_training=self.training
        )
        self.last_aux_loss = aux_loss
        self.last_routing_entropy = self.gate.last_entropy

        # 2. Expert Capacity Limit (if capacity_factor > 0)
        # Max capacity C = ceil(top_k * N / num_experts * capacity_factor)
        if self.capacity_factor > 0.0:
            capacity = int(np.ceil((self.top_k * N / self.num_experts) * self.capacity_factor))
        else:
            capacity = N

        # 3. Dispatch and Accumulation
        Y_flat = np.zeros_like(X_flat)
        expert_inputs: Dict[int, np.ndarray] = {}
        expert_token_indices: Dict[int, np.ndarray] = {}
        expert_weights: Dict[int, np.ndarray] = {}
        expert_outputs: Dict[int, np.ndarray] = {}

        for e_idx in range(self.num_experts):
            # Find tokens assigned to expert e_idx across top_k slots
            # is_assigned is (N, top_k) boolean
            is_assigned = (topk_indices == e_idx)
            token_ids, k_positions = np.where(is_assigned)

            if len(token_ids) == 0:
                continue

            # Apply capacity factor limit: take up to capacity tokens
            if len(token_ids) > capacity:
                token_ids = token_ids[:capacity]
                k_positions = k_positions[:capacity]

            w = topk_weights[token_ids, k_positions, None]  # (M, 1)
            x_in = X_flat[token_ids]  # (M, d_model)

            # Evaluate expert
            y_expert = self.experts[e_idx].forward(x_in)  # (M, d_model)

            # Accumulate weighted output: Y += w * expert(x)
            np.add.at(Y_flat, token_ids, w * y_expert)

            # Cache for backward
            expert_inputs[e_idx] = x_in
            expert_token_indices[e_idx] = (token_ids, k_positions)
            expert_weights[e_idx] = w
            expert_outputs[e_idx] = y_expert

        self.cache["X_flat"] = X_flat
        self.cache["topk_weights"] = topk_weights
        self.cache["topk_indices"] = topk_indices
        self.cache["expert_inputs"] = expert_inputs
        self.cache["expert_token_indices"] = expert_token_indices
        self.cache["expert_weights"] = expert_weights
        self.cache["expert_outputs"] = expert_outputs
        self.cache["orig_shape"] = orig_shape
        self.cache["N"] = N

        if len(orig_shape) == 3:
            return Y_flat.reshape(orig_shape)
        return Y_flat

    def backward(self, dY: np.ndarray) -> np.ndarray:
        """
        Backward pass for Sparse MoE.

        Args:
            dY: Gradient of loss with respect to output Y.

        Returns:
            dX: Gradient with respect to input X.
        """
        orig_shape = self.cache["orig_shape"]
        N = self.cache["N"]
        if dY.ndim == 3:
            dY_flat = dY.reshape(N, self.d_model)
        else:
            dY_flat = dY

        topk_weights = self.cache["topk_weights"]
        expert_token_indices = self.cache["expert_token_indices"]
        expert_weights = self.cache["expert_weights"]

        dX_flat = np.zeros_like(self.cache["X_flat"])
        grad_topk_weights = np.zeros_like(topk_weights)

        # 1. Backprop through each expert
        for e_idx in range(self.num_experts):
            if e_idx not in expert_token_indices:
                continue

            token_ids, k_positions = expert_token_indices[e_idx]
            w = expert_weights[e_idx]  # (M, 1)
            dy_subset = dY_flat[token_ids]  # (M, d_model)

            # Gradient to topk_weights: d_w = dy * y_expert
            y_expert = self.cache["expert_outputs"].get(e_idx)
            if y_expert is not None:
                # dy_subset @ y_expert across d_model dimension
                dw_val = np.sum(dy_subset * y_expert, axis=-1)  # (M,)
                grad_topk_weights[token_ids, k_positions] += dw_val

            # Gradient into expert: d_expert_out = w * dy_subset
            d_expert_out = w * dy_subset  # (M, d_model)
            dx_expert = self.experts[e_idx].backward(d_expert_out)

            # Accumulate into dX_flat
            np.add.at(dX_flat, token_ids, dx_expert)

        # 2. Backprop through MoEGate
        dX_gate = self.gate.backward(grad_topk_weights)
        dX_flat += dX_gate

        if len(orig_shape) == 3:
            return dX_flat.reshape(orig_shape)
        return dX_flat

    def get_expert_distribution(self) -> Dict[str, Union[np.ndarray, float]]:
        """Returns runtime routing statistics across experts."""
        return {
            "expert_counts": self.gate.last_expert_counts,
            "expert_fractions": self.gate.last_expert_counts / max(1, np.sum(self.gate.last_expert_counts)),
            "routing_entropy": self.gate.last_entropy,
            "aux_loss": self.gate.last_aux_loss,
            "active_compute_ratio": self.top_k / self.num_experts,
        }
