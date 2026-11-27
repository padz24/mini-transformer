"""
Selective State Space Model (Mamba) Architecture in pure NumPy.
Fulfills Milestone v1.0.0 (Production Gold Release) requirements:
- MambaConfig: SSM configuration parameters (d_model, d_state, d_conv, expand, dt_rank).
- CausalConv1D: Pure NumPy 1D causal depthwise convolution with fixed-size state buffer.
- SelectiveSSM: Input-dependent selection (A, B, C, Delta) with continuous discretization.
- MambaBlock: Complete Mamba layer with multiplicative gating and O(1) state generation.
- HybridMambaTransformer: Interleaved Mamba and Attention architecture for infinite context.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from mini_transformer.layers import Module, Linear


def _silu(x: np.ndarray) -> np.ndarray:
    """SiLU (Swish) activation: x * sigmoid(x)."""
    # Numerically stable sigmoid
    sig = np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))
    return x * sig


def _softplus(x: np.ndarray) -> np.ndarray:
    """Numerically stable softplus: log(1 + exp(x))."""
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


class MambaConfig:
    """Configuration class for Selective State Space Model (Mamba)."""
    def __init__(
        self,
        d_model: int = 128,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: Optional[int] = None,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        bias: bool = False,
        conv_bias: bool = True,
    ):
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = dt_rank if dt_rank is not None else int(np.ceil(d_model / 16))
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.dt_init = dt_init
        self.dt_scale = dt_scale
        self.bias = bias
        self.conv_bias = conv_bias


class CausalConv1D(Module):
    """
    1D Depthwise Causal Convolution in pure NumPy.
    Input shape: (B, L, D). Weight shape: (D, K) where K is kernel size.
    Causal padding: past K-1 tokens are padded on the left.
    """
    def __init__(
        self,
        channels: int,
        kernel_size: int = 4,
        bias: bool = True,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.has_bias = bias
        self.rng = np.random.RandomState(seed)

        # Weight: (channels, kernel_size)
        scale = 1.0 / np.sqrt(kernel_size)
        self.params["weight"] = self.rng.uniform(-scale, scale, (channels, kernel_size)).astype(np.float32)
        self.grads["weight"] = np.zeros_like(self.params["weight"])

        if bias:
            self.params["bias"] = np.zeros(channels, dtype=np.float32)
            self.grads["bias"] = np.zeros(channels, dtype=np.float32)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass for 1D causal convolution.
        Args:
            X: Input of shape (B, L, channels).
        Returns:
            Y: Output of shape (B, L, channels).
        """
        B, L, D = X.shape
        K = self.kernel_size
        W = self.params["weight"]  # (D, K)

        # Pad K - 1 zeros on the left along sequence length
        if K > 1:
            pad = np.zeros((B, K - 1, D), dtype=X.dtype)
            X_padded = np.concatenate([pad, X], axis=1)  # (B, L + K - 1, D)
        else:
            X_padded = X

        # Convolve: for each channel d, Y[:, l, d] = sum_{k=0}^{K-1} X_padded[:, l + k, d] * W[d, k]
        # Reshape for vectorized dot product
        Y = np.zeros((B, L, D), dtype=np.float32)
        for k in range(K):
            # Window slice: X_padded[:, k : k + L, :]
            slice_k = X_padded[:, k : k + L, :]
            w_k = W[:, k][None, None, :]  # (1, 1, D)
            Y += slice_k * w_k

        if self.has_bias:
            Y += self.params["bias"][None, None, :]

        self.cache["X"] = X
        self.cache["X_padded"] = X_padded
        return Y

    def step(self, x_t: np.ndarray, conv_state: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Single-step inference with O(1) state buffer.
        Args:
            x_t: Single token feature, shape (B, channels).
            conv_state: Previous state buffer of shape (B, channels, K - 1).
        Returns:
            y_t: Output token feature, shape (B, channels).
            new_state: Updated state buffer of shape (B, channels, K - 1).
        """
        B, D = x_t.shape
        K = self.kernel_size
        W = self.params["weight"]

        if K == 1:
            y_t = x_t * W[:, 0][None, :]
            if self.has_bias:
                y_t += self.params["bias"][None, :]
            return y_t, np.zeros((B, D, 0), dtype=np.float32)

        if conv_state is None:
            conv_state = np.zeros((B, D, K - 1), dtype=np.float32)

        # Form full kernel window: [conv_state, x_t[:, :, None]] -> shape (B, D, K)
        full_window = np.concatenate([conv_state, x_t[:, :, None]], axis=-1)  # (B, D, K)
        y_t = np.sum(full_window * W[None, :, :], axis=-1)  # (B, D)

        if self.has_bias:
            y_t += self.params["bias"][None, :]

        # Shift state window: drop oldest, append x_t
        new_state = full_window[:, :, 1:]
        return y_t, new_state


class SelectiveSSM(Module):
    """
    Selective State Space Model (SSM) core with input-dependent parameters.
    Discretizes continuous matrices (A, B, C, Delta) and computes recurrent scan.
    """
    def __init__(
        self,
        d_inner: int,
        d_state: int = 16,
        dt_rank: int = 8,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank
        self.rng = np.random.RandomState(seed)

        # A: (d_inner, d_state) initialized with HiPPO structured diagonal
        # Parameterized as log(-A) to ensure strictly negative eigenvalues
        A_init = np.repeat(np.arange(1, d_state + 1, dtype=np.float32)[None, :], d_inner, axis=0)
        self.params["A_log"] = np.log(A_init)
        self.grads["A_log"] = np.zeros_like(self.params["A_log"])

        # D: skip connection (d_inner,)
        self.params["D"] = np.ones(d_inner, dtype=np.float32)
        self.grads["D"] = np.zeros_like(self.params["D"])

        # Projections for input-dependent B, C, and Delta
        # x_proj projects x_conv (d_inner) to (dt_rank + 2 * d_state)
        scale_x = 1.0 / np.sqrt(d_inner)
        self.params["W_x_proj"] = self.rng.normal(0.0, scale_x, (d_inner, dt_rank + 2 * d_state)).astype(np.float32)
        self.grads["W_x_proj"] = np.zeros_like(self.params["W_x_proj"])

        # dt_proj projects dt_rank to d_inner
        scale_dt = 1.0 / np.sqrt(dt_rank)
        self.params["W_dt_proj"] = self.rng.normal(0.0, scale_dt, (dt_rank, d_inner)).astype(np.float32)
        self.grads["W_dt_proj"] = np.zeros_like(self.params["W_dt_proj"])

        # dt bias initialized to uniformly distributed between dt_min and dt_max
        dt_init_vals = np.exp(
            self.rng.uniform(np.log(dt_min), np.log(dt_max), size=d_inner)
        ).astype(np.float32)
        self.params["b_dt_proj"] = np.log(np.exp(dt_init_vals) - 1.0)  # inverse softplus
        self.grads["b_dt_proj"] = np.zeros_like(self.params["b_dt_proj"])

    def forward(self, u: np.ndarray) -> np.ndarray:
        """
        Forward pass for Selective SSM.
        Args:
            u: Input activations of shape (B, L, d_inner).
        Returns:
            Y: SSM output activations of shape (B, L, d_inner).
        """
        B, L, D = u.shape
        N = self.d_state
        R = self.dt_rank

        # Continuous A: A = -exp(A_log)
        A = -np.exp(self.params["A_log"])  # (D, N)

        # 1. Input-dependent projections
        # x_proj: (B, L, R + 2*N)
        x_proj = u @ self.params["W_x_proj"]
        delta_rank = x_proj[:, :, :R]               # (B, L, R)
        B_mat = x_proj[:, :, R : R + N]             # (B, L, N)
        C_mat = x_proj[:, :, R + N : R + 2 * N]     # (B, L, N)

        # 2. Delta projection: (B, L, D)
        delta_raw = delta_rank @ self.params["W_dt_proj"] + self.params["b_dt_proj"][None, None, :]
        delta = _softplus(delta_raw)  # (B, L, D)

        # 3. Discretization
        # deltaA[b, l, d, n] = exp(delta[b, l, d] * A[d, n])
        # deltaB[b, l, d, n] = delta[b, l, d] * B_mat[b, l, n]
        delta_A = np.exp(delta[:, :, :, None] * A[None, None, :, :])       # (B, L, D, N)
        delta_B_u = (delta[:, :, :, None] * B_mat[:, :, None, :]) * u[:, :, :, None]  # (B, L, D, N)

        # 4. Recurrent Sequential Scan
        # h_t = delta_A_t * h_{t-1} + delta_B_u_t
        h = np.zeros((B, D, N), dtype=np.float32)
        Y_ssm = np.zeros((B, L, D), dtype=np.float32)
        all_h = np.zeros((B, L, D, N), dtype=np.float32)

        for t in range(L):
            h = delta_A[:, t, :, :] * h + delta_B_u[:, t, :, :]  # (B, D, N)
            all_h[:, t, :, :] = h
            # y_t = sum_n (h_t * C_t)
            # h is (B, D, N), C_mat[:, t, :] is (B, N) -> broadcast to (B, D, N)
            y_t = np.sum(h * C_mat[:, t, None, :], axis=-1)  # (B, D)
            Y_ssm[:, t, :] = y_t

        # 5. Skip connection D
        Y = Y_ssm + u * self.params["D"][None, None, :]

        self.cache["u"] = u
        self.cache["delta"] = delta
        self.cache["delta_A"] = delta_A
        self.cache["B_mat"] = B_mat
        self.cache["C_mat"] = C_mat
        self.cache["all_h"] = all_h
        return Y

    def step(
        self,
        u_t: np.ndarray,
        ssm_state: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Step-by-step autoregressive decoding with O(1) memory!
        Args:
            u_t: Single-token input, shape (B, d_inner).
            ssm_state: Previous state, shape (B, d_inner, d_state).
        Returns:
            y_t: Single-token output, shape (B, d_inner).
            new_ssm_state: Updated state, shape (B, d_inner, d_state).
        """
        B, D = u_t.shape
        N = self.d_state
        R = self.dt_rank

        if ssm_state is None:
            ssm_state = np.zeros((B, D, N), dtype=np.float32)

        A = -np.exp(self.params["A_log"])  # (D, N)

        # Projections
        x_proj = u_t @ self.params["W_x_proj"]  # (B, R + 2*N)
        delta_rank = x_proj[:, :R]              # (B, R)
        B_mat = x_proj[:, R : R + N]            # (B, N)
        C_mat = x_proj[:, R + N : R + 2 * N]    # (B, N)

        delta_raw = delta_rank @ self.params["W_dt_proj"] + self.params["b_dt_proj"][None, :]
        delta = _softplus(delta_raw)  # (B, D)

        delta_A = np.exp(delta[:, :, None] * A[None, :, :])                # (B, D, N)
        delta_B_u = (delta[:, :, None] * B_mat[:, None, :]) * u_t[:, :, None]  # (B, D, N)

        # State update: h_t = delta_A * h_{t-1} + delta_B_u
        new_ssm_state = delta_A * ssm_state + delta_B_u  # (B, D, N)

        # Output
        y_ssm = np.sum(new_ssm_state * C_mat[:, None, :], axis=-1)  # (B, D)
        y_t = y_ssm + u_t * self.params["D"][None, :]
        return y_t, new_ssm_state


class MambaBlock(Module):
    """
    Complete Mamba Block layer:
    Input -> In_Proj -> (Conv1D + SiLU) -> SelectiveSSM -> ( * SiLU(gate) ) -> Out_Proj
    Supports full sequence forward pass and step-by-step O(1) state decoding.
    """
    def __init__(
        self,
        config: MambaConfig,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.d_inner = config.d_inner
        self.d_conv = config.d_conv
        self.d_state = config.d_state
        self.rng = np.random.RandomState(seed)

        # 1. In-projection: d_model -> 2 * d_inner (ssm branch + gate branch)
        scale_in = 1.0 / np.sqrt(self.d_model)
        self.params["W_in"] = self.rng.normal(0.0, scale_in, (self.d_model, 2 * self.d_inner)).astype(np.float32)
        self.grads["W_in"] = np.zeros_like(self.params["W_in"])

        # 2. Causal 1D Convolution
        self.conv = CausalConv1D(
            channels=self.d_inner,
            kernel_size=config.d_conv,
            bias=config.conv_bias,
            seed=seed,
        )
        for p_name, p_val in self.conv.params.items():
            self.params[f"conv.{p_name}"] = p_val
            self.grads[f"conv.{p_name}"] = self.conv.grads[p_name]

        # 3. Selective SSM Core
        self.ssm = SelectiveSSM(
            d_inner=self.d_inner,
            d_state=config.d_state,
            dt_rank=config.dt_rank,
            dt_min=config.dt_min,
            dt_max=config.dt_max,
            seed=seed,
        )
        for p_name, p_val in self.ssm.params.items():
            self.params[f"ssm.{p_name}"] = p_val
            self.grads[f"ssm.{p_name}"] = self.ssm.grads[p_name]

        # 4. Out-projection: d_inner -> d_model
        scale_out = 1.0 / np.sqrt(self.d_inner)
        self.params["W_out"] = self.rng.normal(0.0, scale_out, (self.d_inner, self.d_model)).astype(np.float32)
        self.grads["W_out"] = np.zeros_like(self.params["W_out"])

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass over full sequence.
        Args:
            X: Input tensor of shape (B, L, d_model).
        Returns:
            Out: Output tensor of shape (B, L, d_model).
        """
        B, L, D = X.shape

        # 1. In-projection
        u_proj = X @ self.params["W_in"]  # (B, L, 2 * d_inner)
        u_ssm = u_proj[:, :, :self.d_inner]  # (B, L, d_inner)
        z = u_proj[:, :, self.d_inner:]       # (B, L, d_inner)

        # 2. 1D Causal Convolution + SiLU
        u_conv = self.conv.forward(u_ssm)
        u_act = _silu(u_conv)  # (B, L, d_inner)

        # 3. Selective SSM
        y_ssm = self.ssm.forward(u_act)  # (B, L, d_inner)

        # 4. Multiplicative Gating with SiLU(z)
        y_gated = y_ssm * _silu(z)  # (B, L, d_inner)

        # 5. Out-projection
        Out = y_gated @ self.params["W_out"]  # (B, L, d_model)

        self.cache["X"] = X
        self.cache["u_proj"] = u_proj
        self.cache["u_ssm"] = u_ssm
        self.cache["z"] = z
        self.cache["u_act"] = u_act
        self.cache["y_ssm"] = y_ssm
        self.cache["y_gated"] = y_gated
        return Out

    def step(
        self,
        x_t: np.ndarray,
        cache: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Step-by-step autoregressive generation with constant O(1) memory!
        Args:
            x_t: Input token of shape (B, d_model) or (B, 1, d_model).
            cache: State dictionary containing "conv_state" and "ssm_state".
        Returns:
            out_t: Output token of shape (B, d_model).
            new_cache: Updated cache dictionary with same fixed memory size.
        """
        if x_t.ndim == 3:
            x_t_2d = x_t.squeeze(1)
        else:
            x_t_2d = x_t

        conv_state = cache.get("conv_state") if cache else None
        ssm_state = cache.get("ssm_state") if cache else None

        # 1. In-projection
        u_proj = x_t_2d @ self.params["W_in"]  # (B, 2 * d_inner)
        u_ssm = u_proj[:, :self.d_inner]
        z = u_proj[:, self.d_inner:]

        # 2. Conv step
        u_conv, new_conv_state = self.conv.step(u_ssm, conv_state)
        u_act = _silu(u_conv)

        # 3. SSM step
        y_ssm, new_ssm_state = self.ssm.step(u_act, ssm_state)

        # 4. Gating
        y_gated = y_ssm * _silu(z)

        # 5. Out-projection
        out_t = y_gated @ self.params["W_out"]

        new_cache = {
            "conv_state": new_conv_state,
            "ssm_state": new_ssm_state,
        }
        return out_t, new_cache


class HybridMambaTransformer(Module):
    """
    Hybrid Transformer-Mamba Architecture.
    Interleaves Mamba SSM layers (for rapid O(1) linear processing) with Attention layers.
    Default pattern: 3 Mamba layers followed by 1 Attention layer.
    Allows infinite context processing on CPU with constant RAM footprint.
    """
    def __init__(
        self,
        d_model: int = 128,
        num_layers: int = 4,
        mamba_ratio: int = 3,  # 3 Mamba layers per 1 Attention layer
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.mamba_ratio = mamba_ratio
        self.config = MambaConfig(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )

        self.layer_types: List[str] = []
        self.mamba_layers: Dict[int, MambaBlock] = {}

        for l_idx in range(num_layers):
            # If (l_idx + 1) % (mamba_ratio + 1) == 0: Attention layer; else Mamba layer
            if (l_idx + 1) % (mamba_ratio + 1) == 0:
                self.layer_types.append("attention")
            else:
                self.layer_types.append("mamba")
                m_layer = MambaBlock(self.config, seed=seed)
                self.mamba_layers[l_idx] = m_layer
                for p_name, p_val in m_layer.params.items():
                    self.params[f"layer_{l_idx}.{p_name}"] = p_val
                    self.grads[f"layer_{l_idx}.{p_name}"] = m_layer.grads[p_name]

    def forward_mamba_layer(self, layer_idx: int, X: np.ndarray) -> np.ndarray:
        """Forward pass for a specific Mamba layer in the hybrid stack."""
        if layer_idx in self.mamba_layers:
            # Residual connection
            return X + self.mamba_layers[layer_idx].forward(X)
        return X

    def step_mamba_layer(
        self,
        layer_idx: int,
        x_t: np.ndarray,
        cache: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Single-step inference with residual connection for a Mamba layer."""
        if layer_idx in self.mamba_layers:
            out_t, new_cache = self.mamba_layers[layer_idx].step(x_t, cache)
            if x_t.ndim == 3:
                x_t_flat = x_t.squeeze(1)
            else:
                x_t_flat = x_t
            return x_t_flat + out_t, new_cache
        return x_t, cache or {}
