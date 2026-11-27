"""
Core Neural Network Layers implemented in pure NumPy.
Fulfills Tahap 2 & Tahap 3 of AGENT.md:
- Base Module class with forward, backward, parameters, gradients, and zero_grad.
- Linear (Affine) layer.
- Token Embedding and Positional Embedding.
- Layer Normalization (with analytical backward pass).
- Activation functions (ReLU, GELU).
- Feed-Forward Network (FFN).
"""

import numpy as np


class _TrainingStatus:
    def __init__(self, module):
        self._module = module
    def __call__(self):
        return self._module.training
    def __bool__(self):
        return bool(self._module.training)
    def __eq__(self, other):
        return self._module.training == other
    def __repr__(self):
        return str(self._module.training)


class Module:
    """Base class for all neural network modules."""
    def __init__(self):
        self.params = {}
        self.grads = {}
        self.cache = {}
        self.training = True

    @property
    def is_training(self):
        return _TrainingStatus(self)

    def train(self, mode: bool = True):
        self.training = bool(mode)
        for attr_name in dir(self):
            if attr_name.startswith("__"):
                continue
            try:
                attr = getattr(self, attr_name)
            except Exception:
                continue
            if isinstance(attr, Module):
                attr.train(mode)
            elif isinstance(attr, (list, tuple)):
                for item in attr:
                    if isinstance(item, Module):
                        item.train(mode)
            elif isinstance(attr, dict):
                for item in attr.values():
                    if isinstance(item, Module):
                        item.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def backward(self, *args, **kwargs):
        raise NotImplementedError

    def get_params(self):
        """Returns a flat list of (name, param, grad) triples."""
        params = []
        for name, p in self.params.items():
            params.append((name, p, self.grads.get(name)))
        return params

    def get_grads(self):
        """Returns a flat list of (name, grad) pairs corresponding to params."""
        grads = []
        for name, g in self.grads.items():
            grads.append((name, g))
        return grads

    def zero_grad(self):
        """Resets all gradient buffers to zeros in-place."""
        for name in self.grads:
            self.grads[name].fill(0.0)


class Dropout(Module):
    """
    Inverted Dropout regularization layer:
    - Training mode: drops elements with probability p (zeros them) and scales remaining by 1 / (1 - p).
    - Evaluation mode or p=0.0: identity function.
    """
    def __init__(self, p: float = 0.1):
        super().__init__()
        self.p = float(p)
        self.drop_rate = float(p)
        self.cache = {}

    def forward(self, X: np.ndarray) -> np.ndarray:
        if (not self.training) or self.p <= 0.0:
            self.cache["mask"] = None
            return X
        keep_prob = 1.0 - self.p
        scale = 1.0 / keep_prob
        mask = (np.random.rand(*X.shape) >= self.p).astype(np.float64) * scale
        self.cache["mask"] = mask
        return X * mask

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if (not self.training) or self.p <= 0.0 or self.cache.get("mask") is None:
            return grad_out
        return grad_out * self.cache["mask"]


class Linear(Module):
    """
    Linear / Affine transformation layer: Y = X @ W + b
    Input shape: (..., d_in)
    Output shape: (..., d_out)
    """
    def __init__(self, d_in: int, d_out: int, bias: bool = True, init_scale: float = 0.02):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.has_bias = bias

        # Xavier/He or small normal initialization
        self.params["W"] = np.random.randn(d_in, d_out).astype(np.float64) * init_scale
        self.grads["W"] = np.zeros_like(self.params["W"])

        if self.has_bias:
            self.params["b"] = np.zeros(d_out, dtype=np.float64)
            self.grads["b"] = np.zeros_like(self.params["b"])

    def forward(self, X: np.ndarray) -> np.ndarray:
        # Cache input X for backward pass
        self.cache["X"] = X
        out = np.matmul(X, self.params["W"])
        if self.has_bias:
            out = out + self.params["b"]
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        X = self.cache["X"]
        # Reshape X and grad_out to 2D matrices if multidimensional: (N, d_in) and (N, d_out)
        orig_shape = X.shape
        X_2d = X.reshape(-1, self.d_in)
        grad_out_2d = grad_out.reshape(-1, self.d_out)

        # Gradient w.r.t. W: (d_in, N) @ (N, d_out) -> (d_in, d_out)
        self.grads["W"] += np.matmul(X_2d.T, grad_out_2d)

        # Gradient w.r.t. b: sum across all batch/time dimensions
        if self.has_bias:
            self.grads["b"] += np.sum(grad_out_2d, axis=0)

        # Gradient w.r.t. input X: (N, d_out) @ (d_out, d_in) -> (N, d_in) -> orig_shape
        grad_X_2d = np.matmul(grad_out_2d, self.params["W"].T)
        grad_X = grad_X_2d.reshape(orig_shape)
        return grad_X


class Embedding(Module):
    """
    Lookup table for token embeddings.
    Input shape: (B, T) integer token IDs
    Output shape: (B, T, d_model)
    """
    def __init__(self, vocab_size: int, d_model: int, init_scale: float = 0.02):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.params["W"] = np.random.randn(vocab_size, d_model).astype(np.float64) * init_scale
        self.grads["W"] = np.zeros_like(self.params["W"])

    def forward(self, idx: np.ndarray) -> np.ndarray:
        self.cache["idx"] = idx
        return self.params["W"][idx]

    def backward(self, grad_out: np.ndarray) -> None:
        idx = self.cache["idx"]
        # Accumulate gradients into embedding table using np.add.at
        np.add.at(self.grads["W"], idx, grad_out)
        # Token IDs have no gradient
        return None


class PositionalEmbedding(Module):
    """
    Learned positional embeddings.
    Input shape: (T,) or sequence length int
    Output shape: (1, T, d_model) broadcastable across batch
    """
    def __init__(self, max_seq_len: int, d_model: int, init_scale: float = 0.02):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.params["W"] = np.random.randn(max_seq_len, d_model).astype(np.float64) * init_scale
        self.grads["W"] = np.zeros_like(self.params["W"])

    def forward(self, positions: np.ndarray) -> np.ndarray:
        # positions: 1D array of shape (T,)
        self.cache["positions"] = positions
        # Return shape (1, T, d_model)
        return self.params["W"][positions][np.newaxis, :, :]

    def backward(self, grad_out: np.ndarray) -> None:
        # grad_out shape: (B, T, d_model)
        positions = self.cache["positions"]
        # Sum over batch dimension B
        grad_pos = np.sum(grad_out, axis=0) # shape (T, d_model)
        np.add.at(self.grads["W"], positions, grad_pos)
        return None


class LayerNorm(Module):
    """
    Layer Normalization: maintains mean=0 and var=1 across the feature dimension.
    Formula: y = gamma * ((x - mu) / sqrt(var + eps)) + beta
    """
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.params["gamma"] = np.ones(d_model, dtype=np.float64)
        self.params["beta"] = np.zeros(d_model, dtype=np.float64)
        self.grads["gamma"] = np.zeros_like(self.params["gamma"])
        self.grads["beta"] = np.zeros_like(self.params["beta"])

    def forward(self, X: np.ndarray) -> np.ndarray:
        mean = np.mean(X, axis=-1, keepdims=True)
        var = np.var(X, axis=-1, keepdims=True)
        std = np.sqrt(var + self.eps)
        x_hat = (X - mean) / std
        out = self.params["gamma"] * x_hat + self.params["beta"]

        self.cache["X"] = X
        self.cache["x_hat"] = x_hat
        self.cache["mean"] = mean
        self.cache["var"] = var
        self.cache["std"] = std
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        x_hat = self.cache["x_hat"]
        std = self.cache["std"]
        gamma = self.params["gamma"]
        N = self.d_model

        # Gradients w.r.t gamma and beta
        # Sum over all dimensions except feature dimension (last dimension)
        axes_to_sum = tuple(range(grad_out.ndim - 1))
        self.grads["gamma"] += np.sum(grad_out * x_hat, axis=axes_to_sum)
        self.grads["beta"] += np.sum(grad_out, axis=axes_to_sum)

        # Gradient w.r.t input X (analytical chain rule)
        dxhat = grad_out * gamma
        sum_dxhat = np.sum(dxhat, axis=-1, keepdims=True)
        sum_dxhat_xhat = np.sum(dxhat * x_hat, axis=-1, keepdims=True)

        grad_X = (1.0 / (N * std)) * (N * dxhat - sum_dxhat - x_hat * sum_dxhat_xhat)
        return grad_X


class RMSNorm(Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).
    Used in modern LLM architectures (e.g. LLaMA, Mistral, Gemma).
    Faster on CPU as it eliminates mean computation and centering:
    Formula: y = gamma * (x / sqrt(mean(x^2) + eps))
    """
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.params["gamma"] = np.ones(d_model, dtype=np.float64)
        self.grads["gamma"] = np.zeros_like(self.params["gamma"])

    def forward(self, X: np.ndarray) -> np.ndarray:
        # RMS = sqrt(mean(X^2) + eps)
        variance = np.mean(np.square(X), axis=-1, keepdims=True)
        rms = np.sqrt(variance + self.eps)
        x_hat = X / rms
        out = self.params["gamma"] * x_hat

        self.cache["X"] = X
        self.cache["x_hat"] = x_hat
        self.cache["rms"] = rms
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        x_hat = self.cache["x_hat"]
        rms = self.cache["rms"]
        gamma = self.params["gamma"]
        N = self.d_model

        # Gradient w.r.t gamma
        axes_to_sum = tuple(range(grad_out.ndim - 1))
        self.grads["gamma"] += np.sum(grad_out * x_hat, axis=axes_to_sum)

        # Gradient w.r.t input X (analytical chain rule)
        dxhat = grad_out * gamma
        sum_dxhat_xhat = np.mean(dxhat * x_hat, axis=-1, keepdims=True)
        grad_X = (dxhat - x_hat * sum_dxhat_xhat) / rms
        return grad_X


class ReLU(Module):
    """Rectified Linear Unit activation function."""
    def forward(self, X: np.ndarray) -> np.ndarray:
        self.cache["X"] = X
        return np.maximum(0.0, X)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        X = self.cache["X"]
        return grad_out * (X > 0.0)


class GELU(Module):
    """
    Gaussian Error Linear Unit (tanh approximation):
    0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    """
    def forward(self, X: np.ndarray) -> np.ndarray:
        self.cache["X"] = X
        c = np.sqrt(2.0 / np.pi)
        inner = c * (X + 0.044715 * np.power(X, 3))
        tanh_val = np.tanh(inner)
        out = 0.5 * X * (1.0 + tanh_val)
        self.cache["tanh_val"] = tanh_val
        self.cache["c"] = c
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        X = self.cache["X"]
        tanh_val = self.cache["tanh_val"]
        c = self.cache["c"]
        # Derivative of tanh(u) is (1 - tanh(u)^2) * u'
        u_prime = c * (1.0 + 3.0 * 0.044715 * np.power(X, 2))
        dtanh = (1.0 - np.power(tanh_val, 2)) * u_prime
        grad_X = grad_out * (0.5 * (1.0 + tanh_val) + 0.5 * X * dtanh)
        return grad_X


class FeedForward(Module):
    """
    Position-wise Feed-Forward Network:
    FFN(x) = Linear2(Activation(Linear1(x)))
    """
    def __init__(self, d_model: int, d_ff: int = None, activation: str = "relu", init_scale: float = 0.02):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
        self.d_model = d_model
        self.d_ff = d_ff

        self.fc1 = Linear(d_model, d_ff, bias=True, init_scale=init_scale)
        if activation.lower() == "gelu":
            self.act = GELU()
        else:
            self.act = ReLU()
        self.fc2 = Linear(d_ff, d_model, bias=True, init_scale=init_scale)

    def forward(self, X: np.ndarray) -> np.ndarray:
        h1 = self.fc1.forward(X)
        act = self.act.forward(h1)
        out = self.fc2.forward(act)
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        grad_act = self.fc2.backward(grad_out)
        grad_h1 = self.act.backward(grad_act)
        grad_X = self.fc1.backward(grad_h1)
        return grad_X

    def get_params(self):
        return [("fc1_" + item[0], item[1], item[2]) for item in self.fc1.get_params()] + \
               [("fc2_" + item[0], item[1], item[2]) for item in self.fc2.get_params()]

    def get_grads(self):
        return [("fc1_" + k, v) for k, v in self.fc1.get_grads()] + \
               [("fc2_" + k, v) for k, v in self.fc2.get_grads()]

    def zero_grad(self):
        self.fc1.zero_grad()
        self.fc2.zero_grad()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function."""
    positive_mask = (x >= 0)
    negative_mask = ~positive_mask
    z = np.zeros_like(x, dtype=np.float64)
    z[positive_mask] = 1.0 / (1.0 + np.exp(-x[positive_mask]))
    exp_x = np.exp(x[negative_mask])
    z[negative_mask] = exp_x / (1.0 + exp_x)
    return z


class SwiGLU(Module):
    """
    Swish-Gated Linear Unit (SwiGLU) Feed-Forward Network.
    Used in modern LLM architectures (e.g. LLaMA, Mistral).
    Replaces standard 2-layer FFN with gated up-projection:
        G = X @ W_gate (+ b_gate)
        U = X @ W_up (+ b_up)
        S = swish(G) = G * sigmoid(G)
        H = S * U
        Y = H @ W_down (+ b_down)
    Default hidden dimension d_ff is approx (8/3)*d_model rounded to multiple of 16.
    """
    def __init__(
        self,
        d_model: int,
        d_ff: int = None,
        bias: bool = False,
        init_scale: float = 0.02,
    ):
        super().__init__()
        if d_ff is None:
            # 8/3 * d_model rounded to multiple of 16
            d_ff_calc = int(8 * d_model / 3)
            d_ff = ((d_ff_calc + 15) // 16) * 16

        self.d_model = d_model
        self.d_ff = d_ff
        self.has_bias = bias

        self.w_gate = Linear(d_model, d_ff, bias=bias, init_scale=init_scale)
        self.w_up = Linear(d_model, d_ff, bias=bias, init_scale=init_scale)
        self.w_down = Linear(d_ff, d_model, bias=bias, init_scale=init_scale)

        # Aliases in self.params & self.grads
        self.params["W_gate"] = self.w_gate.params["W"]
        self.params["W_up"] = self.w_up.params["W"]
        self.params["W_down"] = self.w_down.params["W"]
        self.grads["W_gate"] = self.w_gate.grads["W"]
        self.grads["W_up"] = self.w_up.grads["W"]
        self.grads["W_down"] = self.w_down.grads["W"]

        self.params["w_gate.W"] = self.w_gate.params["W"]
        self.params["w_up.W"] = self.w_up.params["W"]
        self.params["w_down.W"] = self.w_down.params["W"]
        self.grads["w_gate.W"] = self.w_gate.grads["W"]
        self.grads["w_up.W"] = self.w_up.grads["W"]
        self.grads["w_down.W"] = self.w_down.grads["W"]

        if bias:
            self.params["b_gate"] = self.w_gate.params["b"]
            self.params["b_up"] = self.w_up.params["b"]
            self.params["b_down"] = self.w_down.params["b"]
            self.grads["b_gate"] = self.w_gate.grads["b"]
            self.grads["b_up"] = self.w_up.grads["b"]
            self.grads["b_down"] = self.w_down.grads["b"]

            self.params["w_gate.b"] = self.w_gate.params["b"]
            self.params["w_up.b"] = self.w_up.params["b"]
            self.params["w_down.b"] = self.w_down.params["b"]
            self.grads["w_gate.b"] = self.w_gate.grads["b"]
            self.grads["w_up.b"] = self.w_up.grads["b"]
            self.grads["w_down.b"] = self.w_down.grads["b"]

    def forward(self, X: np.ndarray) -> np.ndarray:
        G = self.w_gate.forward(X)
        U = self.w_up.forward(X)
        sig_G = _sigmoid(G)
        S = G * sig_G
        H = S * U
        Y = self.w_down.forward(H)

        self.cache["G"] = G
        self.cache["sig_G"] = sig_G
        self.cache["S"] = S
        self.cache["U"] = U
        return Y

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        G = self.cache["G"]
        sig_G = self.cache["sig_G"]
        S = self.cache["S"]
        U = self.cache["U"]

        dH = self.w_down.backward(grad_out)
        dS = dH * U
        dU = dH * S

        dX_up = self.w_up.backward(dU)

        dG = dS * (sig_G * (1.0 + G * (1.0 - sig_G)))
        dX_gate = self.w_gate.backward(dG)

        dX = dX_gate + dX_up
        return dX

    def get_params(self):
        params = []
        for item in self.w_gate.get_params():
            params.append(("w_gate." + item[0], item[1], item[2]))
        for item in self.w_up.get_params():
            params.append(("w_up." + item[0], item[1], item[2]))
        for item in self.w_down.get_params():
            params.append(("w_down." + item[0], item[1], item[2]))
        return params

    def get_grads(self):
        grads = []
        for name, g in self.w_gate.get_grads():
            grads.append(("w_gate." + name, g))
        for name, g in self.w_up.get_grads():
            grads.append(("w_up." + name, g))
        for name, g in self.w_down.get_grads():
            grads.append(("w_down." + name, g))
        return grads

    def zero_grad(self):
        self.w_gate.zero_grad()
        self.w_up.zero_grad()
        self.w_down.zero_grad()


def precompute_rope_freqs(d_k: int, max_seq_len: int = 2048, base: float = 10000.0):
    """
    Computes precomputed cos and sin tables for Rotary Positional Embeddings (RoPE).
    Inverse frequencies: theta_i = base^(-2i / d_k) for i in 0 .. d_k // 2 - 1.
    Half-split convention: angles duplicated across the feature dimension.
    Returns:
        cos: shape (1, 1, max_seq_len, d_k)
        sin: shape (1, 1, max_seq_len, d_k)
    """
    assert d_k % 2 == 0, f"Head dimension d_k ({d_k}) must be even for RoPE"
    i = np.arange(0, d_k // 2, dtype=np.float64)
    theta = 1.0 / (base ** (2.0 * i / d_k))
    m = np.arange(max_seq_len, dtype=np.float64)
    angles = np.outer(m, theta)  # (max_seq_len, d_k // 2)
    angles = np.concatenate([angles, angles], axis=-1)  # (max_seq_len, d_k)
    cos = np.cos(angles)[np.newaxis, np.newaxis, :, :]  # (1, 1, max_seq_len, d_k)
    sin = np.sin(angles)[np.newaxis, np.newaxis, :, :]  # (1, 1, max_seq_len, d_k)
    return cos, sin


def rotate_half(x: np.ndarray) -> np.ndarray:
    """
    Rotates half the hidden dimensions of the input tensor: [-x_2, x_1].
    x shape: (..., d_k)
    """
    d_k = x.shape[-1]
    assert d_k % 2 == 0, f"Last dimension ({d_k}) must be even for rotate_half"
    x1 = x[..., :d_k // 2]
    x2 = x[..., d_k // 2:]
    return np.concatenate([-x2, x1], axis=-1)


def apply_rotary_emb(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, offset: int = 0) -> np.ndarray:
    """
    Applies Rotary Position Embedding (RoPE) to tensor x.
    Formula: x_rot = x * cos + rotate_half(x) * sin
    x shape: (..., T, d_k)
    cos, sin: shape (..., max_seq_len, d_k) or broadcastable
    offset: starting position index for slicing cos/sin
    """
    T = x.shape[-2]
    if offset + T > cos.shape[-2]:
        raise ValueError(
            f"RoPE position range [{offset}, {offset+T}) exceeds precomputed max_seq_len {cos.shape[-2]}"
        )
    c = cos[..., offset:offset + T, :]
    s = sin[..., offset:offset + T, :]

    if c.ndim > x.ndim:
        c = c.reshape(c.shape[-x.ndim:])
        s = s.reshape(s.shape[-x.ndim:])

    return (x * c) + (rotate_half(x) * s)


def backward_rotary_emb(dout: np.ndarray, cos: np.ndarray, sin: np.ndarray, offset: int = 0) -> np.ndarray:
    """
    Adjoint backward pass for Rotary Position Embedding (RoPE).
    Formula: dx = dout * cos - rotate_half(dout) * sin
    dout shape: same as x in apply_rotary_emb
    """
    T = dout.shape[-2]
    if offset + T > cos.shape[-2]:
        raise ValueError(
            f"RoPE position range [{offset}, {offset+T}) exceeds precomputed max_seq_len {cos.shape[-2]}"
        )
    c = cos[..., offset:offset + T, :]
    s = sin[..., offset:offset + T, :]

    if c.ndim > dout.ndim:
        c = c.reshape(c.shape[-dout.ndim:])
        s = s.reshape(s.shape[-dout.ndim:])

    return (dout * c) - (rotate_half(dout) * s)


class TiedLinear(Linear):
    """
    Linear layer sharing its weight matrix with an Embedding layer: Y = X @ W.T
    Used for Weight Tying between token embeddings and language model head.
    """
    def __init__(self, embedding: Embedding):
        super(Linear, self).__init__()
        self.d_in = embedding.d_model
        self.d_out = embedding.vocab_size
        self.has_bias = False
        self.params["W"] = embedding.params["W"]  # shape: (vocab_size, d_model)
        self.grads["W"] = embedding.grads["W"]    # shared gradient buffer
        self.embedding = embedding

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.cache["X"] = X
        # X: (..., d_in), W: (vocab_size, d_in), out: (..., vocab_size)
        return np.matmul(X, self.params["W"].T)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        X = self.cache["X"]
        orig_shape = X.shape
        X_2d = X.reshape(-1, self.d_in)
        grad_out_2d = grad_out.reshape(-1, self.d_out)

        # Gradient w.r.t W: grad_out_2d^T @ X_2d -> shape (vocab_size, d_in)
        # In-place accumulation into the shared gradient buffer:
        self.grads["W"] += np.matmul(grad_out_2d.T, X_2d)

        # Gradient w.r.t input X: grad_out_2d @ W -> shape (N, d_in)
        grad_X_2d = np.matmul(grad_out_2d, self.params["W"])
        return grad_X_2d.reshape(orig_shape)

