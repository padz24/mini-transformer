"""
Rigorous Numerical Gradient Checking Test.
Directly fulfills Tahap 4 of AGENT.md:
"Validasi Gradien (Wajib di NumPy): Lakukan gradient checking numerik
(menggeser bobot sebesar 0.0001 dan membandingkan perubahan loss dengan hasil rumus backward() Anda)
untuk memastikan tidak ada salah rumus turunan matriks."
"""

import sys
import numpy as np

sys.path.insert(0, "/root/mini-transformer")

from mini_transformer.layers import Linear, LayerNorm, FeedForward, Embedding
from mini_transformer.attention import CausalSelfAttention
from mini_transformer.block import TransformerBlock
from mini_transformer.model import MiniTransformer
from mini_transformer.loss import CrossEntropyLoss


def compute_relative_error(grad_analytic, grad_numeric, eps=1e-8):
    """
    Computes standard relative error metric:
    ||grad_analytic - grad_numeric|| / max(||grad_analytic|| + ||grad_numeric||, eps)
    """
    diff = np.linalg.norm(grad_analytic - grad_numeric)
    denom = max(np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric), eps)
    return diff / denom


def test_gradcheck_linear():
    print("Checking Linear Layer Gradients...")
    np.random.seed(42)
    B, T, d_in, d_out = 2, 3, 4, 5
    X = np.random.randn(B, T, d_in)
    linear = Linear(d_in, d_out, bias=True)

    # Target loss: scalar sum of output squared * 0.5
    h = 1e-5

    # Analytical gradient
    out = linear.forward(X)
    loss = 0.5 * np.sum(out ** 2)
    grad_out = out.copy()  # d(0.5 * out^2) / dout = out
    linear.zero_grad()
    grad_X_analytic = linear.backward(grad_out)
    grad_W_analytic = linear.grads["W"].copy()
    grad_b_analytic = linear.grads["b"].copy()

    # Numerical gradient for W
    grad_W_numeric = np.zeros_like(linear.params["W"])
    for i in range(d_in):
        for j in range(d_out):
            orig = linear.params["W"][i, j]
            linear.params["W"][i, j] = orig + h
            l_plus = 0.5 * np.sum(linear.forward(X) ** 2)
            linear.params["W"][i, j] = orig - h
            l_minus = 0.5 * np.sum(linear.forward(X) ** 2)
            linear.params["W"][i, j] = orig
            grad_W_numeric[i, j] = (l_plus - l_minus) / (2 * h)

    err_W = compute_relative_error(grad_W_analytic, grad_W_numeric)
    assert err_W < 1e-6, f"Linear W grad check failed: err={err_W}"
    print(f"  Linear W relative error: {err_W:.2e} [OK]")

    # Numerical gradient for b
    grad_b_numeric = np.zeros_like(linear.params["b"])
    for j in range(d_out):
        orig = linear.params["b"][j]
        linear.params["b"][j] = orig + h
        l_plus = 0.5 * np.sum(linear.forward(X) ** 2)
        linear.params["b"][j] = orig - h
        l_minus = 0.5 * np.sum(linear.forward(X) ** 2)
        linear.params["b"][j] = orig
        grad_b_numeric[j] = (l_plus - l_minus) / (2 * h)

    err_b = compute_relative_error(grad_b_analytic, grad_b_numeric)
    assert err_b < 1e-6, f"Linear b grad check failed: err={err_b}"
    print(f"  Linear b relative error: {err_b:.2e} [OK]")

    # Numerical gradient for X
    grad_X_numeric = np.zeros_like(X)
    for b in range(B):
        for t in range(T):
            for d in range(d_in):
                orig = X[b, t, d]
                X[b, t, d] = orig + h
                l_plus = 0.5 * np.sum(linear.forward(X) ** 2)
                X[b, t, d] = orig - h
                l_minus = 0.5 * np.sum(linear.forward(X) ** 2)
                X[b, t, d] = orig
                grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

    err_X = compute_relative_error(grad_X_analytic, grad_X_numeric)
    assert err_X < 1e-6, f"Linear X grad check failed: err={err_X}"
    print(f"  Linear X relative error: {err_X:.2e} [OK]")


def test_gradcheck_layernorm():
    print("Checking LayerNorm Gradients...")
    np.random.seed(42)
    B, T, d_model = 2, 3, 4
    X = np.random.randn(B, T, d_model)
    ln = LayerNorm(d_model)
    h = 1e-5

    # Forward & analytical backward
    out = ln.forward(X)
    loss = 0.5 * np.sum(out ** 2)
    grad_out = out.copy()
    ln.zero_grad()
    grad_X_analytic = ln.backward(grad_out)
    grad_gamma_analytic = ln.grads["gamma"].copy()
    grad_beta_analytic = ln.grads["beta"].copy()

    # Numerical gradient for X
    grad_X_numeric = np.zeros_like(X)
    for b in range(B):
        for t in range(T):
            for d in range(d_model):
                orig = X[b, t, d]
                X[b, t, d] = orig + h
                l_plus = 0.5 * np.sum(ln.forward(X) ** 2)
                X[b, t, d] = orig - h
                l_minus = 0.5 * np.sum(ln.forward(X) ** 2)
                X[b, t, d] = orig
                grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

    err_X = compute_relative_error(grad_X_analytic, grad_X_numeric)
    assert err_X < 1e-6, f"LayerNorm X grad check failed: err={err_X}"
    print(f"  LayerNorm X relative error: {err_X:.2e} [OK]")

    # Numerical gradient for gamma
    grad_gamma_numeric = np.zeros_like(ln.params["gamma"])
    for d in range(d_model):
        orig = ln.params["gamma"][d]
        ln.params["gamma"][d] = orig + h
        l_plus = 0.5 * np.sum(ln.forward(X) ** 2)
        ln.params["gamma"][d] = orig - h
        l_minus = 0.5 * np.sum(ln.forward(X) ** 2)
        ln.params["gamma"][d] = orig
        grad_gamma_numeric[d] = (l_plus - l_minus) / (2 * h)

    err_gamma = compute_relative_error(grad_gamma_analytic, grad_gamma_numeric)
    assert err_gamma < 1e-6, f"LayerNorm gamma grad check failed: err={err_gamma}"
    print(f"  LayerNorm gamma relative error: {err_gamma:.2e} [OK]")


def test_gradcheck_causal_self_attention():
    print("Checking Causal Self-Attention Gradients...")
    np.random.seed(42)
    B, T, d_model, n_heads = 2, 4, 8, 2
    X = np.random.randn(B, T, d_model)
    attn = CausalSelfAttention(d_model, n_heads=n_heads, bias=False)
    h = 1e-5

    out = attn.forward(X)
    grad_out = np.random.randn(*out.shape)
    attn.zero_grad()
    grad_X_analytic = attn.backward(grad_out)

    # Numerical check w.r.t input X
    grad_X_numeric = np.zeros_like(X)
    for b in range(B):
        for t in range(T):
            for d in range(d_model):
                orig = X[b, t, d]
                X[b, t, d] = orig + h
                l_plus = np.sum(attn.forward(X) * grad_out)
                X[b, t, d] = orig - h
                l_minus = np.sum(attn.forward(X) * grad_out)
                X[b, t, d] = orig
                grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

    err_X = compute_relative_error(grad_X_analytic, grad_X_numeric)
    assert err_X < 1e-5, f"Attention X grad check failed: err={err_X}"
    print(f"  CausalSelfAttention X relative error: {err_X:.2e} [OK]")


def test_gradcheck_transformer_block():
    print("Checking TransformerBlock Gradients...")
    np.random.seed(42)
    B, T, d_model = 2, 3, 8
    X = np.random.randn(B, T, d_model)
    block = TransformerBlock(d_model, n_heads=2, d_ff=16, activation="relu")
    h = 1e-5

    out = block.forward(X)
    grad_out = np.random.randn(*out.shape)
    block.zero_grad()
    grad_X_analytic = block.backward(grad_out)

    grad_X_numeric = np.zeros_like(X)
    for b in range(B):
        for t in range(T):
            for d in range(d_model):
                orig = X[b, t, d]
                X[b, t, d] = orig + h
                l_plus = np.sum(block.forward(X) * grad_out)
                X[b, t, d] = orig - h
                l_minus = np.sum(block.forward(X) * grad_out)
                X[b, t, d] = orig
                grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

    err_X = compute_relative_error(grad_X_analytic, grad_X_numeric)
    assert err_X < 1e-5, f"TransformerBlock X grad check failed: err={err_X}"
    print(f"  TransformerBlock X relative error: {err_X:.2e} [OK]")


def test_gradcheck_full_model_loss():
    print("Checking Full MiniTransformer End-to-End Gradients w.r.t Loss...")
    np.random.seed(42)
    vocab_size = 8
    block_size = 6
    B, T = 2, 4
    d_model = 8

    model = MiniTransformer(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=1,
        n_head=2,
        d_model=d_model,
        d_ff=16,
        activation="relu",
    )
    loss_fn = CrossEntropyLoss()

    X = np.random.randint(0, vocab_size, size=(B, T))
    Y = np.random.randint(0, vocab_size, size=(B, T))

    # Analytical forward & backward
    logits = model.forward(X)
    loss = loss_fn.forward(logits, Y)
    grad_logits = loss_fn.backward()
    model.zero_grad()
    model.backward(grad_logits)

    # Pick sample parameter to check (e.g., lm_head.W)
    param = model.lm_head.params["W"]
    grad_analytic = model.lm_head.grads["W"].copy()
    h = 1e-5

    grad_numeric = np.zeros_like(param)
    for i in range(param.shape[0]):
        for j in range(param.shape[1]):
            orig = param[i, j]
            param[i, j] = orig + h
            l_plus = loss_fn.forward(model.forward(X), Y)
            param[i, j] = orig - h
            l_minus = loss_fn.forward(model.forward(X), Y)
            param[i, j] = orig
            grad_numeric[i, j] = (l_plus - l_minus) / (2 * h)

    err = compute_relative_error(grad_analytic, grad_numeric)
    assert err < 1e-5, f"End-to-End lm_head.W grad check failed: err={err}"
    print(f"  End-to-End LM Head W relative error: {err:.2e} [OK]")

    # Check token embedding parameter tok_emb.W
    param_emb = model.tok_emb.params["W"]
    grad_emb_analytic = model.tok_emb.grads["W"].copy()
    grad_emb_numeric = np.zeros_like(param_emb)
    for i in range(param_emb.shape[0]):
        for j in range(param_emb.shape[1]):
            orig = param_emb[i, j]
            param_emb[i, j] = orig + h
            l_plus = loss_fn.forward(model.forward(X), Y)
            param_emb[i, j] = orig - h
            l_minus = loss_fn.forward(model.forward(X), Y)
            param_emb[i, j] = orig
            grad_emb_numeric[i, j] = (l_plus - l_minus) / (2 * h)

    err_emb = compute_relative_error(grad_emb_analytic, grad_emb_numeric)
    assert err_emb < 1e-5, f"End-to-End tok_emb.W grad check failed: err={err_emb}"
    print(f"  End-to-End Token Embedding W relative error: {err_emb:.2e} [OK]")


def test_gradcheck_modern_mini_transformer():
    """
    End-to-end full model numerical gradient check of MiniTransformer
    configured with modern architecture components:
    - SwiGLU activation (Gated FFN)
    - Rotary Positional Embeddings (RoPE)
    - Weight Tying (tok_emb and lm_head parameter sharing)
    - RMSNorm
    Checked w.r.t CrossEntropyLoss (< 1e-5).
    """
    print("Checking Modern MiniTransformer (SwiGLU + RoPE + Weight Tying) End-to-End Gradients...")
    np.random.seed(42)
    vocab_size = 8
    block_size = 6
    B, T = 2, 4
    d_model = 8
    d_ff = 16

    model = MiniTransformer(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=1,
        n_head=2,
        d_model=d_model,
        d_ff=d_ff,
        activation="swiglu",
        norm_type="rmsnorm",
        use_rope=True,
        tie_weights=True,
    )
    loss_fn = CrossEntropyLoss()

    X = np.random.randint(0, vocab_size, size=(B, T))
    Y = np.random.randint(0, vocab_size, size=(B, T))

    # Analytical forward & backward
    logits = model.forward(X)
    loss = loss_fn.forward(logits, Y)
    grad_logits = loss_fn.backward()
    model.zero_grad()
    model.backward(grad_logits)

    h = 1e-5

    # 1. Tied Embedding Matrix (shared between tok_emb and lm_head)
    param_tied = model.tok_emb.params["W"]
    grad_tied_analytic = model.tok_emb.grads["W"].copy()
    grad_tied_numeric = np.zeros_like(param_tied)
    for v in range(vocab_size):
        for d in range(d_model):
            orig = param_tied[v, d]
            param_tied[v, d] = orig + h
            l_plus = loss_fn.forward(model.forward(X), Y)
            param_tied[v, d] = orig - h
            l_minus = loss_fn.forward(model.forward(X), Y)
            param_tied[v, d] = orig
            grad_tied_numeric[v, d] = (l_plus - l_minus) / (2 * h)

    err_tied = compute_relative_error(grad_tied_analytic, grad_tied_numeric)
    assert err_tied < 1e-5, f"Modern MiniTransformer Tied W grad check failed: err={err_tied}"
    print(f"  Modern MiniTransformer Tied W relative error: {err_tied:.2e} [OK]")

    # 2. Attention Q Projection Weight with RoPE
    param_q = model.blocks[0].attn.q_proj.params["W"]
    grad_q_analytic = model.blocks[0].attn.q_proj.grads["W"].copy()
    grad_q_numeric = np.zeros_like(param_q)
    for i in range(param_q.shape[0]):
        for j in range(param_q.shape[1]):
            orig = param_q[i, j]
            param_q[i, j] = orig + h
            l_plus = loss_fn.forward(model.forward(X), Y)
            param_q[i, j] = orig - h
            l_minus = loss_fn.forward(model.forward(X), Y)
            param_q[i, j] = orig
            grad_q_numeric[i, j] = (l_plus - l_minus) / (2 * h)

    err_q = compute_relative_error(grad_q_analytic, grad_q_numeric)
    assert err_q < 1e-5, f"Modern MiniTransformer Attention Q grad check failed: err={err_q}"
    print(f"  Modern MiniTransformer Attention Q relative error: {err_q:.2e} [OK]")

    # 3. SwiGLU W_down Weight
    param_down = model.blocks[0].ffn.w_down.params["W"]
    grad_down_analytic = model.blocks[0].ffn.w_down.grads["W"].copy()
    grad_down_numeric = np.zeros_like(param_down)
    for i in range(param_down.shape[0]):
        for j in range(param_down.shape[1]):
            orig = param_down[i, j]
            param_down[i, j] = orig + h
            l_plus = loss_fn.forward(model.forward(X), Y)
            param_down[i, j] = orig - h
            l_minus = loss_fn.forward(model.forward(X), Y)
            param_down[i, j] = orig
            grad_down_numeric[i, j] = (l_plus - l_minus) / (2 * h)

    err_down = compute_relative_error(grad_down_analytic, grad_down_numeric)
    assert err_down < 1e-5, f"Modern MiniTransformer SwiGLU W_down grad check failed: err={err_down}"
    print(f"  Modern MiniTransformer SwiGLU W_down relative error: {err_down:.2e} [OK]")

    # 4. SwiGLU W_gate Weight
    param_gate = model.blocks[0].ffn.w_gate.params["W"]
    grad_gate_analytic = model.blocks[0].ffn.w_gate.grads["W"].copy()
    grad_gate_numeric = np.zeros_like(param_gate)
    for i in range(param_gate.shape[0]):
        for j in range(param_gate.shape[1]):
            orig = param_gate[i, j]
            param_gate[i, j] = orig + h
            l_plus = loss_fn.forward(model.forward(X), Y)
            param_gate[i, j] = orig - h
            l_minus = loss_fn.forward(model.forward(X), Y)
            param_gate[i, j] = orig
            grad_gate_numeric[i, j] = (l_plus - l_minus) / (2 * h)

    err_gate = compute_relative_error(grad_gate_analytic, grad_gate_numeric)
    assert err_gate < 1e-5, f"Modern MiniTransformer SwiGLU W_gate grad check failed: err={err_gate}"
    print(f"  Modern MiniTransformer SwiGLU W_gate relative error: {err_gate:.2e} [OK]")


if __name__ == "__main__":
    test_gradcheck_linear()
    test_gradcheck_layernorm()
    test_gradcheck_causal_self_attention()
    test_gradcheck_transformer_block()
    test_gradcheck_full_model_loss()
    test_gradcheck_modern_mini_transformer()
    print("\n>>> ALL NUMERICAL GRADIENT CHECKS PASSED WITH EXCELLENT PRECISION! <<<")
