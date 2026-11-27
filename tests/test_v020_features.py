"""
Unit Tests for v0.2.0 Features:
1. RMSNorm forward & analytical backward pass with numerical gradient checking.
2. CosineAnnealingLR and StepLR schedulers.
3. Gradient clipping (norm & value).
4. Smart text sampling (Temperature, Top-K, Top-P, Greedy, Repetition Penalty).
5. Model Persistence: model.save() and MiniTransformer.load_pretrained().
6. KV-Cache generation vs. standard autoregressive generation equivalence.
"""

import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, "/root/mini-transformer")

from mini_transformer.layers import RMSNorm
from mini_transformer.model import MiniTransformer
from mini_transformer.tokenizer import CharacterTokenizer
from mini_transformer.optimizer import Adam, CosineAnnealingLR, StepLR
from mini_transformer.sampler import sample_next_token, generate


def compute_relative_error(a, b, eps=1e-8):
    return np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), eps)


def test_rmsnorm_gradcheck():
    print("Testing RMSNorm numerical gradient check...")
    np.random.seed(42)
    B, T, d_model = 2, 4, 8
    X = np.random.randn(B, T, d_model)
    norm = RMSNorm(d_model=d_model)
    norm.params["gamma"] = np.random.randn(d_model)
    h = 1e-5

    # Linear scalar projection loss: sum(out * grad_out)
    out = norm.forward(X)
    grad_out = np.random.randn(*out.shape)
    norm.zero_grad()
    grad_X_analytic = norm.backward(grad_out)
    grad_gamma_analytic = norm.grads["gamma"].copy()

    # Numerical grad for X
    grad_X_numeric = np.zeros_like(X)
    for b in range(B):
        for t in range(T):
            for d in range(d_model):
                orig = X[b, t, d]
                X[b, t, d] = orig + h
                l_plus = np.sum(norm.forward(X) * grad_out)
                X[b, t, d] = orig - h
                l_minus = np.sum(norm.forward(X) * grad_out)
                X[b, t, d] = orig
                grad_X_numeric[b, t, d] = (l_plus - l_minus) / (2 * h)

    err_X = compute_relative_error(grad_X_analytic, grad_X_numeric)
    assert err_X < 1e-6, f"RMSNorm grad_X failed check: err={err_X}"
    print(f"  ✓ RMSNorm input X relative error: {err_X:.2e} [PASSED]")

    # Numerical grad for gamma
    grad_gamma_numeric = np.zeros_like(norm.params["gamma"])
    for d in range(d_model):
        orig = norm.params["gamma"][d]
        norm.params["gamma"][d] = orig + h
        l_plus = np.sum(norm.forward(X) * grad_out)
        norm.params["gamma"][d] = orig - h
        l_minus = np.sum(norm.forward(X) * grad_out)
        norm.params["gamma"][d] = orig
        grad_gamma_numeric[d] = (l_plus - l_minus) / (2 * h)

    err_gamma = compute_relative_error(grad_gamma_analytic, grad_gamma_numeric)
    assert err_gamma < 1e-6, f"RMSNorm grad_gamma failed check: err={err_gamma}"
    print(f"  ✓ RMSNorm gamma relative error: {err_gamma:.2e} [PASSED]")


def test_lr_schedulers():
    print("Testing Learning Rate Schedulers...")
    dummy_param = np.zeros((2, 2))
    dummy_grad = np.zeros((2, 2))
    opt = Adam([("dummy", dummy_param, dummy_grad)], lr=1e-3)

    # 1. CosineAnnealingLR with warmup
    scheduler = CosineAnnealingLR(opt, total_steps=100, min_lr=1e-5, warmup_steps=10)
    lrs = [scheduler.step() for _ in range(100)]
    assert lrs[0] > 0.0, "First LR must be positive"
    assert lrs[9] >= 0.99e-3, "Warmup must reach near base_lr"
    assert lrs[-1] == 1e-5, "Final LR must reach min_lr floor"
    assert lrs[10] > lrs[50] > lrs[-1], "Cosine decay must be monotonic after warmup"
    print("  ✓ CosineAnnealingLR warmup and decay curve [PASSED]")

    # 2. StepLR
    opt2 = Adam([("dummy", dummy_param, dummy_grad)], lr=1e-2)
    step_sched = StepLR(opt2, step_size=20, gamma=0.5, min_lr=1e-4)
    step_lrs = [step_sched.step() for _ in range(60)]
    assert abs(step_lrs[0] - 1e-2) < 1e-7
    assert abs(step_lrs[20] - 0.5e-2) < 1e-7
    assert abs(step_lrs[40] - 0.25e-2) < 1e-7
    print("  ✓ StepLR factor decay [PASSED]")


def test_gradient_clipping():
    print("Testing Gradient Clipping...")
    p = np.zeros((10, 10))
    g = np.ones((10, 10)) * 5.0  # L2 norm is sqrt(100 * 25) = 50.0
    opt = Adam([("p", p, g)], lr=1e-3)

    orig_norm = opt.clip_grad_norm(max_norm=2.0)
    assert abs(orig_norm - 50.0) < 1e-5
    new_norm = np.linalg.norm(g)
    assert abs(new_norm - 2.0) < 1e-5, f"Norm clipping failed: {new_norm}"
    print(f"  ✓ Gradient norm clipping ({orig_norm:.1f} -> {new_norm:.1f}) [PASSED]")

    # Value clipping
    g2 = np.array([-10.0, -1.0, 0.0, 2.0, 15.0])
    opt2 = Adam([("p", p, g2)], lr=1e-3)
    opt2.clip_grad_value(3.0)
    assert np.all(g2 >= -3.0) and np.all(g2 <= 3.0), f"Value clipping failed: {g2}"
    print("  ✓ Gradient value clipping [-3.0, 3.0] [PASSED]")


def test_smart_sampling():
    print("Testing Smart Sampling (Temperature, Top-K, Top-P, Greedy)...")
    logits = np.array([1.0, 5.0, 2.0, 0.5, 4.0])

    # 1. Greedy (temp = 0.0)
    tok_greedy = sample_next_token(logits, temperature=0.0)
    assert tok_greedy == 1, f"Expected argmax index 1, got {tok_greedy}"
    print("  ✓ Greedy argmax decoding [PASSED]")

    # 2. Top-K = 1
    tok_top1 = sample_next_token(logits, temperature=1.0, top_k=1)
    assert tok_top1 == 1, f"Expected top-1 index 1, got {tok_top1}"
    print("  ✓ Top-K=1 deterministic filtering [PASSED]")

    # 3. Top-P = 0.5
    # For large logits[1]=5.0 vs others, top_p will isolate index 1
    tok_top_p = sample_next_token(logits, temperature=1.0, top_p=0.5)
    assert tok_top_p == 1, f"Expected top-P index 1, got {tok_top_p}"
    print("  ✓ Top-P nucleus filtering [PASSED]")

    # 4. Repetition penalty
    # Penalize index 1 heavily so index 4 wins
    tok_rep = sample_next_token(logits, temperature=0.0, repetition_penalty=10.0, token_history=[1, 1])
    assert tok_rep == 4, f"Expected index 4 after penalizing 1, got {tok_rep}"
    print("  ✓ Repetition penalty [PASSED]")


def test_model_persistence():
    print("Testing Model Persistence (Save & Load Pretrained)...")
    np.random.seed(42)
    tok = CharacterTokenizer("Hello, Mini-Transformer!")
    model = MiniTransformer(
        vocab_size=tok.vocab_size,
        block_size=16,
        n_layer=2,
        n_head=2,
        d_model=16,
        d_ff=32,
        norm_type="rmsnorm",
    )

    x = np.array([[tok.encode("Hell")]], dtype=np.int64).reshape(1, 4)
    orig_logits = model.forward(x)

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        tmp_path = f.name

    try:
        # Save model and tokenizer
        model.save(tmp_path, tokenizer=tok)

        # Load into brand new model instance using classmethod
        loaded_model, loaded_tok = MiniTransformer.load_pretrained(tmp_path)
        assert loaded_model.norm_type == "rmsnorm"
        assert loaded_tok.chars == tok.chars

        loaded_logits = loaded_model.forward(x)
        diff = np.max(np.abs(orig_logits - loaded_logits))
        assert diff < 1e-12, f"Persistence error: logits differ by {diff}"
        print(f"  ✓ Model save & load_pretrained verified (max diff: {diff:.2e}) [PASSED]")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_kv_cache_generation_equivalence():
    print("Testing KV-Cache Generation Equivalence...")
    np.random.seed(42)
    tok = CharacterTokenizer("abcdefghijklmnopqrstuvwxyz 0123456789")
    model = MiniTransformer(
        vocab_size=tok.vocab_size,
        block_size=32,
        n_layer=2,
        n_head=2,
        d_model=16,
        d_ff=32,
        norm_type="rmsnorm",
    )

    prompt = "abc"
    # Greedy generation with temperature=0.0: standard vs KV-cache must be 100% bit-exact!
    text_std = generate(model, tok, prompt=prompt, max_new_tokens=15, temperature=0.0, use_cache=False)
    text_kvc = generate(model, tok, prompt=prompt, max_new_tokens=15, temperature=0.0, use_cache=True)

    assert text_std == text_kvc, f"KV-Cache output mismatch:\nStd: '{text_std}'\nKVC: '{text_kvc}'"
    print(f"  ✓ KV-Cache text matched standard autoregression exactly: '{text_std}' [PASSED]")


def test_bpe_tokenizer():
    print("Testing BPE (Byte-Pair Encoding) Subword Tokenizer...")
    from mini_transformer.tokenizer import BPETokenizer
    corpus = "ROMEO: What lady is that, which doth enrich the hand of yonder knight? SERVANT: I know not, sir."
    bpe = BPETokenizer(vocab_size=60)
    bpe.train(corpus)

    # Encode and decode roundtrip
    encoded = bpe.encode(corpus)
    decoded = bpe.decode(encoded)
    assert decoded == corpus, f"BPE roundtrip failed:\nOriginal: {corpus}\nDecoded:  {decoded}"
    assert len(encoded) < len(corpus), f"Expected compression: {len(encoded)} vs {len(corpus)}"
    print(f"  ✓ BPE subword compression: {len(corpus)} chars -> {len(encoded)} tokens ({len(corpus)/len(encoded):.2f}x compression) [PASSED]")

    # Persistence
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tmp_bpe = f.name
    try:
        bpe.save(tmp_bpe)
        loaded_bpe = BPETokenizer.load(tmp_bpe)
        enc2 = loaded_bpe.encode("ROMEO: What lady")
        dec2 = loaded_bpe.decode(enc2)
        assert dec2 == "ROMEO: What lady"
        print("  ✓ BPE save and load from JSON [PASSED]")
    finally:
        if os.path.exists(tmp_bpe):
            os.remove(tmp_bpe)


if __name__ == "__main__":
    test_rmsnorm_gradcheck()
    test_lr_schedulers()
    test_gradient_clipping()
    test_smart_sampling()
    test_model_persistence()
    test_kv_cache_generation_equivalence()
    test_bpe_tokenizer()
    print("\n>>> ALL v0.2.0 UNIT TESTS PASSED WITH 100% SUCCESS! <<<")
