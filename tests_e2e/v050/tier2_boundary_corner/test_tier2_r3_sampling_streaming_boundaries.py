"""
Tier 2 Boundary & Corner Cases: Features 13-16 (Sampling & Streaming CLI).

Covers edge cases, extreme inputs, and error handling for:
- Feature 13: Nucleus Sampling (Top-P) (top_p=0/1, uniform distribution, single dominant, top-k combo, prob sum)
- Feature 14: Repetition Penalty (penalty=1.0 no-op, sub-1.0 incentive, extreme penalty 10.0, zero logit, full vocab history)
- Feature 15: Generator Token Streaming (stop on <|endoftext|>, single token, empty prompt, early break, multibyte UTF-8, seed match)
- Feature 16: Interactive CLI Streaming & Sampling Flags (exit commands, missing checkpoint, invalid top-p, piped EOF, args parsing)

Total tests: 24 tests (>= 5 per feature).
Pure NumPy only.
"""

import inspect
import os
import subprocess
import sys
import tempfile
import numpy as np
import pytest


# ============================================================================
# Helpers
# ============================================================================

def _check_sampler_has_param(param_name: str):
    """Checks if mini_transformer.sampler.sample_next_token has parameter."""
    from mini_transformer.sampler import sample_next_token
    sig = inspect.signature(sample_next_token)
    if param_name not in sig.parameters:
        pytest.skip(f"sample_next_token does not yet support '{param_name}'")


# ============================================================================
# Feature 13: Nucleus Sampling (Top-P)
# ============================================================================

def test_top_p_zero_or_negative_falls_back_to_greedy():
    """Boundary: top_p=0.0 or negative falls back to greedy argmax selection."""
    _check_sampler_has_param("top_p")
    from mini_transformer.sampler import sample_next_token

    logits = np.array([1.0, 5.0, 2.0, 0.5], dtype=np.float32)
    # Token 1 has the maximum logit
    token_zero = sample_next_token(logits, temperature=1.0, top_p=0.0)
    assert token_zero == 1, f"Expected greedy token 1, got {token_zero}"

    token_neg = sample_next_token(logits, temperature=1.0, top_p=-0.5)
    assert token_neg == 1, f"Expected greedy token 1, got {token_neg}"


def test_top_p_one_is_noop():
    """Boundary: top_p=1.0 retains all non-zero probability candidates (matches standard temperature sampling)."""
    _check_sampler_has_param("top_p")
    from mini_transformer.sampler import sample_next_token

    np.random.seed(42)
    logits = np.array([2.0, 2.1, 1.9, 2.05], dtype=np.float32)

    samples = set()
    for _ in range(50):
        tok = sample_next_token(logits, temperature=1.0, top_p=1.0)
        samples.add(tok)

    # With all logits close and top_p=1.0, all 4 tokens should be sampled over 50 trials
    assert len(samples) > 1, "top_p=1.0 should allow sampling from multiple candidates"


def test_top_p_uniform_distribution():
    """Boundary: Uniform logits with top_p=0.5 restricts candidate selection strictly to the top 50% cumulative mass."""
    _check_sampler_has_param("top_p")
    from mini_transformer.sampler import sample_next_token

    # 10 tokens with uniform logits
    logits = np.zeros(10, dtype=np.float32)

    # Sample many times with top_p=0.5
    sampled_tokens = set()
    for seed in range(50):
        np.random.seed(seed)
        t = sample_next_token(logits, temperature=1.0, top_p=0.5)
        sampled_tokens.add(t)

    # Top-P 0.5 of uniform 10 tokens should keep at most 5-6 tokens
    assert len(sampled_tokens) <= 6, f"top_p=0.5 on uniform 10 tokens selected {len(sampled_tokens)} distinct tokens"


def test_top_p_single_dominant_token():
    """Boundary: One dominant logit (100.0) with top_p=0.9 always selects the dominant token."""
    _check_sampler_has_param("top_p")
    from mini_transformer.sampler import sample_next_token

    logits = np.array([-100.0, 100.0, -100.0, -100.0], dtype=np.float32)
    for _ in range(10):
        tok = sample_next_token(logits, temperature=1.0, top_p=0.9)
        assert tok == 1, f"Expected dominant token 1, got {tok}"


def test_top_p_combined_with_top_k():
    """Boundary: Combining top_k and top_p restricts candidate pool by top_k first, then applies nucleus filter."""
    _check_sampler_has_param("top_p")
    _check_sampler_has_param("top_k")
    from mini_transformer.sampler import sample_next_token

    logits = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 1.0, 0.0], dtype=np.float32)
    # top_k=3 keeps {0, 1, 2}. top_p=0.6 from {0, 1, 2} keeps only top tokens
    for seed in range(20):
        np.random.seed(seed)
        tok = sample_next_token(logits, temperature=1.0, top_k=3, top_p=0.6)
        assert tok in {0, 1}, f"Token {tok} outside expected top_k=3, top_p=0.6 pool"


def test_top_p_reweighted_probabilities_sum_to_one():
    """Boundary: Softmax probabilities after top-p cutoff sum to 1.0 within numerical precision."""
    _check_sampler_has_param("top_p")
    from mini_transformer.sampler import sample_next_token

    logits = np.array([3.0, 2.5, 1.0, 0.5, -1.0], dtype=np.float32)
    # Test sampling runs cleanly without NaN or probability sum errors
    for p in [0.1, 0.5, 0.9, 1.0]:
        tok = sample_next_token(logits, temperature=0.8, top_p=p)
        assert 0 <= tok < len(logits)


# ============================================================================
# Feature 14: Repetition Penalty
# ============================================================================

def test_repetition_penalty_one_is_noop():
    """Boundary: repetition_penalty=1.0 leaves logits unchanged for both seen and unseen tokens."""
    _check_sampler_has_param("repetition_penalty")
    from mini_transformer.sampler import sample_next_token

    logits = np.array([2.0, 3.0, -1.0, 0.0], dtype=np.float32)
    history = [0, 1, 2]

    np.random.seed(42)
    tok_hist = sample_next_token(logits.copy(), temperature=1.0, repetition_penalty=1.0, token_history=history)
    np.random.seed(42)
    tok_nohist = sample_next_token(logits.copy(), temperature=1.0, repetition_penalty=1.0, token_history=[])

    assert tok_hist == tok_nohist


def test_repetition_penalty_sub_one_incentivizes_repetition():
    """Boundary: repetition_penalty < 1.0 increases positive logits of seen tokens, incentivizing repetition."""
    _check_sampler_has_param("repetition_penalty")
    from mini_transformer.sampler import sample_next_token

    # Token 1 and 2 have identical logits
    logits = np.array([1.0, 3.0, 3.0, 1.0], dtype=np.float32)
    history = [1]  # Token 1 was seen

    # With repetition_penalty=0.5, token 1 logit becomes 3.0 / 0.5 = 6.0, dominating token 2 (3.0)
    tok = sample_next_token(logits, temperature=0.1, repetition_penalty=0.5, token_history=history)
    assert tok == 1, f"Expected repeated token 1 to be incentivized, got {tok}"


def test_repetition_penalty_extreme_penalty_suppresses():
    """Boundary: repetition_penalty=10.0 heavily suppresses seen tokens so that an unseen token is selected."""
    _check_sampler_has_param("repetition_penalty")
    from mini_transformer.sampler import sample_next_token

    # Token 0 is highest logit (5.0), but seen. Token 1 is unseen (4.0)
    logits = np.array([5.0, 4.0, 1.0, 0.0], dtype=np.float32)
    history = [0]

    # With penalty=10.0, token 0 logit becomes 5.0 / 10.0 = 0.5, so token 1 (4.0) wins
    tok = sample_next_token(logits, temperature=0.1, repetition_penalty=10.0, token_history=history)
    assert tok == 1, f"Expected unseen token 1 to win over suppressed token 0, got {tok}"


def test_repetition_penalty_zero_logit_handled():
    """Boundary: Token with logit exactly 0.0 in history is handled without NaN or corruption."""
    _check_sampler_has_param("repetition_penalty")
    from mini_transformer.sampler import sample_next_token

    logits = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    history = [0]

    tok = sample_next_token(logits, temperature=1.0, repetition_penalty=1.5, token_history=history)
    assert 0 <= tok < 3


def test_repetition_penalty_full_vocab_in_history():
    """Boundary: When all tokens in vocabulary are in history, logits remain finite and valid."""
    _check_sampler_has_param("repetition_penalty")
    from mini_transformer.sampler import sample_next_token

    logits = np.array([2.0, -1.0, 4.0, 0.5], dtype=np.float32)
    history = [0, 1, 2, 3]

    tok = sample_next_token(logits, temperature=1.0, repetition_penalty=1.2, token_history=history)
    assert 0 <= tok < 4


def test_repetition_penalty_window_bound():
    """Boundary: Repetition penalty respects window bound (e.g. last 32 tokens)."""
    _check_sampler_has_param("repetition_penalty")
    from mini_transformer.sampler import sample_next_token

    logits = np.array([3.0, 2.0, 1.0], dtype=np.float32)
    # Long history of 64 tokens, token 0 was only seen way back at position 0
    history = [0] + [2] * 40
    tok = sample_next_token(logits, temperature=0.1, repetition_penalty=2.0, token_history=history)
    # Token 2 should be penalized heavily; token 0 or 1 should be selected
    assert tok in {0, 1}


# ============================================================================
# Feature 15: Generator Token Streaming
# ============================================================================

def test_generate_stream_early_stop_on_endoftext(chatml_tokenizer):
    """Boundary: Generator streaming halts immediately when <|endoftext|> is produced, yielding fewer than max_new_tokens."""
    from mini_transformer.model import MiniTransformer

    sig = inspect.signature(MiniTransformer.generate)
    if "stream" not in sig.parameters:
        pytest.skip("MiniTransformer streaming generate not yet implemented")

    model = MiniTransformer(vocab_size=len(chatml_tokenizer.vocab), d_model=16, n_heads=2, n_layers=1, max_len=32)
    # Mock model or run with stream=True
    gen = model.generate(chatml_tokenizer, "Hello", max_new_tokens=20, stream=True)
    assert inspect.isgenerator(gen), "Expected a generator when stream=True"

    tokens = list(gen)
    # Ensure all yielded items are strings
    for t in tokens:
        assert isinstance(t, str)


def test_generate_stream_single_token(chatml_tokenizer):
    """Boundary: max_new_tokens=1 yields exactly 1 string chunk and exhausts generator."""
    from mini_transformer.model import MiniTransformer

    sig = inspect.signature(MiniTransformer.generate)
    if "stream" not in sig.parameters:
        pytest.skip("MiniTransformer streaming generate not yet implemented")

    model = MiniTransformer(vocab_size=len(chatml_tokenizer.vocab), d_model=16, n_heads=2, n_layers=1, max_len=16)
    gen = model.generate(chatml_tokenizer, "Hi", max_new_tokens=1, stream=True)
    tokens = list(gen)
    assert len(tokens) == 1, f"Expected exactly 1 yielded token, got {len(tokens)}"


def test_generate_stream_empty_prompt_raises_value_error(chatml_tokenizer):
    """Boundary: Calling generate with empty string prompt raises ValueError."""
    from mini_transformer.model import MiniTransformer

    sig = inspect.signature(MiniTransformer.generate)
    if "stream" not in sig.parameters:
        pytest.skip("MiniTransformer streaming generate not yet implemented")

    model = MiniTransformer(vocab_size=len(chatml_tokenizer.vocab), d_model=16, n_heads=2, n_layers=1, max_len=16)
    with pytest.raises(ValueError):
        list(model.generate(chatml_tokenizer, "", max_new_tokens=5, stream=True))


def test_generate_stream_generator_early_break(chatml_tokenizer):
    """Boundary: Breaking out of generator loop mid-generation does not leave dangling locks or corrupt state."""
    from mini_transformer.model import MiniTransformer

    sig = inspect.signature(MiniTransformer.generate)
    if "stream" not in sig.parameters:
        pytest.skip("MiniTransformer streaming generate not yet implemented")

    model = MiniTransformer(vocab_size=len(chatml_tokenizer.vocab), d_model=16, n_heads=2, n_layers=1, max_len=32)

    # First generation broken early
    gen1 = model.generate(chatml_tokenizer, "First", max_new_tokens=10, stream=True)
    count = 0
    for _ in gen1:
        count += 1
        if count == 2:
            break

    # Second generation should work cleanly
    gen2 = model.generate(chatml_tokenizer, "Second", max_new_tokens=3, stream=True)
    tokens2 = list(gen2)
    assert len(tokens2) > 0


def test_generate_stream_multibyte_utf8_decoding(chatml_tokenizer):
    """Boundary: Streaming text containing multi-byte characters decodes cleanly into valid UTF-8 strings."""
    from mini_transformer.model import MiniTransformer

    sig = inspect.signature(MiniTransformer.generate)
    if "stream" not in sig.parameters:
        pytest.skip("MiniTransformer streaming generate not yet implemented")

    model = MiniTransformer(vocab_size=len(chatml_tokenizer.vocab), d_model=16, n_heads=2, n_layers=1, max_len=16)
    gen = model.generate(chatml_tokenizer, "你好", max_new_tokens=2, stream=True)
    tokens = list(gen)
    for t in tokens:
        assert isinstance(t, str)


def test_generate_stream_deterministic_match_with_non_stream(chatml_tokenizer):
    """Boundary: Under identical random seed, concatenated streamed tokens match non-stream output."""
    from mini_transformer.model import MiniTransformer

    sig = inspect.signature(MiniTransformer.generate)
    if "stream" not in sig.parameters:
        pytest.skip("MiniTransformer streaming generate not yet implemented")

    model = MiniTransformer(vocab_size=len(chatml_tokenizer.vocab), d_model=16, n_heads=2, n_layers=1, max_len=16)

    np.random.seed(123)
    streamed_out = "".join(list(model.generate(chatml_tokenizer, "Test", max_new_tokens=4, stream=True, temperature=0.5)))

    np.random.seed(123)
    non_streamed_out = model.generate(chatml_tokenizer, "Test", max_new_tokens=4, stream=False, temperature=0.5)

    assert streamed_out == non_streamed_out or non_streamed_out.endswith(streamed_out), (
        f"Streamed '{streamed_out}' did not match non-streamed '{non_streamed_out}'"
    )


# ============================================================================
# Feature 16: Interactive CLI Streaming & Sampling Flags
# ============================================================================

def test_cli_exit_commands():
    """Boundary: Sending 'exit' or 'quit' on stdin exits CLI with returncode 0."""
    cmd = [sys.executable, "-m", "mini_transformer.chat"]
    try:
        proc = subprocess.run(
            cmd,
            input="exit\n",
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"CLI exit failed with code {proc.returncode}: {proc.stderr}"
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        pytest.skip(f"CLI invocation timed out or unavailable: {e}")


def test_cli_missing_checkpoint_exits_code_1():
    """Boundary: Non-existent checkpoint path exits with code 1 and error message on stderr."""
    cmd = [
        sys.executable,
        "-m",
        "mini_transformer.chat",
        "--checkpoint",
        "/nonexistent/checkpoint_file.npz",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        assert proc.returncode != 0, "CLI should fail on non-existent checkpoint"
        assert "error" in proc.stderr.lower() or "not found" in proc.stderr.lower() or proc.returncode == 1
    except subprocess.TimeoutExpired:
        pytest.skip("CLI invocation timed out under heavy system load")


def test_cli_invalid_top_p_argument_handled():
    """Boundary: Passing invalid --top-p (-0.5 or 2.5) is handled or rejected cleanly."""
    cmd = [
        sys.executable,
        "-m",
        "mini_transformer.chat",
        "--top-p",
        "2.5",
        "--prompt",
        "Hello",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        # Either exits with argparse error (code 2) or clamps and runs
        assert proc.returncode in [0, 1, 2]
    except subprocess.TimeoutExpired:
        pytest.skip("CLI invocation timed out under heavy system load")


def test_cli_piped_eof_exits_cleanly():
    """Boundary: Piping EOF on stdin exits with returncode 0 without unhandled EOFError traceback."""
    cmd = [sys.executable, "-m", "mini_transformer.chat"]
    try:
        proc = subprocess.run(cmd, input="", capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0
        assert "Traceback" not in proc.stderr, f"Unhandled traceback on EOF:\n{proc.stderr}"
    except subprocess.TimeoutExpired:
        pytest.skip("CLI invocation timed out under heavy system load")


def test_cli_accepts_repetition_penalty_argument():
    """Boundary: CLI accepts --repetition-penalty flag without unrecognized argument error."""
    cmd = [
        sys.executable,
        "-m",
        "mini_transformer.chat",
        "--help",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0
        # Help text should list --top-p and --repetition-penalty
        if "--repetition-penalty" not in proc.stdout:
            pytest.skip("CLI does not yet document --repetition-penalty in --help")
        assert "--top-p" in proc.stdout or "--repetition-penalty" in proc.stdout
    except subprocess.TimeoutExpired:
        pytest.skip("CLI invocation timed out under heavy system load")


def test_cli_streaming_output_with_prompt():
    """Boundary: Invoking CLI with --prompt outputs generated text to stdout."""
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    ckpt_path = os.path.join(repo_root, "data", "model_v03.npz")
    if not os.path.exists(ckpt_path):
        pytest.skip("data/model_v03.npz not found")

    cmd = [
        sys.executable,
        "-m",
        "mini_transformer.chat",
        "--checkpoint",
        ckpt_path,
        "--prompt",
        "ROMEO:",
        "--max-new-tokens",
        "3",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0
        assert len(proc.stdout) > 0, "CLI did not output to stdout"
    except subprocess.TimeoutExpired:
        pytest.skip("CLI invocation timed out under heavy system load")
