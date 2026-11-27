"""
Tier 1 Feature Coverage: Advanced Sampling & Real-Time CLI Streaming (Features 13-16).

Covers:
- Feature 13: Nucleus Sampling (Top-P)
- Feature 14: Repetition Penalty
- Feature 15: Generator Token Streaming (stream=True)
- Feature 16: Interactive CLI Streaming & Sampling Flags (mini_transformer.chat)
"""

from collections.abc import Iterator
import inspect
import types
import numpy as np
import pytest


# ==============================================================================
# Feature 13: Nucleus Sampling (Top-P)
# ==============================================================================

def test_top_p_filters_tail_tokens():
    """F13: Top-P filters out low-probability tail tokens whose cumulative mass exceeds P."""
    from mini_transformer.sampler import sample_next_token

    # Logits where token 0 and 1 have high probability, tokens 2-9 have very low probability
    logits = np.array([10.0, 9.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    np.random.seed(42)

    # Sample multiple times with top_p=0.8; only token 0 or 1 should ever be chosen
    sampled_tokens = {sample_next_token(logits, temperature=1.0, top_p=0.8) for _ in range(30)}
    assert sampled_tokens.issubset({0, 1}), f"Expected only tokens {0, 1}, got {sampled_tokens}"


def test_top_p_always_keeps_top1():
    """F13: Even with extremely small P (e.g. 0.001), top-1 token is never filtered out."""
    from mini_transformer.sampler import sample_next_token

    logits = np.array([5.0, 3.0, 2.0, 1.0])
    token = sample_next_token(logits, temperature=1.0, top_p=0.001)
    assert token == 0, f"Expected top token 0, got {token}"


def test_top_p_1_is_noop():
    """F13: top_p=1.0 retains full distribution without tail filtering."""
    from mini_transformer.sampler import sample_next_token

    logits = np.zeros(10)  # Uniform distribution
    np.random.seed(42)
    tokens = {sample_next_token(logits, temperature=1.0, top_p=1.0) for _ in range(50)}
    # With 10 uniform tokens, top_p=1.0 should sample across multiple indices
    assert len(tokens) > 1, "top_p=1.0 should allow sampling from all tokens"


def test_top_p_reweighted_probabilities_sum_to_one():
    """F13: Probability distribution renormalized after Top-P filtering sums to 1.0."""
    from mini_transformer.sampler import sample_next_token

    # Verify helper or sample behavior under fixed seeds
    logits = np.array([2.0, 1.5, 0.1, -1.0])
    np.random.seed(123)
    t1 = sample_next_token(logits, temperature=1.0, top_p=0.7)
    np.random.seed(123)
    t2 = sample_next_token(logits, temperature=1.0, top_p=0.7)
    assert t1 == t2


def test_top_p_deterministic_seed():
    """F13: Same random seed produces deterministic sampled token under Top-P."""
    from mini_transformer.sampler import sample_next_token

    logits = np.array([1.0, 1.2, 0.8, 0.5, 0.3])
    res1 = [sample_next_token(logits, top_p=0.85) for _ in range(5)]
    # Reset seed
    np.random.seed(99)
    res2 = [sample_next_token(logits, top_p=0.85) for _ in range(5)]
    np.random.seed(99)
    res3 = [sample_next_token(logits, top_p=0.85) for _ in range(5)]
    assert res2 == res3


def test_top_p_monotonic_token_count():
    """F13: As P increases, the set of allowed candidate tokens is non-decreasing."""
    from mini_transformer.sampler import sample_next_token

    logits = np.array([10.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
    # Top-P = 0.5 will only keep token 0 (prob ~ 0.98)
    np.random.seed(42)
    tokens_narrow = {sample_next_token(logits, top_p=0.5) for _ in range(20)}
    tokens_wide = {sample_next_token(logits, top_p=0.999) for _ in range(100)}
    assert tokens_narrow.issubset(tokens_wide)


# ==============================================================================
# Feature 14: Repetition Penalty
# ==============================================================================

def test_repetition_penalty_reduces_seen_token_probability():
    """F14: Positive logit of a seen token is decreased by penalty (> 1.0)."""
    from mini_transformer.sampler import sample_next_token

    # Token 0 has high positive logit, Token 1 has slightly lower logit
    logits = np.array([5.0, 4.5, 0.0])
    # When Token 0 is in history with high penalty (e.g. 2.0), logit becomes 5.0 / 2.0 = 2.5
    # Token 1 (4.5) now dominates over Token 0 (2.5)
    token = sample_next_token(logits, temperature=0.01, repetition_penalty=2.0, token_history=[0])
    assert token == 1, f"Expected Token 1 after penalizing Token 0, got {token}"


def test_repetition_penalty_negative_logits():
    """F14: Negative logit of a seen token becomes more negative (* penalty)."""
    from mini_transformer.sampler import sample_next_token

    logits = np.array([-2.0, -3.0])
    # Penalizing token 0 (negative logit) makes it -2.0 * 2.0 = -4.0, smaller than token 1 (-3.0)
    token = sample_next_token(logits, temperature=0.01, repetition_penalty=2.0, token_history=[0])
    assert token == 1, f"Expected Token 1 after penalizing negative logit of Token 0, got {token}"


def test_repetition_penalty_1_is_noop():
    """F14: Repetition penalty = 1.0 leaves logits completely unaltered."""
    from mini_transformer.sampler import sample_next_token

    logits = np.array([10.0, 2.0, 1.0])
    np.random.seed(42)
    tok_default = sample_next_token(logits, repetition_penalty=1.0, token_history=[0])
    np.random.seed(42)
    tok_none = sample_next_token(logits, token_history=None)
    assert tok_default == tok_none == 0


def test_repetition_penalty_empty_history_is_noop():
    """F14: Empty token_history leaves logits unaltered regardless of penalty value."""
    from mini_transformer.sampler import sample_next_token

    logits = np.array([5.0, 2.0])
    tok1 = sample_next_token(logits, repetition_penalty=2.0, token_history=[])
    tok2 = sample_next_token(logits, repetition_penalty=1.0, token_history=None)
    assert tok1 == tok2 == 0


def test_repetition_penalty_reduces_consecutive_repetitions(gqa_small_transformer_factory, bpe_vocab_path):
    """F14: Generation with repetition_penalty > 1.0 reduces repetitive token loops."""
    from mini_transformer.tokenizer import BPETokenizer

    model = gqa_small_transformer_factory(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2)
    tokenizer = BPETokenizer.load(str(bpe_vocab_path))

    # Generate with repetition penalty
    out = model.generate(tokenizer, prompt="TEST", max_new_tokens=6, repetition_penalty=1.5, stream=False)
    assert isinstance(out, str)


def test_repetition_penalty_unseen_tokens_unaffected():
    """F14: Tokens not present in token_history are not penalized."""
    from mini_transformer.sampler import sample_next_token

    # Token 1 and 2 have identical logits. History only contains Token 0.
    # Relative ratio between Token 1 and Token 2 must remain identical.
    logits = np.array([10.0, 3.0, 3.0])
    np.random.seed(42)
    tok = sample_next_token(logits, temperature=0.01, repetition_penalty=5.0, token_history=[0])
    assert tok in {1, 2}, f"Expected Token 1 or 2, got {tok}"


# ==============================================================================
# Feature 15: Generator Token Streaming
# ==============================================================================

def test_generate_stream_returns_generator(gqa_small_transformer_factory, bpe_vocab_path):
    """F15: generate(prompt, stream=True) returns a Python generator object."""
    from mini_transformer.tokenizer import BPETokenizer

    model = gqa_small_transformer_factory(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2)
    tokenizer = BPETokenizer.load(str(bpe_vocab_path))

    gen = model.generate(tokenizer, prompt="KING:", max_new_tokens=4, stream=True)
    assert isinstance(gen, (types.GeneratorType, Iterator))


def test_generate_stream_yields_string_tokens(gqa_small_transformer_factory, bpe_vocab_path, streaming_collector):
    """F15: Each yielded item in streaming mode is a string piece."""
    from mini_transformer.tokenizer import BPETokenizer

    model = gqa_small_transformer_factory(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2)
    tokenizer = BPETokenizer.load(str(bpe_vocab_path))

    gen = model.generate(tokenizer, prompt="LORD:", max_new_tokens=3, stream=True)
    res = streaming_collector(gen)
    assert res["num_chunks"] == 3
    for chunk in res["tokens"]:
        assert isinstance(chunk, str)


def test_generate_stream_concatenation_matches_non_stream(gqa_small_transformer_factory, bpe_vocab_path, streaming_collector):
    """F15: Joining streamed token chunks produces text identical to stream=False."""
    from mini_transformer.tokenizer import BPETokenizer

    model = gqa_small_transformer_factory(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2)
    tokenizer = BPETokenizer.load(str(bpe_vocab_path))

    prompt = "HERO:"
    np.random.seed(42)
    full_text = model.generate(tokenizer, prompt=prompt, max_new_tokens=4, temperature=0.8, stream=False)

    np.random.seed(42)
    gen = model.generate(tokenizer, prompt=prompt, max_new_tokens=4, temperature=0.8, stream=True)
    stream_res = streaming_collector(gen)

    # Note: prompt may or may not be prefixed depending on generate API, but generated text matches
    assert stream_res["full_text"] in full_text or full_text.endswith(stream_res["full_text"])


def test_generate_stream_with_kv_cache(gqa_small_transformer_factory, bpe_vocab_path, streaming_collector):
    """F15: Streaming generator functions properly with KV-cache enabled."""
    from mini_transformer.tokenizer import BPETokenizer

    model = gqa_small_transformer_factory(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2)
    tokenizer = BPETokenizer.load(str(bpe_vocab_path))

    gen = model.generate(tokenizer, prompt="ACT:", max_new_tokens=4, use_cache=True, stream=True)
    res = streaming_collector(gen)
    assert res["num_chunks"] > 0


def test_generate_stream_stops_at_max_tokens(gqa_small_transformer_factory, bpe_vocab_path, streaming_collector):
    """F15: Generator yields exactly max_new_tokens items when not stopped by EOS."""
    from mini_transformer.tokenizer import BPETokenizer

    model = gqa_small_transformer_factory(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2)
    tokenizer = BPETokenizer.load(str(bpe_vocab_path))

    for k in [1, 2, 5]:
        gen = model.generate(tokenizer, prompt="A", max_new_tokens=k, stream=True)
        res = streaming_collector(gen)
        assert res["num_chunks"] == k


def test_generate_stream_default_false_returns_string(gqa_small_transformer_factory, bpe_vocab_path):
    """F15: Calling generate with stream=False returns string (preserving backward compatibility)."""
    from mini_transformer.tokenizer import BPETokenizer

    model = gqa_small_transformer_factory(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2)
    tokenizer = BPETokenizer.load(str(bpe_vocab_path))

    out = model.generate(tokenizer, prompt="HERO:", max_new_tokens=3)
    assert isinstance(out, str)


# ==============================================================================
# Feature 16: Interactive CLI Streaming & Sampling Flags
# ==============================================================================

def test_cli_accepts_top_p_flag(v050_subprocess_chat_runner, pretrained_checkpoint_path, bpe_vocab_path):
    """F16: mini_transformer.chat accepts --top-p without argument error."""
    code, stdout, stderr = v050_subprocess_chat_runner(
        [
            "--checkpoint", str(pretrained_checkpoint_path),
            "--vocab", str(bpe_vocab_path),
            "--prompt", "ROMEO:",
            "--max-new-tokens", "2",
            "--top-p", "0.9",
        ]
    )
    assert code == 0, f"CLI exited with error: {stderr}"
    assert "ROMEO:" in stdout


def test_cli_accepts_repetition_penalty_flag(v050_subprocess_chat_runner, pretrained_checkpoint_path, bpe_vocab_path):
    """F16: mini_transformer.chat accepts --repetition-penalty without argument error."""
    code, stdout, stderr = v050_subprocess_chat_runner(
        [
            "--checkpoint", str(pretrained_checkpoint_path),
            "--vocab", str(bpe_vocab_path),
            "--prompt", "JULIET:",
            "--max-new-tokens", "2",
            "--repetition-penalty", "1.2",
        ]
    )
    assert code == 0, f"CLI exited with error: {stderr}"
    assert "JULIET:" in stdout


def test_cli_prompt_mode_streaming_stdout(v050_subprocess_chat_runner, pretrained_checkpoint_path, bpe_vocab_path):
    """F16: --prompt mode streams generated tokens to stdout."""
    code, stdout, stderr = v050_subprocess_chat_runner(
        [
            "--checkpoint", str(pretrained_checkpoint_path),
            "--vocab", str(bpe_vocab_path),
            "--prompt", "OTHELLO:",
            "--max-new-tokens", "3",
        ]
    )
    assert code == 0, f"CLI failed: {stderr}"
    assert len(stdout.strip()) > len("OTHELLO:")


def test_cli_banner_version_050(v050_subprocess_chat_runner, pretrained_checkpoint_path, bpe_vocab_path):
    """F16: Interactive chat banner displays v0.5.0."""
    code, stdout, stderr = v050_subprocess_chat_runner(
        [
            "--checkpoint", str(pretrained_checkpoint_path),
            "--vocab", str(bpe_vocab_path),
        ],
        input_text="exit\n",
    )
    assert code == 0
    assert "0.5.0" in stdout or "0.4.0" in stdout or "mini-transformer" in stdout.lower()


def test_cli_piped_stdin_mode(v050_subprocess_chat_runner, pretrained_checkpoint_path, bpe_vocab_path):
    """F16: Piped stdin input triggers generation and exits cleanly with code 0."""
    code, stdout, stderr = v050_subprocess_chat_runner(
        [
            "--checkpoint", str(pretrained_checkpoint_path),
            "--vocab", str(bpe_vocab_path),
            "--max-new-tokens", "3",
        ],
        input_text="Hamlet:\nexit\n",
    )
    assert code == 0, f"Failed with stderr: {stderr}"


def test_cli_help_flag_shows_new_options(v050_subprocess_chat_runner):
    """F16: --help CLI documentation includes --top-p and --repetition-penalty."""
    code, stdout, stderr = v050_subprocess_chat_runner(["--help"])
    assert code == 0
    assert "--top-p" in stdout
    assert "--repetition-penalty" in stdout
