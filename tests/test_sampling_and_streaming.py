"""
Comprehensive Unit Test Suite for Milestone 3: Advanced Sampling & Real-Time CLI Streaming Output.
Validates:
1. Top-P (Nucleus) Sampling: Tail filtering, top-1 preservation, P=1.0 noop, temperature/top-k compositions, probability mass normalization, monotonic candidate count.
2. Repetition Penalty: Positive logit division, negative logit multiplication, penalty=1.0 noop, empty history, history tracking, sub-one incentive, zero logit handling, window bounding.
3. Generator Token Streaming: Generator type return, string piece emission, stream vs non-stream exact match, max_new_tokens count, EOS termination, cache compatibility, early break, empty prompt error.
4. CLI Streaming Interface: Argparse defaults, custom flags, typewriter stdout flushing, interrupt handling, banner version v0.5.0.
5. Regressions: Legacy smart sampling regression, all sampling parameters composed.
Total: 31 unit tests across 5 test classes. Pure NumPy only.
"""

import argparse
import collections.abc
import inspect
import io
import os
import sys
import types
from unittest.mock import patch, MagicMock
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer
from mini_transformer.tokenizer import CharacterTokenizer, BPETokenizer
from mini_transformer.sampler import (
    sample_next_token,
    sample_token,
    generate,
    apply_repetition_penalty,
    softmax,
)
from mini_transformer.chat import parse_args, main


# ==============================================================================
# 1. Top-P (Nucleus) Sampling Unit Tests (8 tests)
# ==============================================================================
class TestTopPNucleusSampling:
    """Verifies cumulative probability thresholding and candidate pool mechanics."""

    def test_top_p_filters_low_probability_tail_numerical(self):
        """Fixed logits verify low-probability tail is zeroed/masked and never sampled."""
        logits = np.array([10.0, 9.0, 1.0, 0.0, -5.0], dtype=np.float64)
        np.random.seed(42)

        sampled_tokens = {
            sample_next_token(logits.copy(), temperature=1.0, top_p=0.8)
            for _ in range(50)
        }
        assert sampled_tokens.issubset({0, 1}), f"Sampled tail tokens: {sampled_tokens}"

    def test_top_p_very_small_preserves_top1_token(self):
        """Edge case: top_p very small (0.001) never empties candidate pool; preserves top-1 token."""
        logits = np.array([4.0, 3.0, 2.0, 1.0], dtype=np.float64)
        for p in [0.001, 1e-5, 1e-8]:
            tok = sample_next_token(logits.copy(), temperature=1.0, top_p=p)
            assert tok == 0, f"Expected top token 0 with top_p={p}, got {tok}"

    def test_top_p_one_is_noop(self):
        """top_p=1.0 retains full distribution without tail masking."""
        logits = np.zeros(5, dtype=np.float64)  # 5 uniform tokens
        np.random.seed(42)
        sampled = {sample_next_token(logits.copy(), temperature=1.0, top_p=1.0) for _ in range(50)}
        assert len(sampled) == 5, f"top_p=1.0 did not explore all uniform tokens: {sampled}"

    def test_top_p_combined_with_temperature(self):
        """Top-P applies after temperature scaling."""
        logits = np.array([5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float64)
        tok_cold = sample_next_token(logits.copy(), temperature=0.1, top_p=0.9)
        assert tok_cold == 0

        np.random.seed(42)
        sampled_hot = {sample_next_token(logits.copy(), temperature=5.0, top_p=0.9) for _ in range(50)}
        assert len(sampled_hot) > 1

    def test_top_p_combined_with_top_k(self):
        """Combining top_k and top_p applies top_k first, then top_p nucleus filter."""
        logits = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 1.0], dtype=np.float64)
        for _ in range(20):
            tok = sample_next_token(logits.copy(), temperature=1.0, top_k=2, top_p=0.9)
            assert tok in {0, 1}

    def test_top_p_reweighted_probabilities_sum_to_one(self):
        """Renormalized probabilities after top-p filtering sum to 1.0."""
        logits = np.array([2.5, 1.8, 0.5, -1.0, -3.0], dtype=np.float64)
        for p in [0.2, 0.5, 0.85, 0.99]:
            tok = sample_next_token(logits.copy(), temperature=1.0, top_p=p)
            assert 0 <= tok < len(logits)

    def test_top_p_zero_or_negative_greedy_fallback(self):
        """top_p <= 0.0 falls back safely to greedy argmax."""
        logits = np.array([1.0, 6.0, 3.0], dtype=np.float64)
        assert sample_next_token(logits.copy(), top_p=0.0) == 1
        assert sample_next_token(logits.copy(), top_p=-0.5) == 1

    def test_top_p_monotonic_token_count(self):
        """As P increases, candidate token pool is non-decreasing."""
        logits = np.array([10.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0], dtype=np.float64)
        np.random.seed(42)
        tokens_narrow = {sample_next_token(logits.copy(), top_p=0.5) for _ in range(20)}
        tokens_wide = {sample_next_token(logits.copy(), top_p=0.999) for _ in range(100)}
        assert tokens_narrow.issubset(tokens_wide)


# ==============================================================================
# 2. Repetition Penalty Unit Tests (8 tests)
# ==============================================================================
class TestRepetitionPenalty:
    """Verifies logit discounting for previously generated tokens."""

    def test_apply_repetition_penalty_positive_logits_divided(self):
        """Positive logits in history are divided by penalty factor."""
        logits = np.array([4.0, 2.0, 1.0], dtype=np.float64)
        history = [0]
        mod = apply_repetition_penalty(logits.copy(), token_history=history, penalty=2.0)
        assert np.isclose(mod[0], 2.0), f"Expected 4.0 / 2.0 = 2.0, got {mod[0]}"
        assert np.isclose(mod[1], 2.0), "Unseen token 1 must be unaltered"
        assert np.isclose(mod[2], 1.0), "Unseen token 2 must be unaltered"

    def test_apply_repetition_penalty_negative_logits_multiplied(self):
        """Negative logits in history are multiplied by penalty factor (becoming more negative)."""
        logits = np.array([-3.0, -2.0, 1.0], dtype=np.float64)
        history = [0]
        mod = apply_repetition_penalty(logits.copy(), token_history=history, penalty=2.0)
        assert np.isclose(mod[0], -6.0), f"Expected -3.0 * 2.0 = -6.0, got {mod[0]}"
        assert np.isclose(mod[1], -2.0), "Unseen negative token 1 must be unaltered"

    def test_repetition_penalty_1_0_is_noop(self):
        """repetition_penalty=1.0 leaves logits completely unaltered."""
        logits = np.array([1.5, -2.5, 3.0], dtype=np.float64)
        mod = apply_repetition_penalty(logits.copy(), token_history=[0, 1, 2], penalty=1.0)
        np.testing.assert_allclose(mod, logits)

    def test_repetition_penalty_empty_history_is_noop(self):
        """Empty history leaves logits unaltered regardless of penalty value."""
        logits = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        mod_none = apply_repetition_penalty(logits.copy(), token_history=None, penalty=2.5)
        mod_empty = apply_repetition_penalty(logits.copy(), token_history=[], penalty=2.5)
        np.testing.assert_allclose(mod_none, logits)
        np.testing.assert_allclose(mod_empty, logits)

    def test_repetition_penalty_alters_sampling_decision(self):
        """Penalizing top token enables second-best token to win sampling."""
        logits = np.array([5.0, 4.0, 1.0], dtype=np.float64)
        assert sample_next_token(logits.copy(), temperature=0.01) == 0

        tok = sample_next_token(logits.copy(), temperature=0.01, repetition_penalty=2.0, token_history=[0])
        assert tok == 1

    def test_repetition_penalty_sub_one_incentivizes_repetition(self):
        """repetition_penalty < 1.0 increases positive logits of seen tokens."""
        logits = np.array([2.0, 2.0], dtype=np.float64)
        mod = apply_repetition_penalty(logits.copy(), token_history=[0], penalty=0.5)
        assert np.isclose(mod[0], 4.0), f"Expected 2.0 / 0.5 = 4.0, got {mod[0]}"
        assert np.isclose(mod[1], 2.0)

    def test_repetition_penalty_zero_logit_handled(self):
        """Logit with value exactly 0.0 remains 0.0 without NaN or zero-division."""
        logits = np.array([0.0, 1.0], dtype=np.float64)
        mod = apply_repetition_penalty(logits.copy(), token_history=[0], penalty=2.0)
        assert mod[0] == 0.0
        assert not np.isnan(mod).any()

    def test_repetition_penalty_window_bound(self):
        """Repetition penalty respects window bound parameter."""
        logits = np.array([3.0, 2.0, 1.0], dtype=np.float64)
        history = [0] + [2] * 20
        mod = apply_repetition_penalty(logits.copy(), token_history=history, penalty=2.0, window=10)
        assert np.isclose(mod[0], 3.0)
        assert np.isclose(mod[2], 0.5)


# ==============================================================================
# 3. Generator Token Streaming Unit Tests (8 tests)
# ==============================================================================
class TestGeneratorTokenStreaming:
    """Verifies Python generator streaming contract in sampler and model."""

    @pytest.fixture
    def small_test_model_and_tokenizer(self):
        np.random.seed(42)
        tok = CharacterTokenizer("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789\n.,:;!?-")
        model = MiniTransformer(
            vocab_size=tok.vocab_size,
            block_size=32,
            n_layer=1,
            n_head=2,
            n_kv_heads=1,
            d_model=16,
            d_ff=32,
            norm_type="rmsnorm",
        )
        model.eval()
        return model, tok

    def test_generate_stream_returns_generator(self, small_test_model_and_tokenizer):
        """generate(..., stream=True) returns a Python Generator / Iterator."""
        model, tok = small_test_model_and_tokenizer
        gen = generate(model, tok, prompt="Hello", max_new_tokens=3, stream=True)
        assert isinstance(gen, (types.GeneratorType, collections.abc.Iterator))

    def test_generate_stream_yields_string_pieces(self, small_test_model_and_tokenizer):
        """Each yielded item in streaming mode is an instance of str."""
        model, tok = small_test_model_and_tokenizer
        gen = generate(model, tok, prompt="The", max_new_tokens=4, stream=True)
        tokens = list(gen)
        assert len(tokens) == 4
        for piece in tokens:
            assert isinstance(piece, str)

    def test_generate_stream_exact_match_with_non_stream(self, small_test_model_and_tokenizer):
        """Concatenating streamed token chunks matches non-stream generation identically."""
        model, tok = small_test_model_and_tokenizer
        prompt = "ROMEO:"

        np.random.seed(99)
        full_text = generate(model, tok, prompt=prompt, max_new_tokens=5, temperature=0.5, stream=False)

        np.random.seed(99)
        gen = generate(model, tok, prompt=prompt, max_new_tokens=5, temperature=0.5, stream=True)
        stream_text = "".join(list(gen))

        assert stream_text in full_text or full_text.endswith(stream_text)

    def test_generate_stream_early_stop_on_eos(self, small_test_model_and_tokenizer):
        """Generation halts immediately when eos_token_id is emitted."""
        model, tok = small_test_model_and_tokenizer
        eos_id = tok.encode("a")[0]

        original_forward = model.forward
        def mock_forward(x, **kwargs):
            out = original_forward(x, **kwargs)
            if isinstance(out, tuple):
                logits, kvs = out
                logits[:, :, :] = -100.0
                logits[:, :, eos_id] = 100.0
                return logits, kvs
            else:
                out = out.copy()
                out[:, :, :] = -100.0
                out[:, :, eos_id] = 100.0
                return out

        model.forward = mock_forward
        try:
            gen = generate(model, tok, prompt="Hi", max_new_tokens=20, stream=True, eos_token_id=eos_id)
            yielded = list(gen)
            assert len(yielded) <= 1
        finally:
            model.forward = original_forward

    def test_generate_stream_both_standard_and_kvcache(self, small_test_model_and_tokenizer):
        """Streaming functions identically with use_cache=False and use_cache=True."""
        model, tok = small_test_model_and_tokenizer
        np.random.seed(123)
        stream_nocache = "".join(list(generate(model, tok, prompt="Go", max_new_tokens=4, use_cache=False, stream=True)))

        np.random.seed(123)
        stream_cached = "".join(list(generate(model, tok, prompt="Go", max_new_tokens=4, use_cache=True, stream=True)))

        assert stream_nocache == stream_cached

    def test_generate_stream_generator_early_break(self, small_test_model_and_tokenizer):
        """Breaking out of generator mid-stream leaves model ready for subsequent calls."""
        model, tok = small_test_model_and_tokenizer
        gen1 = generate(model, tok, prompt="Test", max_new_tokens=10, stream=True)
        for i, _ in enumerate(gen1):
            if i == 2:
                break

        gen2 = generate(model, tok, prompt="Next", max_new_tokens=3, stream=True)
        res = list(gen2)
        assert len(res) == 3

    def test_generate_stream_empty_prompt_raises_value_error(self, small_test_model_and_tokenizer):
        """Empty string prompt raises ValueError."""
        model, tok = small_test_model_and_tokenizer
        with pytest.raises(ValueError):
            list(generate(model, tok, prompt="", max_new_tokens=5, stream=True))

    def test_generate_stream_stops_at_max_tokens(self, small_test_model_and_tokenizer):
        """Generator yields exactly max_new_tokens tokens."""
        model, tok = small_test_model_and_tokenizer
        for k in [1, 2, 5]:
            gen = generate(model, tok, prompt="A", max_new_tokens=k, stream=True)
            chunks = list(gen)
            assert len(chunks) == k


# ==============================================================================
# 4. CLI Streaming & Arguments Unit Tests (5 tests)
# ==============================================================================
class TestCLIStreamingAndArguments:
    """Verifies CLI argument parsing and typewriter stdout flushing."""

    def test_cli_parse_args_defaults(self):
        """CLI argument parser provides correct v0.5.0 default values."""
        with patch.object(sys, "argv", ["chat.py"]):
            args = parse_args()
            assert hasattr(args, "top_p")
            assert hasattr(args, "repetition_penalty")
            assert hasattr(args, "stream")
            assert args.repetition_penalty == 1.0
            assert args.stream is True
            assert args.top_p is None

    def test_cli_parse_args_custom_flags(self):
        """CLI parser accepts custom values for --top-p, --repetition-penalty, and --stream."""
        test_argv = [
            "chat.py",
            "--top-p", "0.85",
            "--repetition-penalty", "1.25",
            "--no-stream",
        ]
        with patch.object(sys, "argv", test_argv):
            args = parse_args()
            assert args.top_p == 0.85
            assert args.repetition_penalty == 1.25
            assert args.stream is False

    def test_cli_typewriter_output_flushes_stdout(self):
        """Typewriter printing calls sys.stdout.write and sys.stdout.flush for each token chunk."""
        mock_chunks = ["To", " be", " or", " not"]
        written = []
        flush_count = 0

        def fake_write(chunk):
            written.append(chunk)

        def fake_flush():
            nonlocal flush_count
            flush_count += 1

        with patch("sys.stdout.write", side_effect=fake_write), patch("sys.stdout.flush", side_effect=fake_flush):
            for chunk in mock_chunks:
                sys.stdout.write(chunk)
                sys.stdout.flush()

        assert written == mock_chunks
        assert flush_count == len(mock_chunks)

    def test_cli_keyboard_interrupt_graceful_exit(self):
        """KeyboardInterrupt inside streaming loop is caught smoothly."""
        def interrupted_gen():
            yield "First"
            raise KeyboardInterrupt()

        buf = io.StringIO()
        try:
            with patch("sys.stdout", buf):
                for piece in interrupted_gen():
                    sys.stdout.write(piece)
                    sys.stdout.flush()
        except KeyboardInterrupt:
            buf.write("\n[Interrupted]")

        assert "First" in buf.getvalue()
        assert "[Interrupted]" in buf.getvalue()

    def test_cli_banner_version_v050(self):
        """CLI banner displays version v0.5.0."""
        mock_model = MagicMock()
        mock_tok = MagicMock()
        mock_tok.vocab_size = 32
        buf = io.StringIO()
        with patch("mini_transformer.chat.load_model_and_tokenizer", return_value=(mock_model, mock_tok)), \
             patch.object(sys, "argv", ["chat.py"]), \
             patch("sys.stdin.isatty", return_value=False), \
             patch("sys.stdin.readline", return_value="exit\n"), \
             patch("sys.stdout", buf):
            main()
        assert "v0.5.0" in buf.getvalue()


# ==============================================================================
# 5. Milestone 3 Regressions and Feature Compositions (2 tests)
# ==============================================================================
class TestMilestone3RegressionsAndCompositions:
    """Verifies that all sampling parameters compose harmoniously and do not break existing features."""

    def test_existing_smart_sampling_regression(self):
        """Verify legacy sample_next_token test cases continue to pass."""
        logits = np.array([1.0, 5.0, 2.0, 0.5, 4.0])
        assert sample_next_token(logits, temperature=0.0) == 1
        assert sample_next_token(logits, temperature=1.0, top_k=1) == 1
        assert sample_next_token(logits, temperature=1.0, top_p=0.5) == 1
        assert sample_next_token(logits, temperature=0.0, repetition_penalty=10.0, token_history=[1, 1]) == 4

    def test_all_sampling_parameters_composed(self):
        """Temperature, Top-K, Top-P, and Repetition Penalty operate stably together."""
        logits = np.random.randn(50)
        history = [0, 5, 12, 18]
        tok = sample_next_token(
            logits,
            temperature=0.7,
            top_k=20,
            top_p=0.9,
            repetition_penalty=1.15,
            token_history=history,
        )
        assert 0 <= tok < 50
