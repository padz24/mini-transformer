"""
Tier 1 Feature Coverage: R2 BPETokenizer Speed Optimization & Serialization.
Covers:
- Word-level caching & speed benchmark (< 0.2s for 80,000 characters)
- Serialization to vocab.json via save() and load()
- Lossless roundtrip encode/decode
"""

import os
import time
import json
import pytest
import numpy as np

from mini_transformer.tokenizer import BPETokenizer


class TestFeatureBPESpeedAndSerialization:
    """Verifies BPETokenizer speed optimization, caching, and serialization."""

    def test_bpe_encode_speed_under_0_2_seconds(self, corpus_80k_text, bpe_vocab_path):
        """BPETokenizer must encode 80,000 characters in under 0.2 seconds."""
        tokenizer = BPETokenizer.load(str(bpe_vocab_path))
        text_80k = corpus_80k_text[:80000]

        # Warm up cache with text
        t0 = time.perf_counter()
        encoded = tokenizer.encode(text_80k)
        elapsed = time.perf_counter() - t0

        assert len(encoded) > 0
        assert elapsed < 0.20, f"Encode time {elapsed:.4f}s exceeded 0.20s threshold"

    def test_bpe_save_and_load_vocab_json(self, tmp_path, bpe_vocab_path):
        """BPETokenizer must support saving and loading to vocab.json."""
        tok_orig = BPETokenizer.load(str(bpe_vocab_path))
        save_path = str(tmp_path / "vocab.json")

        tok_orig.save(save_path)
        assert os.path.exists(save_path), "vocab.json was not created by tokenizer.save()"

        # Verify it loads back cleanly
        tok_loaded = BPETokenizer.load(save_path)
        assert tok_loaded.vocab_size == tok_orig.vocab_size
        assert tok_loaded.merges == tok_orig.merges
        assert tok_loaded.unk_token == tok_orig.unk_token

        # Verify encoding equivalence
        sample = "ROMEO:\nLady, by yonder blessed moon I vow,"
        np.testing.assert_array_equal(tok_orig.encode(sample), tok_loaded.encode(sample))

    def test_bpe_lossless_roundtrip_reconstruction(self, corpus_80k_text, bpe_vocab_path):
        """BPETokenizer decode(encode(text)) == text must hold losslessly on corpus."""
        tokenizer = BPETokenizer.load(str(bpe_vocab_path))
        sample = corpus_80k_text[:5000]

        encoded = tokenizer.encode(sample)
        decoded = tokenizer.decode(encoded)

        assert decoded == sample, "Lossless reconstruction failed for BPE tokenizer"

    def test_bpe_cache_dictionary_attribute(self, bpe_vocab_path):
        """BPETokenizer must maintain a cache dictionary attribute."""
        tokenizer = BPETokenizer.load(str(bpe_vocab_path))
        assert hasattr(tokenizer, "cache"), "BPETokenizer must have 'cache' attribute"
        assert isinstance(tokenizer.cache, dict), "tokenizer.cache must be a dict"
