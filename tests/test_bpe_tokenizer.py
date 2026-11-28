"""
Unit and integration tests for Byte-Pair Encoding (BPE) Tokenizer (Milestone M2 / Requirement R1).
Validates:
1. Pure Python/NumPy BPE training & vocabulary bounds (512 - 1024).
2. Deterministic merge sorting (-frequency, pair).
3. Lossless roundtrip encoding/decoding on known text.
4. Clean unknown character/token handling (<unk> / errors without silent drops).
5. Serialization to/from dictionary and JSON.
6. Integration with MiniTransformer (model.save, load_pretrained, training step, generation with KV-cache).
"""

import os
import tempfile
import numpy as np
import pytest

from mini_transformer.tokenizer import BPETokenizer, CharacterTokenizer, create_batches
from mini_transformer.model import MiniTransformer
from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.optimizer import Adam


from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CORPUS_PATH = str(_DATA_DIR / "input.txt")
CACHED_VOCAB_PATH = str(_DATA_DIR / "vocab_bpe.json")


@pytest.fixture(scope="module")
def corpus_text():
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def bpe_512(corpus_text):
    """Loads cached BPE tokenizer (or trains if not present)."""
    if os.path.exists(CACHED_VOCAB_PATH):
        return BPETokenizer.load(CACHED_VOCAB_PATH)
    tok = BPETokenizer(vocab_size=512)
    tok.train(corpus_text)
    tok.save(CACHED_VOCAB_PATH)
    return tok


class TestBPETrainingAndVocab:
    """Tests covering BPE training and vocabulary specifications (Tier 1 & Tier 2)."""

    def test_vocab_size_within_specification_bounds(self, bpe_512):
        """BPE vocabulary size on data/input.txt must be between 512 and 1024."""
        assert 512 <= bpe_512.vocab_size <= 1024, (
            f"Vocab size {bpe_512.vocab_size} outside required [512, 1024] range."
        )

    def test_cached_vocab_file_integrity(self):
        """data/vocab_bpe.json must exist and load into a valid BPETokenizer."""
        assert os.path.exists(CACHED_VOCAB_PATH), f"Missing cached vocab at {CACHED_VOCAB_PATH}"
        tok = BPETokenizer.load(CACHED_VOCAB_PATH)
        assert tok.vocab_size == 512
        assert len(tok.merges) > 0
        assert tok.unk_token == "<unk>"

    def test_training_on_subcorpus_reaches_exact_target(self, corpus_text):
        """Training with arbitrary target vocab size reaches exact target."""
        subcorpus = corpus_text[:10000]
        target_size = 128
        tok = BPETokenizer(vocab_size=target_size)
        tok.train(subcorpus)
        assert tok.vocab_size == target_size, (
            f"Expected exact target {target_size}, got {tok.vocab_size}"
        )

    def test_deterministic_merge_sorting(self):
        """Merges must be selected deterministically using (-frequency, pair) tie-breaking."""
        # Construct synthetic text where pairs ('a', 'b') and ('c', 'd') have the exact same count
        text = "ab cd ab cd ab cd"
        tok1 = BPETokenizer(vocab_size=20)
        tok1.train(text)
        tok2 = BPETokenizer(vocab_size=20)
        tok2.train(text)

        # Both runs must have identical merges in identical rank order
        assert tok1.merges == tok2.merges
        assert tok1.merge_ranks == tok2.merge_ranks
        assert list(tok1.merges.keys()) == list(tok2.merges.keys())

    def test_subword_compression_ratio(self, bpe_512, corpus_text):
        """BPE tokenizer must achieve significant compression (>= 2.0x) over raw characters."""
        sample = corpus_text[:2000]
        encoded = bpe_512.encode(sample)
        compression = len(sample) / len(encoded)
        assert compression >= 2.0, f"Compression ratio {compression:.2f}x is below expected 2.0x"

    def test_vocab_size_smaller_than_base_chars_boundary(self):
        """If target_vocab_size <= base chars, tokenizer stops without crash."""
        text = "abcdefghijklmnopqrstuvwxyz"
        tok = BPETokenizer(vocab_size=10)  # 26 chars + 1 unk > 10
        tok.train(text)
        # Should contain all base characters + unk, 0 merges
        assert tok.vocab_size == 27
        assert len(tok.merges) == 0


class TestBPELosslessEncodeDecode:
    """Tests covering lossless roundtrip and text reconstruction (Tier 1 & Tier 2)."""

    def test_lossless_roundtrip_corpus_sample(self, bpe_512, corpus_text):
        """decode(encode(text)) == text on representative excerpts from training corpus."""
        for start, length in [(0, 500), (1000, 800), (5000, 1200)]:
            sample = corpus_text[start : start + length]
            encoded = bpe_512.encode(sample)
            decoded = bpe_512.decode(encoded)
            assert decoded == sample, "Lossless roundtrip failed on corpus sample"

    def test_lossless_roundtrip_dialogue_formatting(self, bpe_512):
        """Lossless roundtrip preserves complex punctuation, casing, and newlines."""
        texts = [
            "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.",
            "MENENIUS:\nWhat work's, my countrymen, in hand? where go you\nWith bats and clubs?",
            "CORIOLANUS:\nI do beseech you, let me know't.",
        ]
        for t in texts:
            assert bpe_512.decode(bpe_512.encode(t)) == t

    def test_lossless_roundtrip_empty_and_short_strings(self, bpe_512):
        """Edge cases: empty string, single character, two characters."""
        assert bpe_512.decode(bpe_512.encode("")) == ""
        assert bpe_512.decode(bpe_512.encode("A")) == "A"
        assert bpe_512.decode(bpe_512.encode(":\n")) == ":\n"

    def test_encode_output_type_and_dtype(self, bpe_512):
        """encode() must return a 1D NumPy array with np.int64 dtype."""
        encoded = bpe_512.encode("Test string")
        assert isinstance(encoded, np.ndarray)
        assert encoded.ndim == 1
        assert encoded.dtype == np.int64

    def test_decode_accepts_list_and_ndarray(self, bpe_512):
        """decode() must accept lists, 1D arrays, and 2D arrays."""
        text = "Citizen:"
        arr = bpe_512.encode(text)
        assert bpe_512.decode(arr) == text
        assert bpe_512.decode(arr.tolist()) == text
        assert bpe_512.decode(arr.reshape(1, -1)) == text


class TestBPEUnknownTokenHandling:
    """Tests covering unknown character and token handling (Tier 2 Boundary)."""

    def test_unknown_characters_mapped_to_unk_token(self, bpe_512):
        """Unseen Unicode characters and symbols must map to unk_token without crash."""
        # Greek letter Omega, emoji, and musical note are not in Coriolanus
        unseen = "Hello Ω world! 🤖"
        encoded = bpe_512.encode(unseen)
        assert bpe_512.unk_token_id in encoded
        decoded = bpe_512.decode(encoded)
        assert "<unk>" in decoded
        # Known parts must be preserved
        assert "Hello" in decoded
        assert "world!" in decoded

    def test_decode_handles_out_of_bounds_token_id(self, bpe_512):
        """Passing an ID not in vocabulary decodes as <unk> without crash."""
        invalid_ids = [999999]
        decoded = bpe_512.decode(invalid_ids)
        assert decoded == "<unk>"

    def test_unk_token_none_raises_value_error(self):
        """When unk_token=None, unknown character raises ValueError (no silent drop)."""
        corpus = "abc"
        tok = BPETokenizer(vocab_size=10, unk_token=None)
        tok.train(corpus)
        with pytest.raises(ValueError, match="not in tokenizer vocabulary"):
            tok.encode("abcd")

    def test_custom_unk_token_string(self):
        """Custom unk_token string (e.g. '[UNK]') is respected."""
        corpus = "hello world"
        tok = BPETokenizer(vocab_size=50, unk_token="[UNK]")
        tok.train(corpus)
        assert tok.unk_token == "[UNK]"
        encoded = tok.encode("hello # world")
        decoded = tok.decode(encoded)
        assert "[UNK]" in decoded
        assert "hello" in decoded


class TestBPESerialization:
    """Tests covering dictionary and JSON serialization (Tier 1 & Tier 3)."""

    def test_to_dict_and_from_dict_roundtrip(self, bpe_512):
        """Tokenizer survives to_dict() and from_dict() with identical behavior."""
        d = bpe_512.to_dict()
        assert d["type"] == "bpe"
        assert d["vocab_size"] == bpe_512.vocab_size

        reconstructed = BPETokenizer.from_dict(d)
        assert reconstructed.vocab_size == bpe_512.vocab_size
        assert reconstructed.merges == bpe_512.merges
        assert reconstructed.vocab == bpe_512.vocab

        text = "First Citizen:\nWe are accounted poor citizens."
        assert reconstructed.encode(text).tolist() == bpe_512.encode(text).tolist()
        assert reconstructed.decode(reconstructed.encode(text)) == text

    def test_save_and_load_json(self, bpe_512):
        """Tokenizer survives save() and load() through JSON file."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp_path = f.name
        try:
            bpe_512.save(tmp_path)
            loaded = BPETokenizer.load(tmp_path)
            assert loaded.vocab_size == bpe_512.vocab_size
            text = "Testing JSON persistence roundtrip!"
            assert loaded.decode(loaded.encode(text)) == bpe_512.decode(bpe_512.encode(text))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class TestBPEModelIntegration:
    """Tests covering model persistence, training step, and generation with BPETokenizer (Tier 3 & Tier 4)."""

    def test_model_save_and_load_pretrained_with_bpe(self, bpe_512):
        """MiniTransformer.save and load_pretrained bundle and reconstruct BPETokenizer."""
        model = MiniTransformer(
            vocab_size=bpe_512.vocab_size,
            block_size=16,
            n_layer=1,
            n_head=2,
            d_model=16,
        )

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            tmp_model_path = f.name
        try:
            model.save(tmp_model_path, tokenizer=bpe_512)
            reloaded_model, reloaded_tok = MiniTransformer.load_pretrained(tmp_model_path)

            assert isinstance(reloaded_tok, BPETokenizer)
            assert reloaded_tok.vocab_size == bpe_512.vocab_size
            assert reloaded_model.vocab_size == bpe_512.vocab_size

            # Test generation from reloaded bundle
            sample = reloaded_model.generate(reloaded_tok, prompt="First Citizen:", max_new_tokens=10, seed=42)
            assert isinstance(sample, str)
            assert "First Citizen:" in sample
        finally:
            if os.path.exists(tmp_model_path):
                os.remove(tmp_model_path)

    def test_model_save_backward_compatibility_with_character_tokenizer(self):
        """Model persistence must continue supporting CharacterTokenizer seamlessly."""
        char_tok = CharacterTokenizer("abcdef")
        model = MiniTransformer(vocab_size=char_tok.vocab_size, block_size=8, n_layer=1, n_head=1, d_model=8)

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            tmp_model_path = f.name
        try:
            model.save(tmp_model_path, tokenizer=char_tok)
            reloaded_model, reloaded_tok = MiniTransformer.load_pretrained(tmp_model_path)

            assert isinstance(reloaded_tok, CharacterTokenizer)
            assert reloaded_tok.vocab_size == char_tok.vocab_size
            assert reloaded_tok.chars == char_tok.chars
        finally:
            if os.path.exists(tmp_model_path):
                os.remove(tmp_model_path)

    def test_training_step_and_gradient_finite_with_bpe(self, bpe_512, corpus_text):
        """Full forward-backward step executes without NaN loss or infinite gradients."""
        encoded = bpe_512.encode(corpus_text[:2000])
        batch_size = 4
        block_size = 16
        x, y = create_batches(encoded, batch_size=batch_size, block_size=block_size, rng=np.random.default_rng(42))

        model = MiniTransformer(
            vocab_size=bpe_512.vocab_size,
            block_size=block_size,
            n_layer=2,
            n_head=2,
            d_model=32,
        )
        loss_fn = CrossEntropyLoss()
        optimizer = Adam(model.get_all_params_and_grads(), lr=1e-3)

        # Forward pass
        logits = model.forward(x)
        assert logits.shape == (batch_size, block_size, bpe_512.vocab_size)
        loss = loss_fn.forward(logits, y)
        assert np.isfinite(loss)
        assert loss > 0.0

        # Backward pass
        grad_logits = loss_fn.backward()
        model.zero_grad()
        model.backward(grad_logits)

        # Check gradients
        for name, param, grad in model.get_all_params_and_grads():
            assert grad is not None, f"Gradient for {name} is None"
            assert np.all(np.isfinite(grad)), f"Gradient for {name} contains NaN/Inf"

        # Optimizer update
        optimizer.step()

    def test_generate_with_cache_using_bpe(self, bpe_512):
        """generate_with_cache operates seamlessly with BPETokenizer."""
        model = MiniTransformer(
            vocab_size=bpe_512.vocab_size,
            block_size=32,
            n_layer=1,
            n_head=2,
            d_model=16,
        )
        prompt = "First Citizen:"
        output = model.generate_with_cache(
            tokenizer=bpe_512,
            prompt=prompt,
            max_new_tokens=15,
            temperature=0.7,
            seed=123,
        )
        assert isinstance(output, str)
        assert output.startswith(prompt)
        assert len(output) > len(prompt)
