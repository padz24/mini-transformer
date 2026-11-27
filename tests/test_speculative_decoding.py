"""
Unit and integration tests for Speculative Decoding (v0.8.0).
Pure NumPy implementation with deterministic and stochastic verification.
"""

import numpy as np
import pytest

from mini_transformer.model import MiniTransformer
from mini_transformer.tokenizer import CharacterTokenizer
from mini_transformer.speculative import SpeculativeDecoder, SpeculativeStats


@pytest.fixture
def mini_vocab():
    return CharacterTokenizer(chars=list("abcdefghijklmnopqrstuvwxyz 0123456789.,!?"))


@pytest.fixture
def target_and_draft_models(mini_vocab):
    np.random.seed(42)
    # Target model: 2 layers, d_model=32, block_size=64
    target = MiniTransformer(
        vocab_size=mini_vocab.vocab_size,
        block_size=64,
        n_layer=2,
        n_head=2,
        d_model=32,
    )
    target.eval()

    # Draft model: 1 layer, d_model=32, block_size=64
    draft = MiniTransformer(
        vocab_size=mini_vocab.vocab_size,
        block_size=64,
        n_layer=1,
        n_head=2,
        d_model=32,
    )
    draft.eval()
    return target, draft, mini_vocab


def test_speculative_decoder_init(target_and_draft_models):
    target, draft, vocab = target_and_draft_models
    decoder = SpeculativeDecoder(target, draft, tokenizer=vocab, k=3)
    assert decoder.k == 3
    assert decoder.stats.total_drafted == 0


def test_speculative_greedy_generation(target_and_draft_models):
    target, draft, vocab = target_and_draft_models
    decoder = SpeculativeDecoder(target, draft, tokenizer=vocab, k=3)

    prompt = "hello "
    out = decoder.generate(prompt, max_new_tokens=10, temperature=0.0)
    assert isinstance(out, str)
    assert len(out) > 0
    stats = decoder.stats.to_dict()
    assert stats["total_drafted"] > 0
    assert stats["target_forward_passes"] > 0
    assert stats["total_tokens_emitted"] == 10
    assert 0.0 <= stats["acceptance_rate"] <= 1.0


def test_speculative_stochastic_generation(target_and_draft_models):
    target, draft, vocab = target_and_draft_models
    decoder = SpeculativeDecoder(target, draft, tokenizer=vocab, k=4)

    prompt = "testing speculative decoding"
    out = decoder.generate(prompt, max_new_tokens=12, temperature=0.8, top_k=10, top_p=0.9)
    assert isinstance(out, str)
    stats = decoder.stats
    assert stats.total_tokens_emitted == 12
    assert stats.tokens_per_target_pass >= 1.0


def test_speculative_streaming_mode(target_and_draft_models):
    target, draft, vocab = target_and_draft_models
    decoder = SpeculativeDecoder(target, draft, tokenizer=vocab, k=3)

    prompt = "stream "
    stream_gen = decoder.generate(prompt, max_new_tokens=8, temperature=0.5, stream=True)
    pieces = list(stream_gen)
    assert len(pieces) == 8
    full_text = "".join(pieces)
    assert isinstance(full_text, str)


def test_speculative_token_id_input(target_and_draft_models):
    target, draft, _ = target_and_draft_models
    decoder = SpeculativeDecoder(target, draft, tokenizer=None, k=2)

    prompt_ids = [1, 2, 3, 4]
    out_ids = decoder.generate(prompt_ids, max_new_tokens=6, temperature=0.0)
    assert isinstance(out_ids, list)
    assert len(out_ids) == 6
    assert all(isinstance(t, int) for t in out_ids)
