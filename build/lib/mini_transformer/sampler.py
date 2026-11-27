"""
Smart Text Sampling & Inference Engine for Mini-Transformer.
Upgraded in v0.5.0:
- Python 3.13 compatibility polyfill.
- Temperature scaling (T < 1.0 focused, T > 1.0 creative, T = 0 greedy argmax).
- Top-K sampling (truncating vocabulary tail to avoid degenerate tokens).
- Top-P / Nucleus sampling (cumulative probability cutoff).
- Repetition penalty (penalizing recently generated tokens).
- Fast generation support with KV-Cache.
- Generator token streaming (yield decoded pieces on stream=True).
"""

import collections.abc
import types
from typing import Any, Iterator, List, Optional, Sequence, Union
import numpy as np

if not hasattr(types, "IteratorType"):
    types.IteratorType = collections.abc.Iterator


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along specified axis."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def apply_repetition_penalty(
    logits: np.ndarray,
    token_history: Optional[Sequence[int]] = None,
    penalty: float = 1.0,
    window: Optional[int] = 32,
) -> np.ndarray:
    """
    Applies Keskar et al. (2019) repetition penalty to logits.
    For each unique token in the recent window:
      if logit > 0: logit = logit / penalty
      if logit < 0: logit = logit * penalty
      if logit == 0: logit unchanged
    """
    if penalty == 1.0 or token_history is None or len(token_history) == 0:
        return logits

    if window is not None and len(token_history) > window:
        history = token_history[-window:]
    else:
        history = token_history

    seen_tokens = set(history)
    for prev_token in seen_tokens:
        if 0 <= prev_token < len(logits):
            val = logits[prev_token]
            if val > 0:
                logits[prev_token] = val / penalty
            elif val < 0:
                logits[prev_token] = val * penalty
    return logits


def sample_token(
    logits: np.ndarray,
    temperature: float = 0.8,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    repetition_penalty: float = 1.0,
    token_history: Optional[Sequence[int]] = None,
) -> int:
    """
    Applies repetition penalty, temperature scaling, top-k filtering, and top-p (nucleus)
    sampling to 1D logits. Returns sampled token index.
    """
    logits = logits.astype(np.float64).copy()

    # 1. Repetition penalty
    if repetition_penalty != 1.0 and token_history is not None and len(token_history) > 0:
        logits = apply_repetition_penalty(logits, token_history, penalty=repetition_penalty, window=32)

    # 2. Greedy decoding if temperature is 0/negative OR top_p <= 0.0
    if (temperature is None or temperature <= 1e-6) or (top_p is not None and top_p <= 0.0):
        return int(np.argmax(logits))

    # 3. Temperature scaling
    logits = logits / max(1e-4, float(temperature))

    # 4. Top-K filtering
    if top_k is not None and 0 < top_k < len(logits):
        k = min(top_k, len(logits))
        kth_val = np.partition(logits, -k)[-k]
        logits[logits < kth_val] = -np.inf

    # 5. Top-P (Nucleus) filtering
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_indices = np.argsort(logits)[::-1]
        sorted_logits = logits[sorted_indices]
        probs = softmax(sorted_logits)
        cum_probs = np.cumsum(probs)

        # Remove tokens with cumulative probability above top_p (keep at least 1)
        sorted_indices_to_remove = cum_probs > top_p
        sorted_indices_to_remove[0] = False  # Keep at least top-1 token
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = -np.inf

    # 6. Convert to probability distribution
    probs = softmax(logits)
    probs = np.nan_to_num(probs, nan=0.0)
    prob_sum = np.sum(probs)
    if prob_sum <= 0:
        return int(np.argmax(logits))
    probs = probs / prob_sum

    # 7. Sample
    return int(np.random.choice(len(probs), p=probs))


sample_next_token = sample_token


def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    repetition_penalty: float = 1.0,
    seed: Optional[int] = None,
    use_cache: bool = False,
    stream: bool = False,
    eos_token_id: Optional[int] = None,
    include_prompt: bool = True,
) -> Union[str, Iterator[str]]:
    """
    Autoregressively generates text continuation from a prompt string.
    Supports both standard full-context forward pass and accelerated KV-cache forward pass,
    as well as real-time generator token streaming.
    """
    if seed is not None:
        np.random.seed(seed)

    if prompt is None:
        raise ValueError("Prompt must not be None.")

    encoded = tokenizer.encode(prompt)
    idx = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
    if len(idx) == 0:
        raise ValueError("Prompt must contain at least one valid token.")

    # Resolve EOS token ID
    if eos_token_id is None:
        if hasattr(tokenizer, "special_tokens") and isinstance(tokenizer.special_tokens, dict) and "<|endoftext|>" in tokenizer.special_tokens:
            eos_token_id = tokenizer.special_tokens["<|endoftext|>"]
        elif hasattr(tokenizer, "vocab") and isinstance(tokenizer.vocab, dict) and "<|endoftext|>" in tokenizer.vocab:
            eos_token_id = tokenizer.vocab["<|endoftext|>"]

    # Delegate to KV-Cache if requested and supported
    if use_cache and hasattr(model, "generate_with_cache"):
        return model.generate_with_cache(
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            stream=stream,
            eos_token_id=eos_token_id,
            include_prompt=include_prompt,
        )

    if stream:
        def _stream_gen():
            for _ in range(max_new_tokens):
                context = idx[-model.block_size:]
                if hasattr(model, "vocab_size") and model.vocab_size is not None:
                    context = [min(max(0, int(t)), model.vocab_size - 1) for t in context]
                x = np.array([context], dtype=np.int64)
                logits = model.forward(x)
                logits_last = logits[0, -1, :]

                next_token = sample_token(
                    logits_last,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    token_history=idx,
                )
                if eos_token_id is not None and next_token == eos_token_id:
                    break
                piece = tokenizer.decode([next_token])
                idx.append(next_token)
                yield piece

        return _stream_gen()

    # Non-streaming execution
    gen_tokens = []
    for _ in range(max_new_tokens):
        context = idx[-model.block_size:]
        if hasattr(model, "vocab_size") and model.vocab_size is not None:
            context = [min(max(0, int(t)), model.vocab_size - 1) for t in context]
        x = np.array([context], dtype=np.int64)
        logits = model.forward(x)
        logits_last = logits[0, -1, :]

        next_token = sample_token(
            logits_last,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            token_history=idx,
        )
        if eos_token_id is not None and next_token == eos_token_id:
            break
        gen_tokens.append(next_token)
        idx.append(next_token)

    if include_prompt:
        return tokenizer.decode(idx)
    return tokenizer.decode(gen_tokens)
