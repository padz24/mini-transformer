"""
Speculative Decoding Engine for mini-transformer in pure NumPy.
Fulfills v0.8.0 Roadmap Specification (Bagian 1: Inovasi Arsitektur & Manajemen Memori Inferensi).

Features:
- SpeculativeDecoder: Pairs a target model with a lightweight draft model.
- Generates K draft candidate tokens autoregressively with draft model.
- Verifies all K candidates in a single batched/parallel forward pass of the target model.
- Mathematically exact rejection sampling preserving target model output distribution.
- Greedy deterministic verification mode for temperature=0.
- Real-time tracking of acceptance rate, target forward passes, and theoretical/measured speedup.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union
import numpy as np

from mini_transformer.sampler import apply_repetition_penalty, softmax, sample_token


@dataclass
class SpeculativeStats:
    total_drafted: int = 0
    total_accepted: int = 0
    target_forward_passes: int = 0
    draft_forward_passes: int = 0
    total_tokens_emitted: int = 0
    elapsed_time_sec: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        if self.total_drafted == 0:
            return 0.0
        return float(self.total_accepted / self.total_drafted)

    @property
    def tokens_per_target_pass(self) -> float:
        if self.target_forward_passes == 0:
            return 0.0
        return float(self.total_tokens_emitted / self.target_forward_passes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_drafted": self.total_drafted,
            "total_accepted": self.total_accepted,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "target_forward_passes": self.target_forward_passes,
            "draft_forward_passes": self.draft_forward_passes,
            "total_tokens_emitted": self.total_tokens_emitted,
            "tokens_per_target_pass": round(self.tokens_per_target_pass, 3),
            "elapsed_time_sec": round(self.elapsed_time_sec, 4),
        }


def _get_logits_distribution(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    repetition_penalty: float = 1.0,
    token_history: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """
    Computes a valid probability distribution from logits according to sampling parameters.
    """
    logits = np.asarray(logits, dtype=np.float64).copy()
    if repetition_penalty != 1.0 and token_history is not None and len(token_history) > 0:
        logits = apply_repetition_penalty(logits, token_history, penalty=repetition_penalty, window=32)

    if temperature <= 1e-6 or (top_p is not None and top_p <= 0.0):
        # One-hot distribution for greedy
        probs = np.zeros_like(logits)
        probs[int(np.argmax(logits))] = 1.0
        return probs

    logits = logits / max(1e-4, float(temperature))

    if top_k is not None and 0 < top_k < len(logits):
        k = min(top_k, len(logits))
        kth_val = np.partition(logits, -k)[-k]
        logits[logits < kth_val] = -np.inf

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_indices = np.argsort(logits)[::-1]
        sorted_logits = logits[sorted_indices]
        p = softmax(sorted_logits)
        cum_p = np.cumsum(p)
        sorted_indices_to_remove = cum_p > top_p
        sorted_indices_to_remove[0] = False
        logits[sorted_indices[sorted_indices_to_remove]] = -np.inf

    probs = softmax(logits)
    probs = np.nan_to_num(probs, nan=0.0)
    p_sum = np.sum(probs)
    if p_sum <= 0:
        probs = np.zeros_like(logits)
        probs[int(np.argmax(logits))] = 1.0
    else:
        probs = probs / p_sum
    return probs


def _sample_from_dist(probs: np.ndarray) -> int:
    """Samples an index from a probability distribution."""
    probs = np.asarray(probs, dtype=np.float64)
    p_sum = np.sum(probs)
    if p_sum <= 0:
        return int(np.argmax(probs))
    probs = probs / p_sum
    return int(np.random.choice(len(probs), p=probs))


class SpeculativeDecoder:
    """
    Speculative Decoding Engine.
    Coordinates draft autoregressive generation with target parallel verification.
    """

    def __init__(
        self,
        target_model: Any,
        draft_model: Any,
        tokenizer: Optional[Any] = None,
        k: int = 3,
    ):
        if k < 1:
            raise ValueError(f"Draft token lookahead k must be >= 1, got {k}")
        self.target_model = target_model
        self.draft_model = draft_model
        self.tokenizer = tokenizer
        self.k = int(k)
        self.stats = SpeculativeStats()

    def reset_stats(self) -> None:
        self.stats = SpeculativeStats()

    def generate(
        self,
        prompt: Union[str, Sequence[int]],
        max_new_tokens: int = 64,
        k: Optional[int] = None,
        temperature: float = 0.8,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
        stream: bool = False,
    ) -> Union[str, List[int], Iterator[Union[str, int]]]:
        """
        Executes speculative decoding text generation.
        """
        lookahead_k = self.k if k is None else int(k)
        if lookahead_k < 1:
            raise ValueError(f"k must be >= 1, got {lookahead_k}")

        is_str_prompt = isinstance(prompt, str)
        if is_str_prompt:
            if self.tokenizer is None:
                raise ValueError("Tokenizer required when prompt is str")
            token_ids = list(self.tokenizer.encode(prompt))
        else:
            token_ids = [int(t) for t in prompt]

        if eos_token_id is None and self.tokenizer is not None:
            if hasattr(self.tokenizer, "special_tokens") and "<|endoftext|>" in self.tokenizer.special_tokens:
                eos_token_id = self.tokenizer.special_tokens["<|endoftext|>"]

        import time
        start_time = time.perf_counter()

        def _generator() -> Iterator[int]:
            tokens = list(token_ids)
            generated_count = 0

            while generated_count < max_new_tokens:
                # 1. Speculatively draft K candidate tokens with draft model
                draft_tokens: List[int] = []
                draft_probs: List[np.ndarray] = []
                cur_draft_seq = list(tokens)

                for step in range(lookahead_k):
                    if generated_count + len(draft_tokens) >= max_new_tokens:
                        break
                    # Forward pass of draft model
                    input_arr = np.array([cur_draft_seq[-self.draft_model.block_size:]], dtype=np.int64)
                    logits_draft = self.draft_model.forward(input_arr)
                    self.stats.draft_forward_passes += 1

                    last_logits = logits_draft[0, -1, :]
                    p_draft = _get_logits_distribution(
                        last_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        token_history=cur_draft_seq,
                    )
                    tok = _sample_from_dist(p_draft)
                    draft_tokens.append(tok)
                    draft_probs.append(p_draft)
                    cur_draft_seq.append(tok)

                    if eos_token_id is not None and tok == eos_token_id:
                        break

                if not draft_tokens:
                    break

                self.stats.total_drafted += len(draft_tokens)

                # 2. Parallel evaluation of all draft tokens in a single target model forward pass
                # Input contains current context + all drafted tokens except the very last bonus
                # Shape: [1, len(tokens) + len(draft_tokens)]
                target_eval_seq = tokens + draft_tokens
                # Slice to block_size of target model
                eval_slice = target_eval_seq[-self.target_model.block_size:]
                input_target = np.array([eval_slice], dtype=np.int64)
                logits_target = self.target_model.forward(input_target)
                self.stats.target_forward_passes += 1

                # Extract target logits corresponding to positions:
                # The position predicting draft_tokens[0] is at index: - (len(draft_tokens) + 1)
                # The position predicting draft_tokens[1] is at index: - len(draft_tokens)
                # ...
                # And the position predicting the next bonus token is at index: -1
                num_drafted = len(draft_tokens)
                target_slice_logits = logits_target[0, -(num_drafted + 1):, :]

                # 3. Verification with rejection sampling
                all_accepted = True
                rejected_idx: Optional[int] = None
                emitted_this_round: List[int] = []

                for i in range(num_drafted):
                    d_tok = draft_tokens[i]
                    q_dist = draft_probs[i]
                    p_dist = _get_logits_distribution(
                        target_slice_logits[i],
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        token_history=tokens + draft_tokens[:i],
                    )

                    # Greedy verification (temperature == 0)
                    if temperature <= 1e-6:
                        greedy_target_tok = int(np.argmax(p_dist))
                        if d_tok == greedy_target_tok:
                            # Accept
                            self.stats.total_accepted += 1
                            tokens.append(d_tok)
                            emitted_this_round.append(d_tok)
                            generated_count += 1
                            if eos_token_id is not None and d_tok == eos_token_id:
                                all_accepted = False
                                break
                        else:
                            # Reject
                            rejected_idx = i
                            all_accepted = False
                            tokens.append(greedy_target_tok)
                            emitted_this_round.append(greedy_target_tok)
                            generated_count += 1
                            break
                    else:
                        # Stochastic rejection sampling: Leviathan et al. (2023)
                        p_tok = float(p_dist[d_tok])
                        q_tok = float(q_dist[d_tok])
                        r = float(np.random.uniform(0.0, 1.0))
                        ratio = (p_tok / max(1e-12, q_tok)) if q_tok > 0 else 0.0

                        if r <= min(1.0, ratio):
                            # Accept
                            self.stats.total_accepted += 1
                            tokens.append(d_tok)
                            emitted_this_round.append(d_tok)
                            generated_count += 1
                            if eos_token_id is not None and d_tok == eos_token_id:
                                all_accepted = False
                                break
                        else:
                            # Reject and resample from adjusted distribution: max(0, p - q)
                            rejected_idx = i
                            all_accepted = False
                            diff = np.maximum(0.0, p_dist - q_dist)
                            diff_sum = np.sum(diff)
                            if diff_sum > 0:
                                adjusted_dist = diff / diff_sum
                                resampled_tok = _sample_from_dist(adjusted_dist)
                            else:
                                resampled_tok = _sample_from_dist(p_dist)

                            tokens.append(resampled_tok)
                            emitted_this_round.append(resampled_tok)
                            generated_count += 1
                            break

                # 4. If all draft tokens were accepted, sample 1 additional bonus token from target_slice_logits[-1]
                if all_accepted and generated_count < max_new_tokens:
                    last_target_dist = _get_logits_distribution(
                        target_slice_logits[-1],
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        token_history=tokens,
                    )
                    bonus_tok = _sample_from_dist(last_target_dist)
                    tokens.append(bonus_tok)
                    emitted_this_round.append(bonus_tok)
                    generated_count += 1

                self.stats.total_tokens_emitted += len(emitted_this_round)
                for tok in emitted_this_round:
                    yield tok
                    if eos_token_id is not None and tok == eos_token_id:
                        return

        if stream:
            gen = _generator()
            if is_str_prompt:
                def _str_stream():
                    for t in gen:
                        yield self.tokenizer.decode([t])
                    self.stats.elapsed_time_sec = time.perf_counter() - start_time
                return _str_stream()
            else:
                def _int_stream():
                    for t in gen:
                        yield t
                    self.stats.elapsed_time_sec = time.perf_counter() - start_time
                return _int_stream()

        # Non-streaming: consume generator
        output_tokens = list(_generator())
        self.stats.elapsed_time_sec = time.perf_counter() - start_time

        if is_str_prompt:
            return self.tokenizer.decode(output_tokens)
        return output_tokens
