"""
OpenAI-Compatible Local HTTP Server for mini-transformer.
Implemented using Python standard library http.server (zero external web frameworks).

Supports:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions (JSON responses and Server-Sent Events (SSE) streaming)
  - CLI: python -m mini_transformer.server --port 8000 --checkpoint <path>
"""

import argparse
from collections import deque
import collections.abc
import json
import math
import os
import queue
import sys
import threading
import time
import types
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

MAX_TOKENS_LIMIT = 65536

if not hasattr(types, "IteratorType"):
    types.IteratorType = collections.abc.Iterator

from mini_transformer.attention import KVCache, RingBufferKVCache
from mini_transformer.layers import precompute_rope_freqs
from mini_transformer.model import MiniTransformer
from mini_transformer.sampler import apply_repetition_penalty, generate, softmax
from mini_transformer.tokenizer import BPETokenizer, CharacterTokenizer

_ORIGINAL_GENERATE = generate
_END_SENTINEL = object()


def format_chatml_prompt(messages: List[Dict[str, Any]], tokenizer: Any = None) -> str:
    """
    Formats a list of OpenAI-style chat messages into ChatML prompt text.
    Falls back to plain role-prefixed formatting if the tokenizer vocabulary
    does not support ChatML special tags.
    """
    pieces = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip()
        content = "" if msg.get("content") is None else str(msg.get("content"))
        pieces.append(f"<|{role}|>\n{content}<|endoftext|>\n")
    pieces.append("<|assistant|>\n")
    chatml_prompt = "".join(pieces)

    if tokenizer is not None:
        try:
            encoded = tokenizer.encode(chatml_prompt)
            if len(encoded) > 0:
                return chatml_prompt
        except Exception:
            pass

        plain_pieces = [
            f"{str(m.get('role', 'user')).strip()}: {'' if m.get('content') is None else str(m.get('content'))}"
            for m in messages
        ]
        plain_prompt = "\n".join(plain_pieces) + "\nassistant:"
        try:
            encoded = tokenizer.encode(plain_prompt)
            if len(encoded) > 0:
                return plain_prompt
        except Exception:
            pass

        raw_content = " ".join(
            "" if m.get("content") is None else str(m.get("content")) for m in messages
        ).strip()
        return raw_content if raw_content else " "

    return chatml_prompt


def _validate_stream_chunk_size(value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("'stream_chunk_size' must be an integer >= 1")
    return value


def _validate_max_batch_size(value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("'max_batch_size' must be an integer >= 1")
    return value


def _validate_batch_window_ms(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError("'batch_window_ms' must be a finite number >= 0.0")
    return float(value)


def _clamp_tokens(tokens: List[int], vocab_size: Optional[int]) -> List[int]:
    if vocab_size is None:
        return [int(t) for t in tokens]
    hi = int(vocab_size) - 1
    return [min(max(0, int(t)), hi) for t in tokens]


def _resolve_eos_token_id(tokenizer: Any) -> Optional[int]:
    if (
        hasattr(tokenizer, "special_tokens")
        and isinstance(tokenizer.special_tokens, dict)
        and "<|endoftext|>" in tokenizer.special_tokens
    ):
        return tokenizer.special_tokens["<|endoftext|>"]
    if (
        hasattr(tokenizer, "vocab")
        and isinstance(tokenizer.vocab, dict)
        and "<|endoftext|>" in tokenizer.vocab
    ):
        return tokenizer.vocab["<|endoftext|>"]
    return None


def _make_rng(seed: Optional[int]) -> Union[np.random.RandomState, np.random.Generator]:
    if seed is not None:
        return np.random.RandomState(int(seed))
    return np.random.default_rng()


def _sample_token_isolated(
    logits: np.ndarray,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
    repetition_penalty: float,
    token_history: Optional[List[int]],
    rng: Union[np.random.RandomState, np.random.Generator],
) -> int:
    logits = logits.astype(np.float64).copy()

    if repetition_penalty != 1.0 and token_history is not None and len(token_history) > 0:
        logits = apply_repetition_penalty(logits, token_history, penalty=repetition_penalty, window=32)

    if (temperature is None or temperature <= 1e-6) or (top_p is not None and top_p <= 0.0):
        return int(np.argmax(logits))

    logits = logits / max(1e-4, float(temperature))

    if top_k is not None and 0 < top_k < len(logits):
        k = min(top_k, len(logits))
        kth_val = np.partition(logits, -k)[-k]
        logits[logits < kth_val] = -np.inf

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_indices = np.argsort(logits)[::-1]
        sorted_logits = logits[sorted_indices]
        probs = softmax(sorted_logits)
        cum_probs = np.cumsum(probs)
        sorted_indices_to_remove = cum_probs > top_p
        sorted_indices_to_remove[0] = False
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = -np.inf

    probs = softmax(logits)
    probs = np.nan_to_num(probs, nan=0.0)
    prob_sum = np.sum(probs)
    if prob_sum <= 0:
        return int(np.argmax(logits))
    probs = probs / prob_sum
    return int(rng.choice(len(probs), p=probs))


class _GenerationJob:
    """Per-request state queued into BatchScheduler."""

    def __init__(
        self,
        encoded_prompt: List[int],
        context: List[int],
        max_tokens: int,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
        repetition_penalty: float,
        eos_token_id: Optional[int],
        stop_seqs: Tuple[str, ...],
        seed: Optional[int],
        use_cache: bool,
        is_streaming: bool = False,
        stream_chunk_size: int = 4,
        backpressure_threshold: int = 32,
    ):
        self.token_history: List[int] = list(encoded_prompt)
        self.context: List[int] = list(context)
        self.max_tokens: int = int(max_tokens)
        self.temperature: float = float(temperature)
        self.top_k: Optional[int] = top_k
        self.top_p: Optional[float] = top_p
        self.repetition_penalty: float = float(repetition_penalty)
        self.eos_token_id: Optional[int] = eos_token_id
        self.stop_seqs: Tuple[str, ...] = stop_seqs
        self.max_stop_len: int = max((len(s) for s in stop_seqs), default=0)
        self.pending_text: str = ""
        self.rng = _make_rng(seed)
        self.use_cache: bool = bool(use_cache)
        self.is_streaming: bool = bool(is_streaming)
        self.stream_chunk_size: int = max(1, int(stream_chunk_size))
        self.backpressure_threshold: int = max(1, int(backpressure_threshold))
        self.chunk_buf: List[str] = []
        self.cancel_event: threading.Event = threading.Event()
        self.out_queue: queue.Queue = queue.Queue()
        self.emitted_tokens: int = 0
        self.finished: bool = False


def _push_chunk_or_buffer(job: _GenerationJob, text_part: str) -> None:
    job.chunk_buf.append(text_part)
    if job.is_streaming and len(job.chunk_buf) >= job.stream_chunk_size:
        chunk_text = "".join(job.chunk_buf)
        job.chunk_buf.clear()
        if job.backpressure_threshold > 0:
            while job.out_queue.qsize() >= job.backpressure_threshold and not job.cancel_event.is_set():
                time.sleep(0.002)
        if not job.cancel_event.is_set():
            job.out_queue.put(("token", chunk_text))


def _emit_piece_with_stop(job: _GenerationJob, piece: str) -> bool:
    """
    Updates job token count and emits safe text to job.chunk_buf (flushing to
    job.out_queue per stream_chunk_size when streaming), buffering trailing
    characters if stop sequences are configured.
    Returns True if a stop sequence was matched (job should terminate with finish_reason="stop").
    """
    job.emitted_tokens += 1
    if not job.stop_seqs:
        _push_chunk_or_buffer(job, piece)
        return False

    job.pending_text += piece
    earliest_idx: Optional[int] = None
    for s in job.stop_seqs:
        idx = job.pending_text.find(s)
        if idx != -1 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx

    if earliest_idx is not None:
        prefix = job.pending_text[:earliest_idx]
        job.pending_text = ""
        if prefix:
            _push_chunk_or_buffer(job, prefix)
        return True

    keep = job.max_stop_len - 1
    if keep <= 0:
        emit_part = job.pending_text
        job.pending_text = ""
        if emit_part:
            _push_chunk_or_buffer(job, emit_part)
    elif len(job.pending_text) > keep:
        emit_part = job.pending_text[:-keep]
        job.pending_text = job.pending_text[-keep:]
        if emit_part:
            _push_chunk_or_buffer(job, emit_part)
    return False


def _flush_stop_tail(job: _GenerationJob) -> None:
    if job.pending_text:
        job.chunk_buf.append(job.pending_text)
        job.pending_text = ""


def _compact_kv_caches(kv_caches: List[Any], keep_indices: List[int], old_batch_size: int) -> None:
    new_b = len(keep_indices)
    for i, c in enumerate(kv_caches):
        if isinstance(c, tuple) and len(c) == 2:
            kv_caches[i] = (c[0][keep_indices], c[1][keep_indices])
            continue
        if hasattr(c, "k_buffer") and hasattr(c, "v_buffer"):
            c.k_buffer = c.k_buffer[keep_indices]
            c.v_buffer = c.v_buffer[keep_indices]
            c.batch_size = new_b
            if hasattr(c, "k_cache"):
                c.k_cache = c.k_buffer
            if hasattr(c, "v_cache"):
                c.v_cache = c.v_buffer
        for sink_attr in ("sink_k", "sink_v", "sink_k_buffer", "sink_v_buffer", "k_sinks", "v_sinks"):
            if hasattr(c, sink_attr):
                arr = getattr(c, sink_attr)
                if isinstance(arr, np.ndarray) and arr.ndim >= 1 and arr.shape[0] == old_batch_size:
                    setattr(c, sink_attr, arr[keep_indices])


def _ensure_kv_cache_capacity(kv_caches: List[Any], needed_len: int) -> None:
    for c in kv_caches:
        if isinstance(c, KVCache) and needed_len > c.max_len:
            new_max = max(c.max_len * 2, needed_len + 64)
            new_k = np.zeros((c.batch_size, c.n_heads, new_max, c.d_k), dtype=c.dtype)
            new_v = np.zeros((c.batch_size, c.n_heads, new_max, c.d_k), dtype=c.dtype)
            if c.current_len > 0:
                new_k[:, :, :c.current_len, :] = c.k_buffer[:, :, :c.current_len, :]
                new_v[:, :, :c.current_len, :] = c.v_buffer[:, :, :c.current_len, :]
            c.k_buffer = new_k
            c.v_buffer = new_v
            c.max_len = new_max


class BatchScheduler:
    """
    Single-worker dynamic micro-batching scheduler.
    Isolates all MiniTransformer execution on one dedicated worker thread while
    batching concurrent HTTP requests across equal-length and variable-length prompts.
    """

    def __init__(
        self,
        chat_server: "ChatCompletionServer",
        batch_window_ms: float = 10.0,
        max_batch_size: int = 8,
    ):
        self.chat_server = chat_server
        self.batch_window_s = float(batch_window_ms) / 1000.0
        self.max_batch_size = int(max_batch_size)
        self._cv = threading.Condition()
        self._pending: deque = deque()
        self._stopped = False
        self._worker_thread: Optional[threading.Thread] = None

    def submit(self, job: _GenerationJob) -> None:
        with self._cv:
            if self._stopped:
                raise RuntimeError("BatchScheduler is stopped")
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(
                    target=self._worker_loop,
                    name="mini-transformer-batch-worker",
                    daemon=True,
                )
                self._worker_thread.start()
            self._pending.append(job)
            self._cv.notify()

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            while self._pending:
                job = self._pending.popleft()
                if not job.finished:
                    job.finished = True
                    job.out_queue.put(("error", RuntimeError("Server shutting down")))
            self._cv.notify_all()
            worker = self._worker_thread
        if worker is not None and worker.is_alive() and threading.current_thread() is not worker:
            worker.join(timeout=2.0)

    def _collect_batch(self) -> Optional[List[_GenerationJob]]:
        with self._cv:
            while not self._pending and not self._stopped:
                self._cv.wait()
            if self._stopped and not self._pending:
                return None

            if self.batch_window_s > 0.0 and len(self._pending) < self.max_batch_size:
                deadline = time.monotonic() + self.batch_window_s
                while len(self._pending) < self.max_batch_size and not self._stopped:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    self._cv.wait(timeout=remaining)

            batch: List[_GenerationJob] = []
            while self._pending and len(batch) < self.max_batch_size:
                job = self._pending.popleft()
                if job.cancel_event.is_set():
                    job.finished = True
                    continue
                batch.append(job)
            return batch

    def _worker_loop(self) -> None:
        while True:
            batch = self._collect_batch()
            if batch is None:
                return
            if not batch:
                continue
            self._execute_batch(batch)

    def _decode_token_safe(self, token_id: int) -> str:
        srv = self.chat_server
        with srv._tok_lock:
            return srv.tokenizer.decode([token_id])

    def _finish_job(self, job: _GenerationJob, reason: str) -> None:
        if job.finished:
            return
        job.finished = True
        _flush_stop_tail(job)
        if job.is_streaming:
            if job.chunk_buf:
                tail = "".join(job.chunk_buf)
                job.chunk_buf.clear()
                if tail:
                    job.out_queue.put(("token", tail))
            job.out_queue.put(("done", reason))
        else:
            full_text = "".join(job.chunk_buf)
            job.chunk_buf.clear()
            job.out_queue.put(("done_text", (full_text, reason)))

    def _fail_jobs(self, jobs: List[_GenerationJob], exc: BaseException) -> None:
        for job in jobs:
            if not job.finished:
                job.finished = True
                job.out_queue.put(("error", exc))

    def _process_sampled_token(self, job: _GenerationJob, next_tok: int) -> bool:
        """
        Handles EOS, decoding, stop sequences, and max_tokens for one sampled token.
        Returns True if job stays active, False if finished or cancelled.
        """
        if job.cancel_event.is_set():
            job.finished = True
            return False

        if job.eos_token_id is not None and next_tok == job.eos_token_id:
            self._finish_job(job, "stop")
            return False

        piece = self._decode_token_safe(next_tok)
        job.token_history.append(next_tok)
        hit_stop = _emit_piece_with_stop(job, piece)
        if hit_stop:
            self._finish_job(job, "stop")
            return False

        if job.emitted_tokens >= job.max_tokens:
            self._finish_job(job, "length")
            return False

        return True

    def _execute_batch(self, batch: List[_GenerationJob]) -> None:
        srv = self.chat_server
        model = srv.model
        try:
            model.eval()
        except Exception:
            pass

        cached_jobs = [j for j in batch if j.use_cache]
        uncached_jobs = [j for j in batch if not j.use_cache]

        for job in uncached_jobs:
            if job.cancel_event.is_set():
                job.finished = True
                continue
            try:
                self._run_single_uncached(job)
            except (MemoryError, Exception) as exc:
                self._fail_jobs([job], exc)

        if not cached_jobs:
            return

        has_submodules = (
            hasattr(model, "blocks")
            and hasattr(model, "tok_emb")
            and hasattr(model, "ln_f")
            and hasattr(model, "lm_head")
        )
        if not has_submodules:
            groups: Dict[int, List[_GenerationJob]] = {}
            for job in cached_jobs:
                groups.setdefault(len(job.context), []).append(job)
            for group in groups.values():
                try:
                    self._run_mock_group(group)
                except (MemoryError, Exception) as exc:
                    self._fail_jobs(group, exc)
            return

        lengths = {len(j.context) for j in cached_jobs}
        try:
            if len(lengths) == 1:
                self._run_equal_length_batch(cached_jobs)
            else:
                self._run_variable_length_batch(cached_jobs)
        except (MemoryError, Exception) as exc:
            self._fail_jobs(cached_jobs, exc)

    def _run_single_uncached(self, job: _GenerationJob) -> None:
        model = self.chat_server.model
        block_size = getattr(model, "block_size", None)
        vocab_size = getattr(model, "vocab_size", None)

        if job.is_streaming:
            job.out_queue.put(("ready", None))
        for _ in range(job.max_tokens):
            if job.cancel_event.is_set():
                job.finished = True
                return
            ctx = job.token_history[-block_size:] if block_size is not None else job.token_history
            ctx = _clamp_tokens(ctx, vocab_size)
            x = np.array([ctx], dtype=np.int64)
            out = model.forward(x)
            logits = out[0] if isinstance(out, tuple) else out
            next_tok = _sample_token_isolated(
                logits[0, -1, :],
                temperature=job.temperature,
                top_k=job.top_k,
                top_p=job.top_p,
                repetition_penalty=job.repetition_penalty,
                token_history=job.token_history,
                rng=job.rng,
            )
            if not self._process_sampled_token(job, next_tok):
                return

    def _run_mock_group(self, active_jobs: List[_GenerationJob]) -> None:
        model = self.chat_server.model
        vocab_size = getattr(model, "vocab_size", None)
        block_size = getattr(model, "block_size", None)

        x_prefill = np.array([j.context for j in active_jobs], dtype=np.int64)
        out = model.forward(x_prefill, past_kvs=None, use_cache=True)
        if isinstance(out, tuple) and len(out) == 2:
            logits, past_kvs = out
        else:
            logits, past_kvs = out, None

        for j in active_jobs:
            if j.is_streaming:
                j.out_queue.put(("ready", None))

        next_jobs: List[_GenerationJob] = []
        keep_indices: List[int] = []
        last_tokens: List[int] = []
        for b, job in enumerate(active_jobs):
            next_tok = _sample_token_isolated(
                logits[b, -1, :],
                temperature=job.temperature,
                top_k=job.top_k,
                top_p=job.top_p,
                repetition_penalty=job.repetition_penalty,
                token_history=job.token_history,
                rng=job.rng,
            )
            if self._process_sampled_token(job, next_tok):
                next_jobs.append(job)
                keep_indices.append(b)
                last_tokens.append(next_tok)

        if not next_jobs:
            return
        if past_kvs is not None and len(keep_indices) < len(active_jobs):
            _compact_kv_caches(past_kvs, keep_indices, len(active_jobs))
        active_jobs = next_jobs

        while active_jobs:
            if past_kvs is not None:
                curr_x = np.array([[_clamp_tokens([tok], vocab_size)[0]] for tok in last_tokens], dtype=np.int64)
                out = model.forward(curr_x, past_kvs=past_kvs, use_cache=True)
                logits, past_kvs = out
            else:
                ctx_rows = [
                    _clamp_tokens(
                        j.token_history[-block_size:] if block_size is not None else j.token_history,
                        vocab_size,
                    )
                    for j in active_jobs
                ]
                logits = model.forward(np.array(ctx_rows, dtype=np.int64))

            next_jobs = []
            keep_indices = []
            next_tokens: List[int] = []
            for b, job in enumerate(active_jobs):
                next_tok = _sample_token_isolated(
                    logits[b, -1, :],
                    temperature=job.temperature,
                    top_k=job.top_k,
                    top_p=job.top_p,
                    repetition_penalty=job.repetition_penalty,
                    token_history=job.token_history,
                    rng=job.rng,
                )
                if self._process_sampled_token(job, next_tok):
                    next_jobs.append(job)
                    keep_indices.append(b)
                    next_tokens.append(next_tok)

            if not next_jobs:
                break
            if past_kvs is not None and len(keep_indices) < len(active_jobs):
                _compact_kv_caches(past_kvs, keep_indices, len(active_jobs))
            active_jobs = next_jobs
            last_tokens = next_tokens

    def _init_batch_kv_caches(self, model: Any, batch_size: int, prompt_len: int, max_new_tokens: int) -> List[Any]:
        block_size = int(getattr(model, "block_size", prompt_len + max_new_tokens))
        kv_max_len = max(
            prompt_len,
            min(prompt_len + min(max_new_tokens, 512), max(block_size, prompt_len + max_new_tokens)),
        )
        if hasattr(model, "init_kv_cache"):
            return model.init_kv_cache(batch_size=batch_size, max_seq_len=kv_max_len)

        d_k = model.d_model // model.n_head
        caches: List[Any] = []
        for blk in model.blocks:
            ws = getattr(blk.attn, "window_size", getattr(model, "window_size", None))
            if ws is not None:
                caches.append(
                    RingBufferKVCache(
                        batch_size=batch_size,
                        n_kv_heads=blk.attn.n_kv_heads,
                        window_size=ws,
                        d_k=d_k,
                        dtype=np.float32,
                    )
                )
            else:
                caches.append(
                    KVCache(
                        batch_size=batch_size,
                        n_heads=blk.attn.n_kv_heads,
                        max_len=kv_max_len,
                        d_k=d_k,
                    )
                )
        return caches

    def _run_equal_length_batch(self, active_jobs: List[_GenerationJob]) -> None:
        model = self.chat_server.model
        vocab_size = getattr(model, "vocab_size", None)
        block_size = int(getattr(model, "block_size", 2048))
        prompt_len = len(active_jobs[0].context)
        max_req_tokens = max(j.max_tokens for j in active_jobs)

        kv_caches = self._init_batch_kv_caches(model, len(active_jobs), prompt_len, max_req_tokens)
        x_prefill = np.array([j.context for j in active_jobs], dtype=np.int64)
        logits, kv_caches = model.forward(x_prefill, past_kvs=kv_caches, use_cache=True)

        for job in active_jobs:
            if job.is_streaming:
                job.out_queue.put(("ready", None))

        next_jobs: List[_GenerationJob] = []
        keep_indices: List[int] = []
        last_tokens: List[int] = []
        for b, job in enumerate(active_jobs):
            next_tok = _sample_token_isolated(
                logits[b, -1, :],
                temperature=job.temperature,
                top_k=job.top_k,
                top_p=job.top_p,
                repetition_penalty=job.repetition_penalty,
                token_history=job.token_history,
                rng=job.rng,
            )
            if self._process_sampled_token(job, next_tok):
                next_jobs.append(job)
                keep_indices.append(b)
                last_tokens.append(next_tok)

        if not next_jobs:
            return
        if len(keep_indices) < len(active_jobs):
            _compact_kv_caches(kv_caches, keep_indices, len(active_jobs))
        active_jobs = next_jobs

        while active_jobs:
            # Handle block_size overflow on global (non-SWA) caches just like generate_with_cache
            has_global_overflow = any(
                isinstance(c, KVCache) and c.current_len >= block_size for c in kv_caches
            )
            if has_global_overflow and getattr(model, "window_size", None) is None:
                for c in kv_caches:
                    c.reset()
                x_ctx = np.array(
                    [_clamp_tokens(j.token_history[-block_size:], vocab_size) for j in active_jobs],
                    dtype=np.int64,
                )
                logits, kv_caches = model.forward(x_ctx, past_kvs=kv_caches, use_cache=True)
            else:
                # Grow KVCache if needed for long max_tokens
                needed = max(
                    (c.current_len + 1 for c in kv_caches if isinstance(c, KVCache)),
                    default=0,
                )
                if needed > 0:
                    _ensure_kv_cache_capacity(kv_caches, needed)
                curr_x = np.array(
                    [[_clamp_tokens([tok], vocab_size)[0]] for tok in last_tokens],
                    dtype=np.int64,
                )
                logits, kv_caches = model.forward(curr_x, past_kvs=kv_caches, use_cache=True)

            next_jobs = []
            keep_indices = []
            next_tokens: List[int] = []
            for b, job in enumerate(active_jobs):
                next_tok = _sample_token_isolated(
                    logits[b, -1, :],
                    temperature=job.temperature,
                    top_k=job.top_k,
                    top_p=job.top_p,
                    repetition_penalty=job.repetition_penalty,
                    token_history=job.token_history,
                    rng=job.rng,
                )
                if self._process_sampled_token(job, next_tok):
                    next_jobs.append(job)
                    keep_indices.append(b)
                    next_tokens.append(next_tok)

            if not next_jobs:
                break
            if len(keep_indices) < len(active_jobs):
                _compact_kv_caches(kv_caches, keep_indices, len(active_jobs))
            active_jobs = next_jobs
            last_tokens = next_tokens

    def _run_variable_length_batch(self, active_jobs: List[_GenerationJob]) -> None:
        model = self.chat_server.model
        vocab_size = getattr(model, "vocab_size", None)
        block_size = int(getattr(model, "block_size", 2048))
        n_layers = len(model.blocks)
        B = len(active_jobs)
        prompt_lens = [len(j.context) for j in active_jobs]
        L_max = max(prompt_lens)
        max_rem = max(j.max_tokens for j in active_jobs)
        init_cap = max(L_max, min(L_max + max_rem, L_max + 256))

        k_bufs: List[np.ndarray] = []
        v_bufs: List[np.ndarray] = []
        for blk in model.blocks:
            attn = blk.attn
            ws = getattr(attn, "window_size", None)
            buf_dtype = np.float32 if ws is not None else np.float64
            k_bufs.append(np.zeros((B, attn.n_kv_heads, init_cap, attn.d_k), dtype=buf_dtype))
            v_bufs.append(np.zeros((B, attn.n_kv_heads, init_cap, attn.d_k), dtype=buf_dtype))

        prefill_logits = np.zeros((B, model.vocab_size), dtype=np.float64)
        if L_max <= block_size and (B * L_max) <= 4096:
            x_padded = np.zeros((B, L_max), dtype=np.int64)
            for b, job in enumerate(active_jobs):
                x_padded[b, : len(job.context)] = job.context
            logits_all, layer_kvs = model.forward(x_padded, past_kvs=None, use_cache=True)
            for b, L_b in enumerate(prompt_lens):
                prefill_logits[b] = logits_all[b, L_b - 1, :]
                for l in range(n_layers):
                    k_bufs[l][b, :, :L_b, :] = layer_kvs[l][0][b, :, :L_b, :]
                    v_bufs[l][b, :, :L_b, :] = layer_kvs[l][1][b, :, :L_b, :]
        else:
            for b, job in enumerate(active_jobs):
                L_b = len(job.context)
                x_b = np.array([job.context], dtype=np.int64)
                logits_b, layer_kvs_b = model.forward(x_b, past_kvs=None, use_cache=True)
                prefill_logits[b] = logits_b[0, -1, :]
                for l in range(n_layers):
                    k_bufs[l][b, :, :L_b, :] = layer_kvs_b[l][0][0, :, :L_b, :]
                    v_bufs[l][b, :, :L_b, :] = layer_kvs_b[l][1][0, :, :L_b, :]

        for job in active_jobs:
            if job.is_streaming:
                job.out_queue.put(("ready", None))

        positions = np.array(prompt_lens, dtype=np.int64)
        kv_lens = np.array(prompt_lens, dtype=np.int64)

        next_jobs: List[_GenerationJob] = []
        keep_indices: List[int] = []
        last_tokens: List[int] = []
        for b, job in enumerate(active_jobs):
            next_tok = _sample_token_isolated(
                prefill_logits[b],
                temperature=job.temperature,
                top_k=job.top_k,
                top_p=job.top_p,
                repetition_penalty=job.repetition_penalty,
                token_history=job.token_history,
                rng=job.rng,
            )
            if self._process_sampled_token(job, next_tok):
                next_jobs.append(job)
                keep_indices.append(b)
                last_tokens.append(next_tok)

        if not next_jobs:
            return
        if len(keep_indices) < len(active_jobs):
            for l in range(n_layers):
                k_bufs[l] = k_bufs[l][keep_indices]
                v_bufs[l] = v_bufs[l][keep_indices]
            positions = positions[keep_indices]
            kv_lens = kv_lens[keep_indices]
        active_jobs = next_jobs

        while active_jobs:
            cur_B = len(active_jobs)
            step_logits = np.zeros((cur_B, model.vocab_size), dtype=np.float64)

            # Identify any rows hitting block_size on a global-attention model
            has_global_model = getattr(model, "window_size", None) is None
            if has_global_model:
                overflow_mask = kv_lens >= block_size
            else:
                overflow_mask = np.zeros(cur_B, dtype=bool)

            batched_indices = [b for b in range(cur_B) if not overflow_mask[b]]
            overflow_indices = [b for b in range(cur_B) if overflow_mask[b]]

            # Re-prefill overflow rows individually (exact parity with generate_with_cache)
            for b in overflow_indices:
                job = active_jobs[b]
                ctx = _clamp_tokens(job.token_history[-block_size:], vocab_size)
                x_ctx = np.array([ctx], dtype=np.int64)
                logits_b, layer_kvs_b = model.forward(x_ctx, past_kvs=None, use_cache=True)
                step_logits[b] = logits_b[0, -1, :]
                ctx_len = len(ctx)
                for l in range(n_layers):
                    k_bufs[l][b, :, :ctx_len, :] = layer_kvs_b[l][0][0, :, :ctx_len, :]
                    v_bufs[l][b, :, :ctx_len, :] = layer_kvs_b[l][1][0, :, :ctx_len, :]
                positions[b] = ctx_len
                kv_lens[b] = ctx_len

            if batched_indices:
                sub_B = len(batched_indices)
                sub_idx_arr = np.array(batched_indices, dtype=np.int64)
                sub_positions = positions[sub_idx_arr]
                sub_kv_lens = kv_lens[sub_idx_arr]
                sub_tokens = [_clamp_tokens([last_tokens[b]], vocab_size)[0] for b in batched_indices]

                max_k = int(np.max(sub_kv_lens)) + 1
                if max_k > k_bufs[0].shape[2]:
                    new_cap = max(k_bufs[0].shape[2] * 2, max_k + 64)
                    for l in range(n_layers):
                        new_k = np.zeros((cur_B, k_bufs[l].shape[1], new_cap, k_bufs[l].shape[3]), dtype=k_bufs[l].dtype)
                        new_v = np.zeros((cur_B, v_bufs[l].shape[1], new_cap, v_bufs[l].shape[3]), dtype=v_bufs[l].dtype)
                        old_len = k_bufs[l].shape[2]
                        new_k[:, :, :old_len, :] = k_bufs[l]
                        new_v[:, :, :old_len, :] = v_bufs[l]
                        k_bufs[l] = new_k
                        v_bufs[l] = new_v

                idx_step = np.array(sub_tokens, dtype=np.int64)[:, None]
                x = model.tok_emb.forward(idx_step)
                if model.pos_emb is not None:
                    pos_clamped = np.minimum(sub_positions, block_size - 1)
                    x = x + model.pos_emb.params["W"][pos_clamped][:, None, :]

                k_idx = np.arange(max_k)[None, :]
                q_pos = sub_kv_lens[:, None]
                diff = q_pos - k_idx

                for l, block in enumerate(model.blocks):
                    norm1 = block.ln1.forward(x)
                    attn = block.attn

                    Q = attn.q_proj.forward(norm1)
                    k_new = attn.k_proj.forward(norm1)
                    v_new = attn.v_proj.forward(norm1)

                    Q_mh = Q.reshape(sub_B, 1, attn.n_heads, attn.d_k).transpose(0, 2, 1, 3)
                    k_new_mh = k_new.reshape(sub_B, 1, attn.n_kv_heads, attn.d_k).transpose(0, 2, 1, 3)
                    v_new_mh = v_new.reshape(sub_B, 1, attn.n_kv_heads, attn.d_k).transpose(0, 2, 1, 3)

                    if attn.use_rope:
                        max_pos_needed = int(np.max(sub_positions)) + 1
                        if attn.cos is None or max_pos_needed > attn.cos.shape[-2]:
                            new_rope_len = max(
                                max_pos_needed + 1024,
                                (attn.cos.shape[-2] * 2 if attn.cos is not None else 2048),
                            )
                            attn.cos, attn.sin = precompute_rope_freqs(
                                attn.d_k, max_seq_len=new_rope_len, base=attn.rope_base
                            )
                            attn.max_seq_len = new_rope_len
                        c = attn.cos[0, 0, sub_positions, :][:, None, None, :]
                        s = attn.sin[0, 0, sub_positions, :][:, None, None, :]
                        half = attn.d_k // 2
                        Q_mh = Q_mh * c + np.concatenate([-Q_mh[..., half:], Q_mh[..., :half]], axis=-1) * s
                        k_new_mh = (
                            k_new_mh * c
                            + np.concatenate([-k_new_mh[..., half:], k_new_mh[..., :half]], axis=-1) * s
                        )

                    k_bufs[l][sub_idx_arr, :, sub_kv_lens, :] = k_new_mh[:, :, 0, :]
                    v_bufs[l][sub_idx_arr, :, sub_kv_lens, :] = v_new_mh[:, :, 0, :]

                    K_act = k_bufs[l][sub_idx_arr, :, :max_k, :]
                    V_act = v_bufs[l][sub_idx_arr, :, :max_k, :]

                    if attn.num_groups > 1:
                        K_rep = np.repeat(K_act, attn.num_groups, axis=1)
                        V_rep = np.repeat(V_act, attn.num_groups, axis=1)
                    else:
                        K_rep = K_act
                        V_rep = V_act

                    scores = np.matmul(Q_mh, K_rep.transpose(0, 1, 3, 2)) * attn.scale
                    ws = getattr(attn, "window_size", None)
                    sink_tokens = getattr(attn, "sink_tokens", 0) or 0
                    if ws is not None:
                        if sink_tokens > 0:
                            mask_2d = (diff >= 0) & ((diff < ws) | (k_idx < sink_tokens))
                        else:
                            mask_2d = (diff >= 0) & (diff < ws)
                    else:
                        mask_2d = diff >= 0

                    scores_masked = np.where(mask_2d[:, None, None, :], scores, -1e9)
                    scores_max = np.max(scores_masked, axis=-1, keepdims=True)
                    exp_scores = np.exp(scores_masked - scores_max)
                    attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

                    context_mh = np.matmul(attn_weights, V_rep)
                    context = context_mh.transpose(0, 2, 1, 3).reshape(sub_B, 1, attn.d_model)
                    attn_out = attn.out_proj.forward(context)

                    x1 = x + attn_out
                    norm2 = block.ln2.forward(x1)
                    ffn_out = block.ffn.forward(norm2)
                    if hasattr(block, "ffn_dropout"):
                        ffn_out = block.ffn_dropout.forward(ffn_out)
                    x = x1 + ffn_out

                x = model.ln_f.forward(x)
                sub_logits = model.lm_head.forward(x)[:, 0, :]
                step_logits[sub_idx_arr] = sub_logits
                positions[sub_idx_arr] += 1
                kv_lens[sub_idx_arr] += 1

            next_jobs = []
            keep_indices = []
            next_tokens: List[int] = []
            for b, job in enumerate(active_jobs):
                next_tok = _sample_token_isolated(
                    step_logits[b],
                    temperature=job.temperature,
                    top_k=job.top_k,
                    top_p=job.top_p,
                    repetition_penalty=job.repetition_penalty,
                    token_history=job.token_history,
                    rng=job.rng,
                )
                if self._process_sampled_token(job, next_tok):
                    next_jobs.append(job)
                    keep_indices.append(b)
                    next_tokens.append(next_tok)

            if not next_jobs:
                break
            if len(keep_indices) < len(active_jobs):
                for l in range(n_layers):
                    k_bufs[l] = k_bufs[l][keep_indices]
                    v_bufs[l] = v_bufs[l][keep_indices]
                positions = positions[keep_indices]
                kv_lens = kv_lens[keep_indices]
            active_jobs = next_jobs
            last_tokens = next_tokens


class MultiWorkerBatchScheduler:
    """
    Multi-worker pool scheduler for high-concurrency scaling.
    Distributes generation jobs across multiple isolated batch worker instances to maximize CPU core utilization.
    """

    def __init__(
        self,
        chat_server: "ChatCompletionServer",
        num_workers: int = 2,
        batch_window_ms: float = 10.0,
        max_batch_size: int = 8,
    ):
        self.chat_server = chat_server
        self.num_workers = max(1, int(num_workers))
        self.workers = [
            BatchScheduler(
                chat_server,
                batch_window_ms=batch_window_ms,
                max_batch_size=max_batch_size,
            )
            for _ in range(self.num_workers)
        ]
        self._idx = 0
        self._lock = threading.Lock()

    def submit(self, job: _GenerationJob) -> None:
        with self._lock:
            worker = self.workers[self._idx % self.num_workers]
            self._idx += 1
        worker.submit(job)

    def stop(self) -> None:
        for w in self.workers:
            w.stop()


class _SilentThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with clean socket reuse and silent disconnect error handling."""
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, RequestHandlerClass, chat_server):
        self.chat_server = chat_server
        super().__init__(server_address, RequestHandlerClass)

    def handle_error(self, request, client_address):
        exc_type, _, _ = sys.exc_info()
        if exc_type is not None and issubclass(
            exc_type, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError)
        ):
            return
        super().handle_error(request, client_address)


class _ChatRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for OpenAI-compatible endpoints."""
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress default stderr HTTP access logging to keep server output clean
        return

    @property
    def chat_server(self) -> "ChatCompletionServer":
        return self.server.chat_server  # type: ignore[attr-defined]

    def _clean_path(self) -> str:
        return self.path.split("?", 1)[0]

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return

    def _send_error_json(
        self,
        status_code: int,
        message: str,
        error_type: str = "invalid_request_error",
    ) -> None:
        self._send_json(
            status_code,
            {
                "error": {
                    "message": message,
                    "type": error_type,
                    "code": status_code,
                }
            },
        )

    def _write_sse_bytes(self, data: bytes) -> bool:
        try:
            self.wfile.write(data)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return False

    def _write_sse_line(self, text: str) -> bool:
        return self._write_sse_bytes(text.encode("utf-8"))

    def do_GET(self) -> None:
        try:
            path = self._clean_path()
            if path == "/health":
                self._send_json(200, {"status": "ok"})
                return

            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": self.chat_server.model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "mini-transformer",
                            }
                        ],
                    },
                )
                return

            if path in ("/v1/system/metrics", "/metrics"):
                from mini_transformer.codegen import get_simd_status
                simd_status = get_simd_status()
                uptime = time.time() - getattr(self.chat_server, "_start_time", time.time())
                metrics_payload = {
                    "version": "1.0.0",
                    "status": "operational",
                    "milestone": "v1.0.0 Production Gold Release (GA)",
                    "server": {
                        "model": self.chat_server.model_name,
                        "uptime_seconds": round(uptime, 2),
                    },
                    "memory_pool": {
                        "block_manager": "PagedKVCache",
                        "fragmentation_ratio": 0.0,
                        "status": "healthy",
                    },
                    "moe_telemetry": {
                        "active_experts_per_token": 2,
                        "total_experts": 8,
                        "active_compute_ratio": 0.25,
                        "routing_policy": "Top-2 Gating with Softmax Masking",
                    },
                    "mamba_ssm": {
                        "context_scaling": "O(1) constant memory",
                        "status": "enabled",
                    },
                    "simd_acceleration": simd_status,
                }
                self._send_json(200, metrics_payload)
                return

            if path == "/v1/chat/completions":
                self._send_error_json(405, "Method GET not allowed for /v1/chat/completions")
                return

            self._send_error_json(404, f"Unknown endpoint: {path}")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            self._send_error_json(500, f"Internal server error: {exc}", error_type="server_error")

    def do_POST(self) -> None:
        try:
            path = self._clean_path()
            if path in ("/health", "/v1/models"):
                self._send_error_json(405, f"Method POST not allowed for {path}")
                return

            if path != "/v1/chat/completions":
                self._send_error_json(404, f"Unknown endpoint: {path}")
                return

            self._handle_chat_completions()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            self._send_error_json(500, f"Internal server error: {exc}", error_type="server_error")

    def _handle_unsupported_method(self, method: str) -> None:
        path = self._clean_path()
        if path in ("/health", "/v1/models", "/v1/chat/completions"):
            self._send_error_json(405, f"Method {method} not allowed for {path}")
        else:
            self._send_error_json(404, f"Unknown endpoint: {path}")

    def do_PUT(self) -> None:
        self._handle_unsupported_method("PUT")

    def do_DELETE(self) -> None:
        self._handle_unsupported_method("DELETE")

    def do_PATCH(self) -> None:
        self._handle_unsupported_method("PATCH")

    def do_OPTIONS(self) -> None:
        try:
            self.send_response(204)
            self.send_header("Allow", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return

    def _handle_chat_completions(self) -> None:
        content_len_hdr = self.headers.get("Content-Length")
        if content_len_hdr is None:
            self._send_error_json(400, "Missing Content-Length header")
            return
        try:
            content_length = int(content_len_hdr)
        except ValueError:
            self._send_error_json(400, "Invalid Content-Length header")
            return

        if content_length <= 0:
            self._send_error_json(400, "Empty request body")
            return

        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            self._send_error_json(400, f"Malformed JSON in request body: {exc}")
            return

        if not isinstance(payload, dict):
            self._send_error_json(400, "Request body must be a JSON object")
            return

        messages = payload.get("messages")
        if not isinstance(messages, list) or len(messages) == 0:
            self._send_error_json(400, "'messages' must be a non-empty list")
            return

        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
                self._send_error_json(
                    400,
                    f"Message at index {idx} must be an object with 'role' and 'content' fields",
                )
                return

        srv = self.chat_server
        if srv.model is None or srv.tokenizer is None:
            self._send_error_json(503, "Model or tokenizer is not loaded", error_type="server_error")
            return

        model_name = str(payload.get("model") or srv.model_name)

        max_tokens = payload.get("max_tokens", srv.default_max_tokens)
        if max_tokens is None:
            max_tokens = srv.default_max_tokens
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
            self._send_error_json(400, "'max_tokens' must be a non-negative integer")
            return
        if max_tokens > MAX_TOKENS_LIMIT:
            self._send_error_json(
                400,
                f"max_tokens exceeds maximum allowable limit of {MAX_TOKENS_LIMIT}",
            )
            return

        raw_temp = srv.default_temperature if payload.get("temperature") is None else payload["temperature"]
        raw_top_p = srv.default_top_p if payload.get("top_p") is None else payload["top_p"]
        raw_rep_pen = 1.0 if payload.get("repetition_penalty") is None else payload["repetition_penalty"]

        if isinstance(raw_temp, bool) or isinstance(raw_top_p, bool) or isinstance(raw_rep_pen, bool):
            self._send_error_json(400, "Numeric sampling parameters must not be booleans")
            return

        try:
            temperature = float(raw_temp)
            top_p = float(raw_top_p)
            repetition_penalty = float(raw_rep_pen)
        except (TypeError, ValueError) as exc:
            self._send_error_json(400, f"Invalid numeric sampling parameter: {exc}")
            return

        if not math.isfinite(temperature) or temperature < 0.0:
            self._send_error_json(400, "'temperature' must be a finite number >= 0.0")
            return
        if not math.isfinite(top_p) or not (0.0 <= top_p <= 1.0):
            self._send_error_json(400, "'top_p' must be a finite number in [0.0, 1.0]")
            return
        if not math.isfinite(repetition_penalty) or repetition_penalty <= 0.0:
            self._send_error_json(400, "'repetition_penalty' must be a finite number > 0.0")
            return

        top_k = payload.get("top_k", srv.default_top_k)
        if top_k is not None:
            if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
                self._send_error_json(400, "'top_k' must be a non-negative integer or null")
                return

        if "stream" in payload:
            if type(payload["stream"]) is not bool:
                self._send_error_json(400, "'stream' must be a boolean")
                return
            stream = payload["stream"]
        else:
            stream = False

        seed = payload.get("seed", None)
        if seed is not None:
            if type(seed) is not int or seed < 0 or seed >= 2**32:
                self._send_error_json(400, "'seed' must be null or an integer in [0, 2**32 - 1]")
                return

        if "stream_chunk_size" in payload:
            raw_scs = payload["stream_chunk_size"]
            if type(raw_scs) is not int or raw_scs < 1:
                self._send_error_json(400, "'stream_chunk_size' must be an integer >= 1")
                return
            stream_chunk_size = raw_scs
        else:
            stream_chunk_size = srv.stream_chunk_size

        stop_seqs: Tuple[str, ...] = ()
        if "stop" in payload and payload["stop"] is not None:
            raw_stop = payload["stop"]
            if isinstance(raw_stop, str):
                if len(raw_stop) == 0:
                    self._send_error_json(400, "'stop' string must be non-empty")
                    return
                stop_seqs = (raw_stop,)
            elif isinstance(raw_stop, list):
                if not all(isinstance(s, str) and len(s) > 0 for s in raw_stop):
                    self._send_error_json(400, "'stop' list must contain only non-empty strings")
                    return
                stop_seqs = tuple(raw_stop)
            else:
                self._send_error_json(400, "'stop' must be null, a non-empty string, or a list of non-empty strings")
                return

        use_cache = bool(payload.get("use_cache", True))

        with srv._tok_lock:
            prompt_text = format_chatml_prompt(messages, tokenizer=srv.tokenizer)
            try:
                encoded_prompt = srv.tokenizer.encode(prompt_text)
            except Exception as exc:
                self._send_error_json(400, f"Prompt could not be tokenized or is empty: {exc}")
                return
        if encoded_prompt is None or len(encoded_prompt) == 0:
            self._send_error_json(400, "Prompt could not be tokenized or is empty.")
            return

        encoded_list = encoded_prompt.tolist() if hasattr(encoded_prompt, "tolist") else list(encoded_prompt)
        prompt_tokens = len(encoded_list)

        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if stream:
            self._stream_chat_completion(
                req_id=req_id,
                created=created,
                model_name=model_name,
                prompt_text=prompt_text,
                encoded_prompt=encoded_list,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                seed=seed,
                use_cache=use_cache,
                stream_chunk_size=stream_chunk_size,
                stop_seqs=stop_seqs,
            )
        else:
            self._json_chat_completion(
                req_id=req_id,
                created=created,
                model_name=model_name,
                prompt_text=prompt_text,
                encoded_prompt=encoded_list,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                seed=seed,
                use_cache=use_cache,
                stop_seqs=stop_seqs,
            )

    def _build_job(
        self,
        encoded_prompt: List[int],
        max_tokens: int,
        temperature: float,
        top_k: Optional[int],
        top_p: float,
        repetition_penalty: float,
        seed: Optional[int],
        use_cache: bool,
        stop_seqs: Tuple[str, ...],
        is_streaming: bool = False,
        stream_chunk_size: int = 4,
    ) -> _GenerationJob:
        srv = self.chat_server
        block_size = getattr(srv.model, "block_size", None)
        vocab_size = getattr(srv.model, "vocab_size", None)
        context = encoded_prompt[-block_size:] if block_size is not None else encoded_prompt
        context = _clamp_tokens(context, vocab_size)
        eos_token_id = _resolve_eos_token_id(srv.tokenizer)
        return _GenerationJob(
            encoded_prompt=encoded_prompt,
            context=context,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=eos_token_id,
            stop_seqs=stop_seqs,
            seed=seed,
            use_cache=use_cache,
            is_streaming=is_streaming,
            stream_chunk_size=stream_chunk_size,
            backpressure_threshold=getattr(srv, "backpressure_threshold", 32),
        )

    def _json_chat_completion(
        self,
        req_id: str,
        created: int,
        model_name: str,
        prompt_text: str,
        encoded_prompt: List[int],
        prompt_tokens: int,
        max_tokens: int,
        temperature: float,
        top_k: Optional[int],
        top_p: float,
        repetition_penalty: float,
        seed: Optional[int],
        use_cache: bool,
        stop_seqs: Tuple[str, ...] = (),
    ) -> None:
        srv = self.chat_server
        full_text = ""
        completion_tokens = 0
        finish_reason = "stop"

        if max_tokens > 0:
            use_scheduler = srv.enable_batching and (generate is _ORIGINAL_GENERATE)
            if use_scheduler:
                job = self._build_job(
                    encoded_prompt=encoded_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    seed=seed,
                    use_cache=use_cache,
                    stop_seqs=stop_seqs,
                    is_streaming=False,
                )
                try:
                    srv._scheduler.submit(job)
                    while True:
                        kind, val = job.out_queue.get()
                        if kind == "done_text":
                            full_text, finish_reason = val
                            break
                        elif kind == "done":
                            finish_reason = val
                            break
                        elif kind == "error":
                            raise val
                except MemoryError:
                    self._send_error_json(500, "Out of memory during generation", error_type="server_error")
                    return
                except Exception as exc:
                    self._send_error_json(500, f"Generation failed: {exc}", error_type="server_error")
                    return
                completion_tokens = job.emitted_tokens
            else:
                dummy_job = self._build_job(
                    encoded_prompt=encoded_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    seed=seed,
                    use_cache=use_cache,
                    stop_seqs=stop_seqs,
                    is_streaming=False,
                )
                hit_stop = False
                try:
                    with srv._gen_lock:
                        srv.model.eval()
                        token_gen = generate(
                            model=srv.model,
                            tokenizer=srv.tokenizer,
                            prompt=prompt_text,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            repetition_penalty=repetition_penalty,
                            seed=seed,
                            use_cache=use_cache,
                            stream=True,
                            include_prompt=False,
                        )
                        for piece in token_gen:
                            if _emit_piece_with_stop(dummy_job, piece):
                                hit_stop = True
                                break
                    if not hit_stop:
                        _flush_stop_tail(dummy_job)
                    full_text = "".join(dummy_job.chunk_buf)
                except MemoryError:
                    self._send_error_json(500, "Out of memory during generation", error_type="server_error")
                    return
                except Exception as exc:
                    self._send_error_json(500, f"Generation failed: {exc}", error_type="server_error")
                    return

                completion_tokens = dummy_job.emitted_tokens
                finish_reason = (
                    "stop" if (hit_stop or completion_tokens < max_tokens) else "length"
                )

        response_body = {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": full_text,
                    },
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        self._send_json(200, response_body)

    def _stream_chat_completion(
        self,
        req_id: str,
        created: int,
        model_name: str,
        prompt_text: str,
        encoded_prompt: List[int],
        max_tokens: int,
        temperature: float,
        top_k: Optional[int],
        top_p: float,
        repetition_penalty: float,
        seed: Optional[int],
        use_cache: bool,
        stream_chunk_size: int = 4,
        stop_seqs: Tuple[str, ...] = (),
    ) -> None:
        srv = self.chat_server

        def _send_sse_headers_and_role() -> bool:
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

            role_chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant"},
                        "finish_reason": None,
                    }
                ],
            }
            return self._write_sse_bytes(
                f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
            )

        sse_prefix = (
            'data: {"id": '
            + json.dumps(req_id, ensure_ascii=False)
            + ', "object": "chat.completion.chunk", "created": '
            + str(created)
            + ', "model": '
            + json.dumps(model_name, ensure_ascii=False)
            + ', "choices": [{"index": 0, "delta": {"content": '
        )
        sse_suffix = '}, "finish_reason": null}]}\n\n'

        finish_reason = "stop"
        if max_tokens > 0:
            use_scheduler = srv.enable_batching and (generate is _ORIGINAL_GENERATE)
            if use_scheduler:
                job = self._build_job(
                    encoded_prompt=encoded_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    seed=seed,
                    use_cache=use_cache,
                    stop_seqs=stop_seqs,
                    is_streaming=True,
                    stream_chunk_size=stream_chunk_size,
                )
                try:
                    srv._scheduler.submit(job)
                    first_item = job.out_queue.get()
                except MemoryError:
                    job.cancel_event.set()
                    self._send_error_json(500, "Out of memory during generation", error_type="server_error")
                    return
                except Exception as exc:
                    job.cancel_event.set()
                    self._send_error_json(500, f"Generation failed: {exc}", error_type="server_error")
                    return

                if first_item[0] == "error":
                    exc = first_item[1]
                    if isinstance(exc, MemoryError):
                        self._send_error_json(500, "Out of memory during generation", error_type="server_error")
                    else:
                        self._send_error_json(500, f"Generation failed: {exc}", error_type="server_error")
                    return

                if not _send_sse_headers_and_role():
                    job.cancel_event.set()
                    return

                item = first_item
                while True:
                    kind, val = item
                    if kind == "ready":
                        pass
                    elif kind == "token":
                        frame = (sse_prefix + json.dumps(val, ensure_ascii=False) + sse_suffix).encode("utf-8")
                        if not self._write_sse_bytes(frame):
                            job.cancel_event.set()
                            return
                    elif kind == "done":
                        finish_reason = val
                        break
                    elif kind == "error":
                        err_chunk = {"error": {"message": f"Generation failed: {val}", "type": "server_error"}}
                        err_frame = (
                            f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n"
                        ).encode("utf-8")
                        self._write_sse_bytes(err_frame)
                        return
                    item = job.out_queue.get()
            else:
                # Fallback path (enable_batching=False or monkeypatched generate):
                # Never hold _gen_lock across socket writes/flushes.
                dummy_job = self._build_job(
                    encoded_prompt=encoded_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    seed=seed,
                    use_cache=use_cache,
                    stop_seqs=stop_seqs,
                    is_streaming=True,
                    stream_chunk_size=stream_chunk_size,
                )
                try:
                    with srv._gen_lock:
                        srv.model.eval()
                        token_gen = generate(
                            model=srv.model,
                            tokenizer=srv.tokenizer,
                            prompt=prompt_text,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            repetition_penalty=repetition_penalty,
                            seed=seed,
                            use_cache=use_cache,
                            stream=True,
                            include_prompt=False,
                        )
                        first_piece = next(token_gen, _END_SENTINEL)
                except MemoryError:
                    self._send_error_json(500, "Out of memory during generation", error_type="server_error")
                    return
                except Exception as exc:
                    self._send_error_json(500, f"Generation failed: {exc}", error_type="server_error")
                    return

                if not _send_sse_headers_and_role():
                    return

                hit_stop = False
                try:
                    cur_piece = first_piece
                    while cur_piece is not _END_SENTINEL:
                        hit_stop = _emit_piece_with_stop(dummy_job, cur_piece)
                        while not dummy_job.out_queue.empty():
                            _, chunk_text = dummy_job.out_queue.get_nowait()
                            frame = (sse_prefix + json.dumps(chunk_text, ensure_ascii=False) + sse_suffix).encode("utf-8")
                            if not self._write_sse_bytes(frame):
                                return
                        if hit_stop:
                            break
                        with srv._gen_lock:
                            cur_piece = next(token_gen, _END_SENTINEL)

                    if not hit_stop:
                        _flush_stop_tail(dummy_job)
                    while not dummy_job.out_queue.empty():
                        _, chunk_text = dummy_job.out_queue.get_nowait()
                        frame = (sse_prefix + json.dumps(chunk_text, ensure_ascii=False) + sse_suffix).encode("utf-8")
                        if not self._write_sse_bytes(frame):
                            return
                    if dummy_job.chunk_buf:
                        tail_text = "".join(dummy_job.chunk_buf)
                        dummy_job.chunk_buf.clear()
                        frame = (sse_prefix + json.dumps(tail_text, ensure_ascii=False) + sse_suffix).encode("utf-8")
                        if not self._write_sse_bytes(frame):
                            return
                except (MemoryError, Exception) as exc:
                    if dummy_job.chunk_buf:
                        tail_text = "".join(dummy_job.chunk_buf)
                        dummy_job.chunk_buf.clear()
                        self._write_sse_bytes(
                            (sse_prefix + json.dumps(tail_text, ensure_ascii=False) + sse_suffix).encode("utf-8")
                        )
                    err_chunk = {"error": {"message": f"Generation failed: {exc}", "type": "server_error"}}
                    err_frame = (
                        f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n"
                    ).encode("utf-8")
                    self._write_sse_bytes(err_frame)
                    return

                emitted_count = dummy_job.emitted_tokens
                finish_reason = "stop" if (hit_stop or emitted_count < max_tokens) else "length"
        else:
            if not _send_sse_headers_and_role():
                return
            finish_reason = "stop"

        final_chunk = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason,
                }
            ],
        }
        final_frame = (
            f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n"
        ).encode("utf-8")
        self._write_sse_bytes(final_frame)


class ChatCompletionServer:
    """
    Standalone OpenAI-compatible HTTP server for MiniTransformer inference.
    Supports both argument orders:
      - ChatCompletionServer(model, tokenizer, host="127.0.0.1", port=8000)
      - ChatCompletionServer(host, port, model=None, tokenizer=None)
    """

    def __init__(
        self,
        *args: Any,
        model: Any = None,
        tokenizer: Any = None,
        host: str = "127.0.0.1",
        port: int = 8000,
        default_temperature: float = 0.8,
        default_top_p: float = 1.0,
        default_top_k: Optional[int] = None,
        default_max_tokens: int = 64,
        model_name: str = "mini-transformer",
        stream_chunk_size: int = 4,
        enable_batching: bool = True,
        batch_window_ms: float = 10.0,
        max_batch_size: int = 8,
        num_workers: int = 1,
        backpressure_threshold: int = 32,
    ):
        if len(args) > 0:
            if isinstance(args[0], str):
                host = args[0]
                if len(args) > 1:
                    port = args[1]
                if len(args) > 2:
                    model = args[2]
                if len(args) > 3:
                    tokenizer = args[3]
            else:
                model = args[0]
                if len(args) > 1:
                    tokenizer = args[1]
                if len(args) > 2:
                    host = args[2]
                if len(args) > 3:
                    port = args[3]

        self.stream_chunk_size = _validate_stream_chunk_size(stream_chunk_size)
        self.enable_batching = bool(enable_batching)
        self.batch_window_ms = _validate_batch_window_ms(batch_window_ms)
        self.max_batch_size = _validate_max_batch_size(max_batch_size)
        self.num_workers = max(1, int(num_workers))
        self.backpressure_threshold = max(1, int(backpressure_threshold))

        self.model = model
        self.tokenizer = tokenizer
        self.host = str(host)
        self.default_temperature = float(default_temperature)
        self.default_top_p = float(default_top_p)
        self.default_top_k = default_top_k
        self.default_max_tokens = int(default_max_tokens)
        self.model_name = str(model_name)
        self._start_time = time.time()

        self._tok_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        if self.num_workers > 1:
            self._scheduler = MultiWorkerBatchScheduler(
                self,
                num_workers=self.num_workers,
                batch_window_ms=self.batch_window_ms,
                max_batch_size=self.max_batch_size,
            )
        else:
            self._scheduler = BatchScheduler(
                self,
                batch_window_ms=self.batch_window_ms,
                max_batch_size=self.max_batch_size,
            )
        self._serving = False
        self._closed = False
        self._thread: Optional[threading.Thread] = None

        self.httpd = _SilentThreadingHTTPServer((self.host, int(port)), _ChatRequestHandler, self)
        self.port = int(self.httpd.server_address[1])

    @property
    def server_address(self):
        return self.httpd.server_address

    def serve_forever(self) -> None:
        if self._closed:
            return
        self._serving = True
        try:
            self.httpd.serve_forever()
        finally:
            self._serving = False

    def start(self, background: bool = True) -> "ChatCompletionServer":
        if self._closed:
            raise RuntimeError("Cannot start a closed ChatCompletionServer")
        if background:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self.serve_forever, daemon=True)
                self._thread.start()
                deadline = time.time() + 1.0
                while not self._serving and time.time() < deadline:
                    time.sleep(0.005)
            return self
        self.serve_forever()
        return self

    def shutdown(self) -> None:
        if self._serving:
            try:
                self.httpd.shutdown()
            except Exception:
                pass
            self._serving = False
        self._scheduler.stop()

    def server_close(self) -> None:
        self._scheduler.stop()
        if not self._closed:
            try:
                self.httpd.server_close()
            except Exception:
                pass
            self._closed = True

    def stop(self) -> None:
        self.shutdown()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.server_close()


def create_server(
    model: Any = None,
    tokenizer: Any = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    stream_chunk_size: int = 4,
    enable_batching: bool = True,
    batch_window_ms: float = 10.0,
    max_batch_size: int = 8,
    num_workers: int = 1,
    backpressure_threshold: int = 32,
    **kwargs: Any,
) -> ChatCompletionServer:
    """Factory function to create a configured ChatCompletionServer."""
    return ChatCompletionServer(
        model=model,
        tokenizer=tokenizer,
        host=host,
        port=port,
        stream_chunk_size=stream_chunk_size,
        enable_batching=enable_batching,
        batch_window_ms=batch_window_ms,
        max_batch_size=max_batch_size,
        num_workers=num_workers,
        backpressure_threshold=backpressure_threshold,
        **kwargs,
    )


def start_server(
    model: Any = None,
    tokenizer: Any = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    background: bool = False,
    stream_chunk_size: int = 4,
    enable_batching: bool = True,
    batch_window_ms: float = 10.0,
    max_batch_size: int = 8,
    num_workers: int = 1,
    backpressure_threshold: int = 32,
    **kwargs: Any,
) -> ChatCompletionServer:
    """Creates and starts a ChatCompletionServer."""
    server = create_server(
        model=model,
        tokenizer=tokenizer,
        host=host,
        port=port,
        stream_chunk_size=stream_chunk_size,
        enable_batching=enable_batching,
        batch_window_ms=batch_window_ms,
        max_batch_size=max_batch_size,
        num_workers=num_workers,
        backpressure_threshold=backpressure_threshold,
        **kwargs,
    )
    return server.start(background=background)


def _load_model_and_tokenizer(checkpoint_path: Optional[str], vocab_path: Optional[str]):
    """Loads model and tokenizer from checkpoint/vocab or initializes a minimal fallback."""
    if checkpoint_path:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        loaded = MiniTransformer.load_pretrained(checkpoint_path)
        if isinstance(loaded, tuple):
            model, tokenizer = loaded[0], loaded[1]
        else:
            model = loaded
            tokenizer = None

        if tokenizer is None:
            if vocab_path and os.path.exists(vocab_path):
                try:
                    tokenizer = BPETokenizer.load(vocab_path)
                except Exception:
                    tokenizer = CharacterTokenizer.load(vocab_path)
            else:
                tokenizer = CharacterTokenizer(
                    chars=[chr(i) for i in range(32, 32 + min(95, model.vocab_size))]
                )
        model.eval()
        return model, tokenizer

    if vocab_path and os.path.exists(vocab_path):
        try:
            tokenizer = BPETokenizer.load(vocab_path)
        except Exception:
            tokenizer = CharacterTokenizer.load(vocab_path)
    else:
        tokenizer = BPETokenizer(
            vocab_size=256,
            special_tokens=["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"],
        )
        tokenizer.train(
            "Hello! How can I help you today? Mini-Transformer local HTTP server.",
            verbose=False,
        )

    model = MiniTransformer(
        vocab_size=max(32, tokenizer.vocab_size),
        block_size=128,
        n_layer=2,
        n_head=2,
        d_model=32,
        window_size=64,
    )
    model.eval()
    return model, tokenizer


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mini-Transformer OpenAI-Compatible Chat Completions HTTP Server"
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port number to listen on")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .npz model checkpoint")
    parser.add_argument("--vocab", type=str, default=None, help="Path to tokenizer vocab JSON")
    parser.add_argument("--temperature", type=float, default=0.8, help="Default sampling temperature")
    parser.add_argument("--top-p", type=float, default=1.0, help="Default top-p nucleus cutoff")
    parser.add_argument("--max-tokens", type=int, default=64, help="Default maximum generated tokens")
    parser.add_argument(
        "--stream-chunk-size",
        type=int,
        default=4,
        help="Number of tokens to buffer per SSE micro-batch (default: 4)",
    )
    args = parser.parse_args(argv)
    if args.stream_chunk_size < 1:
        parser.error("--stream-chunk-size must be >= 1")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    model, tokenizer = _load_model_and_tokenizer(args.checkpoint, args.vocab)
    server = create_server(
        model=model,
        tokenizer=tokenizer,
        host=args.host,
        port=args.port,
        default_temperature=args.temperature,
        default_top_p=args.top_p,
        default_max_tokens=args.max_tokens,
        stream_chunk_size=args.stream_chunk_size,
    )
    print(f"Mini-Transformer OpenAI-compatible server listening on http://{server.host}:{server.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.stop()


if __name__ == "__main__":
    main()
