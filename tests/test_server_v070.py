"""
Comprehensive v0.7.0 Test Suite for Concurrent Request Batching & Chunked SSE Streaming Server.

Covers:
1. stream_chunk_size configuration (ChatCompletionServer, create_server, start_server, CLI) and validation
2. Exact text/byte equivalence between non-streaming and chunked SSE across stream_chunk_size values,
   partial tails, max_tokens=0, early EOS, finish_reason token counting, Unicode/special JSON escaping, and stop sequences
3. SSE event reduction and measured throughput speedup (stream_chunk_size=4 vs 1 at max_tokens=64)
4. Concurrent request batching (4-8 concurrent clients, equal & variable prompt lengths, streaming + non-streaming,
   RoPE + SWA + GQA, seed isolation, exact unbatched parity, model.forward spy B > 1, throughput speedup)
5. Abrupt client disconnect & mid-batch fault isolation
"""

from concurrent.futures import ThreadPoolExecutor
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer
from mini_transformer.server import (
    ChatCompletionServer,
    create_server,
    format_chatml_prompt,
    parse_args,
    start_server,
)
from mini_transformer.tokenizer import BPETokenizer, CharacterTokenizer


def _make_model_and_tokenizer(
    seed: int = 123,
    use_rope: bool = False,
    window_size: int = 16,
    n_layer: int = 1,
    n_head: int = 2,
    n_kv_heads: int = 2,
    d_model: int = 16,
    block_size: int = 128,
):
    np.random.seed(seed)
    tok = BPETokenizer(
        vocab_size=96,
        special_tokens=["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"],
    )
    tok.train(
        "Hello world! How are you today? I am fine. Testing concurrent batching and streaming SSE.",
        verbose=False,
    )
    model = MiniTransformer(
        vocab_size=max(96, tok.vocab_size),
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_kv_heads=n_kv_heads,
        d_model=d_model,
        use_rope=use_rope,
        window_size=window_size,
    )
    model.eval()
    return model, tok


def _post_json(base_url: str, payload: dict, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _post_sse(base_url: str, payload: dict, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    events = []
    content_events = []
    done_received = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        assert "text/event-stream" in resp.headers.get("Content-Type", "")
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                done_received = True
                break
            parsed = json.loads(data_str)
            events.append(parsed)
            choices = parsed.get("choices", [])
            if choices:
                delta = choices[0].get("delta", {})
                if "content" in delta:
                    content_events.append(delta["content"])
    return {
        "events": events,
        "content_events": content_events,
        "full_text": "".join(content_events),
        "done_received": done_received,
    }


@pytest.fixture
def server_and_model():
    model, tok = _make_model_and_tokenizer()
    srv = start_server(model=model, tokenizer=tok, host="127.0.0.1", port=0, background=True)
    yield srv, model, tok, f"http://127.0.0.1:{srv.port}"
    srv.stop()


class TestStreamChunkSizeConfigAndValidation:
    def test_defaults_and_custom_config(self):
        model, tok = _make_model_and_tokenizer()
        srv_default = ChatCompletionServer(model, tok, "127.0.0.1", 0)
        try:
            assert srv_default.stream_chunk_size == 4
            assert srv_default.enable_batching is True
            assert srv_default.max_batch_size == 8
            assert srv_default.batch_window_ms == pytest.approx(10.0)
        finally:
            srv_default.stop()

        srv_custom = create_server(
            model=model,
            tokenizer=tok,
            host="127.0.0.1",
            port=0,
            stream_chunk_size=8,
            enable_batching=False,
            batch_window_ms=5.0,
            max_batch_size=4,
        )
        try:
            assert srv_custom.stream_chunk_size == 8
            assert srv_custom.enable_batching is False
            assert srv_custom.batch_window_ms == pytest.approx(5.0)
            assert srv_custom.max_batch_size == 4
        finally:
            srv_custom.stop()

        # Positional order (host, port, model, tokenizer) preserved with keyword stream_chunk_size
        srv_pos = ChatCompletionServer("127.0.0.1", 0, model, tok, stream_chunk_size=2)
        try:
            assert srv_pos.model is model
            assert srv_pos.tokenizer is tok
            assert srv_pos.stream_chunk_size == 2
        finally:
            srv_pos.stop()

    def test_invalid_init_config_raises_value_error(self):
        model, tok = _make_model_and_tokenizer()
        for bad_scs in (0, -1, -5, True, False, 1.5, "4", None):
            with pytest.raises(ValueError):
                ChatCompletionServer(model=model, tokenizer=tok, host="127.0.0.1", port=0, stream_chunk_size=bad_scs)
            with pytest.raises(ValueError):
                create_server(model=model, tokenizer=tok, host="127.0.0.1", port=0, stream_chunk_size=bad_scs)

        for bad_mbs in (0, -1, True, 1.5):
            with pytest.raises(ValueError):
                ChatCompletionServer(model=model, tokenizer=tok, host="127.0.0.1", port=0, max_batch_size=bad_mbs)

        for bad_bw in (-0.1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError):
                ChatCompletionServer(model=model, tokenizer=tok, host="127.0.0.1", port=0, batch_window_ms=bad_bw)

    def test_cli_stream_chunk_size(self):
        args_default = parse_args([])
        assert args_default.stream_chunk_size == 4

        args_custom = parse_args(["--stream-chunk-size", "6"])
        assert args_custom.stream_chunk_size == 6

        with pytest.raises(SystemExit):
            parse_args(["--stream-chunk-size", "0"])

        proc = subprocess.run(
            [sys.executable, "-m", "mini_transformer.server", "--help"],
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        assert proc.returncode == 0
        assert "--stream-chunk-size" in proc.stdout

    def test_per_request_invalid_stream_chunk_size_and_stop_return_400(self, server_and_model):
        _, _, _, base_url = server_and_model

        for bad_scs in (0, -1, -3, True, False, 1.5, "4", None, [], {}):
            payload = {
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
                "max_tokens": 4,
                "stream_chunk_size": bad_scs,
            }
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=3.0)
            assert exc.value.code == 400
            err = json.loads(exc.value.read().decode("utf-8"))
            assert err["error"]["type"] == "invalid_request_error"

        for bad_stop in ("", [""], ["ok", ""], [123], 123, True, {}):
            payload = {
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 4,
                "stop": bad_stop,
            }
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=3.0)
            assert exc.value.code == 400


class TestChunkedSSEEquivalenceAndFraming:
    @pytest.mark.parametrize("chunk_size", [1, 2, 4, 7, 16])
    def test_sse_equals_non_streaming_greedy_and_seeded(self, server_and_model, chunk_size):
        _, _, _, base_url = server_and_model
        messages = [{"role": "user", "content": "Hello world!"}]

        # Greedy
        nonstream = _post_json(
            base_url,
            {
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 12,
                "stream": False,
            },
        )
        sse = _post_sse(
            base_url,
            {
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 12,
                "stream": True,
                "stream_chunk_size": chunk_size,
            },
        )
        assert sse["done_received"] is True
        assert sse["full_text"] == nonstream["choices"][0]["message"]["content"]
        assert sse["events"][0]["choices"][0]["delta"] == {"role": "assistant"}
        assert sse["events"][-1]["choices"][0]["finish_reason"] == nonstream["choices"][0]["finish_reason"]

        # Seeded stochastic
        nonstream_s = _post_json(
            base_url,
            {
                "messages": messages,
                "temperature": 0.8,
                "seed": 42,
                "max_tokens": 12,
                "stream": False,
            },
        )
        sse_s = _post_sse(
            base_url,
            {
                "messages": messages,
                "temperature": 0.8,
                "seed": 42,
                "max_tokens": 12,
                "stream": True,
                "stream_chunk_size": chunk_size,
            },
        )
        assert sse_s["done_received"] is True
        assert sse_s["full_text"] == nonstream_s["choices"][0]["message"]["content"]

    def test_partial_tail_max_tokens_zero_and_event_count_reduction(self):
        # Ensure no accidental EOS by using CharacterTokenizer without <|endoftext|>
        np.random.seed(7)
        tok = CharacterTokenizer(chars=[chr(i) for i in range(32, 127)])
        model = MiniTransformer(
            vocab_size=tok.vocab_size,
            block_size=64,
            n_layer=1,
            n_head=2,
            d_model=16,
            window_size=32,
        )
        model.eval()
        srv = start_server(model=model, tokenizer=tok, host="127.0.0.1", port=0, background=True)
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            msgs = [{"role": "user", "content": "Hello"}]

            # max_tokens=0 -> role + final(stop) + [DONE], zero content events
            sse0 = _post_sse(
                base_url,
                {"messages": msgs, "max_tokens": 0, "stream": True, "stream_chunk_size": 4},
            )
            assert sse0["done_received"] is True
            assert sse0["content_events"] == []
            assert sse0["events"][0]["choices"][0]["delta"] == {"role": "assistant"}
            assert sse0["events"][-1]["choices"][0]["finish_reason"] == "stop"

            # max_tokens=3, stream_chunk_size=4 -> 1 content event (3 tokens), finish_reason="length"
            sse3 = _post_sse(
                base_url,
                {"messages": msgs, "temperature": 0.0, "max_tokens": 3, "stream": True, "stream_chunk_size": 4},
            )
            assert len(sse3["content_events"]) == 1
            assert sse3["events"][-1]["choices"][0]["finish_reason"] == "length"

            # max_tokens=5, stream_chunk_size=4 -> 2 content events (4 + 1), finish_reason="length"
            sse5 = _post_sse(
                base_url,
                {"messages": msgs, "temperature": 0.0, "max_tokens": 5, "stream": True, "stream_chunk_size": 4},
            )
            assert len(sse5["content_events"]) == 2
            assert sse5["events"][-1]["choices"][0]["finish_reason"] == "length"

            # max_tokens=16 -> 4 content events at chunk_size=4 vs 16 at chunk_size=1
            sse16_c4 = _post_sse(
                base_url,
                {"messages": msgs, "temperature": 0.0, "max_tokens": 16, "stream": True, "stream_chunk_size": 4},
            )
            sse16_c1 = _post_sse(
                base_url,
                {"messages": msgs, "temperature": 0.0, "max_tokens": 16, "stream": True, "stream_chunk_size": 1},
            )
            assert len(sse16_c4["content_events"]) == 4
            assert len(sse16_c1["content_events"]) == 16
            assert sse16_c4["full_text"] == sse16_c1["full_text"]
            assert sse16_c4["events"][-1]["choices"][0]["finish_reason"] == "length"
        finally:
            srv.stop()

    def test_early_eos_flushes_partial_tail_with_stop_reason(self):
        # Deterministic mock model emitting tokens [1, 2, EOS(3)]
        class _EOSTokenizer:
            def __init__(self):
                self.special_tokens = {"<|endoftext|>": 3}
                self.vocab = {0: "x", 1: "Hi", 2: "!", 3: "<|endoftext|>"}

            def encode(self, text):
                return [0]

            def decode(self, ids):
                return "".join(self.vocab[int(i)] for i in ids)

        class _EOSModel:
            vocab_size = 4
            block_size = 16

            def eval(self):
                return self

            def forward(self, idx, past_kvs=None, use_cache=False):
                B, T = idx.shape
                step = 0 if past_kvs is None else past_kvs[0][0].shape[2]
                next_id = 1 if step == 0 else (2 if step == 1 else 3)
                logits = np.full((B, T, 4), -10.0, dtype=np.float64)
                logits[:, -1, next_id] = 10.0
                if use_cache:
                    k = np.zeros((B, 1, 1 if past_kvs is not None else T, 4))
                    if past_kvs is not None:
                        k = np.concatenate([past_kvs[0][0], k], axis=2)
                    return logits, [(k, k)]
                return logits

        srv = start_server(
            model=_EOSModel(),
            tokenizer=_EOSTokenizer(),
            host="127.0.0.1",
            port=0,
            background=True,
            stream_chunk_size=4,
        )
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            sse = _post_sse(
                base_url,
                {"messages": [{"role": "user", "content": "x"}], "temperature": 0.0, "max_tokens": 10, "stream": True},
            )
            nonstream = _post_json(
                base_url,
                {"messages": [{"role": "user", "content": "x"}], "temperature": 0.0, "max_tokens": 10, "stream": False},
            )
            assert sse["done_received"] is True
            assert sse["full_text"] == "Hi!"
            assert nonstream["choices"][0]["message"]["content"] == "Hi!"
            assert sse["events"][-1]["choices"][0]["finish_reason"] == "stop"
            assert nonstream["choices"][0]["finish_reason"] == "stop"
        finally:
            srv.stop()

    def test_special_characters_and_unicode_json_escaping(self):
        # Verify pre-built SSE prefix/suffix safely escapes quotes, backslashes, newlines, tabs, and Unicode
        tokens_out = ['a"b', 'c\\d\n', '\té🚀', '日本語']

        class _EscapingTokenizer:
            def __init__(self):
                self.special_tokens = {"<|endoftext|>": 99}
                self.vocab = {i + 1: t for i, t in enumerate(tokens_out)}
                self.vocab[0] = "p"

            def encode(self, _text):
                return [0]

            def decode(self, ids):
                return "".join(self.vocab[int(i)] for i in ids)

        class _FixedSeqModel:
            vocab_size = 100
            block_size = 16

            def eval(self):
                return self

            def forward(self, idx, past_kvs=None, use_cache=False):
                B, T = idx.shape
                step = 0 if past_kvs is None else past_kvs[0][0].shape[2]
                next_id = min(step + 1, len(tokens_out))
                logits = np.full((B, T, 100), -10.0, dtype=np.float64)
                logits[:, -1, next_id] = 10.0
                if use_cache:
                    k = np.zeros((B, 1, 1 if past_kvs is not None else T, 4))
                    if past_kvs is not None:
                        k = np.concatenate([past_kvs[0][0], k], axis=2)
                    return logits, [(k, k)]
                return logits

        srv = start_server(
            model=_FixedSeqModel(),
            tokenizer=_EscapingTokenizer(),
            host="127.0.0.1",
            port=0,
            background=True,
            model_name='mini-"v0.7"\\test',
            stream_chunk_size=2,
        )
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            sse = _post_sse(
                base_url,
                {"messages": [{"role": "user", "content": "p"}], "temperature": 0.0, "max_tokens": 4, "stream": True},
            )
            assert sse["done_received"] is True
            assert sse["full_text"] == "".join(tokens_out)
            assert sse["events"][1]["model"] == 'mini-"v0.7"\\test'
        finally:
            srv.stop()

    def test_stop_sequences_streaming_and_non_streaming(self):
        tokens_out = ["Hello", " ", "ST", "OP", " world"]

        class _StopTokenizer:
            def __init__(self):
                self.special_tokens = {"<|endoftext|>": 99}
                self.vocab = {i + 1: t for i, t in enumerate(tokens_out)}
                self.vocab[0] = "p"

            def encode(self, _text):
                return [0]

            def decode(self, ids):
                return "".join(self.vocab[int(i)] for i in ids)

        class _StopModel:
            vocab_size = 100
            block_size = 16

            def eval(self):
                return self

            def forward(self, idx, past_kvs=None, use_cache=False):
                B, T = idx.shape
                step = 0 if past_kvs is None else past_kvs[0][0].shape[2]
                next_id = min(step + 1, len(tokens_out))
                logits = np.full((B, T, 100), -10.0, dtype=np.float64)
                logits[:, -1, next_id] = 10.0
                if use_cache:
                    k = np.zeros((B, 1, 1 if past_kvs is not None else T, 4))
                    if past_kvs is not None:
                        k = np.concatenate([past_kvs[0][0], k], axis=2)
                    return logits, [(k, k)]
                return logits

        srv = start_server(
            model=_StopModel(),
            tokenizer=_StopTokenizer(),
            host="127.0.0.1",
            port=0,
            background=True,
            stream_chunk_size=2,
        )
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            ns = _post_json(
                base_url,
                {
                    "messages": [{"role": "user", "content": "p"}],
                    "temperature": 0.0,
                    "max_tokens": 5,
                    "stop": "STOP",
                    "stream": False,
                },
            )
            sse = _post_sse(
                base_url,
                {
                    "messages": [{"role": "user", "content": "p"}],
                    "temperature": 0.0,
                    "max_tokens": 5,
                    "stop": ["XYZ", "STOP"],
                    "stream": True,
                },
            )
            assert ns["choices"][0]["message"]["content"] == "Hello "
            assert ns["choices"][0]["finish_reason"] == "stop"
            assert sse["full_text"] == "Hello "
            assert sse["events"][-1]["choices"][0]["finish_reason"] == "stop"
        finally:
            srv.stop()


class TestSSEThroughputSpeedup:
    def test_chunked_sse_faster_than_unbatched_single_token_sse(self):
        np.random.seed(42)
        tok = CharacterTokenizer(chars=[chr(i) for i in range(32, 127)])
        model = MiniTransformer(
            vocab_size=tok.vocab_size,
            block_size=128,
            n_layer=1,
            n_head=2,
            d_model=16,
            window_size=64,
        )
        model.eval()

        srv = start_server(model=model, tokenizer=tok, host="127.0.0.1", port=0, background=True)
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            msgs = [{"role": "user", "content": "Hi"}]

            # Warmup
            for scs in (1, 4):
                _post_sse(
                    base_url,
                    {"messages": msgs, "temperature": 0.0, "max_tokens": 8, "stream": True, "stream_chunk_size": scs},
                )

            def _bench(scs: int, reps: int = 4):
                times = []
                chunks_seen = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    res = _post_sse(
                        base_url,
                        {
                            "messages": msgs,
                            "temperature": 0.0,
                            "max_tokens": 64,
                            "stream": True,
                            "stream_chunk_size": scs,
                        },
                    )
                    times.append(time.perf_counter() - t0)
                    chunks_seen.append(len(res["content_events"]))
                return float(np.median(times)), chunks_seen[0]

            t_scs1, n_events_1 = _bench(1)
            t_scs4, n_events_4 = _bench(4)

            assert n_events_1 == 64
            assert n_events_4 == 16
            assert t_scs4 < t_scs1, f"Expected stream_chunk_size=4 ({t_scs4:.4f}s) < stream_chunk_size=1 ({t_scs1:.4f}s)"
        finally:
            srv.stop()


class TestConcurrentRequestBatching:
    @pytest.mark.parametrize("use_rope,window_size", [(False, 16), (True, 8), (True, None)])
    def test_concurrent_variable_length_matches_unbatched_exactly(self, use_rope, window_size):
        model, tok = _make_model_and_tokenizer(
            seed=99,
            use_rope=use_rope,
            window_size=window_size,
            n_layer=2,
            n_head=2,
            n_kv_heads=2,
            d_model=16,
            block_size=128,
        )

        # Spy on model.forward to confirm batch_size > 1 is actually executed
        orig_forward = model.forward
        observed_batch_sizes = []

        def _spy_forward(idx, past_kvs=None, use_cache=False):
            observed_batch_sizes.append(idx.shape[0])
            return orig_forward(idx, past_kvs=past_kvs, use_cache=use_cache)

        model.forward = _spy_forward

        requests_spec = [
            {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 6, "temperature": 0.0, "stream": False},
            {"messages": [{"role": "user", "content": "Hello world today!"}], "max_tokens": 10, "temperature": 0.0, "stream": True, "stream_chunk_size": 4},
            {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "How are you?"}], "max_tokens": 8, "temperature": 0.7, "seed": 101, "stream": False},
            {"messages": [{"role": "user", "content": "Fine."}], "max_tokens": 12, "temperature": 0.7, "seed": 202, "stream": True, "stream_chunk_size": 1},
            {"messages": [{"role": "user", "content": "Testing SSE batching"}], "max_tokens": 7, "temperature": 0.0, "stream": True, "stream_chunk_size": 3},
            {"messages": [{"role": "user", "content": "A"}], "max_tokens": 5, "temperature": 0.8, "seed": 303, "stream": False},
        ]

        # Compute unbatched reference outputs via MiniTransformer.generate_with_cache
        expected_texts = []
        for spec in requests_spec:
            prompt_text = format_chatml_prompt(spec["messages"], tokenizer=tok)
            ref = model.generate_with_cache(
                tokenizer=tok,
                prompt=prompt_text,
                max_new_tokens=spec["max_tokens"],
                temperature=spec["temperature"],
                seed=spec.get("seed"),
                stream=False,
                include_prompt=False,
            )
            expected_texts.append(ref)

        observed_batch_sizes.clear()
        srv = start_server(
            model=model,
            tokenizer=tok,
            host="127.0.0.1",
            port=0,
            background=True,
            enable_batching=True,
            batch_window_ms=30.0,
            max_batch_size=8,
        )
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            barrier = threading.Barrier(len(requests_spec))

            def _run_req(spec):
                barrier.wait(timeout=5.0)
                if spec["stream"]:
                    res = _post_sse(base_url, spec)
                    assert res["done_received"] is True
                    return res["full_text"]
                res = _post_json(base_url, spec)
                return res["choices"][0]["message"]["content"]

            with ThreadPoolExecutor(max_workers=len(requests_spec)) as pool:
                actual_texts = list(pool.map(_run_req, requests_spec))

            assert actual_texts == expected_texts
            assert any(bs > 1 for bs in observed_batch_sizes), (
                f"Expected batched model.forward with B > 1, saw {observed_batch_sizes}"
            )
        finally:
            srv.stop()

    def test_concurrent_equal_length_and_mixed_use_cache(self):
        model, tok = _make_model_and_tokenizer(seed=77, use_rope=True, window_size=None)
        orig_forward = model.forward
        observed_batch_sizes = []

        def _spy_forward(idx, past_kvs=None, use_cache=False):
            observed_batch_sizes.append(idx.shape[0])
            return orig_forward(idx, past_kvs=past_kvs, use_cache=use_cache)

        model.forward = _spy_forward

        # Equal-length prompts (same character/token count) + one uncached request
        specs = [
            {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 6, "temperature": 0.0, "stream": False, "use_cache": True},
            {"messages": [{"role": "user", "content": "World"}], "max_tokens": 8, "temperature": 0.0, "stream": True, "use_cache": True},
            {"messages": [{"role": "user", "content": "Today"}], "max_tokens": 5, "temperature": 0.0, "stream": False, "use_cache": True},
            {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 4, "temperature": 0.0, "stream": True, "use_cache": False},
        ]

        expected = [
            model.generate_with_cache(
                tokenizer=tok,
                prompt=format_chatml_prompt(s["messages"], tokenizer=tok),
                max_new_tokens=s["max_tokens"],
                temperature=0.0,
                stream=False,
                include_prompt=False,
            )
            for s in specs
        ]
        observed_batch_sizes.clear()

        srv = start_server(
            model=model,
            tokenizer=tok,
            host="127.0.0.1",
            port=0,
            background=True,
            batch_window_ms=30.0,
            max_batch_size=8,
        )
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            barrier = threading.Barrier(len(specs))

            def _run(spec):
                barrier.wait(timeout=5.0)
                if spec["stream"]:
                    return _post_sse(base_url, spec)["full_text"]
                return _post_json(base_url, spec)["choices"][0]["message"]["content"]

            with ThreadPoolExecutor(max_workers=len(specs)) as pool:
                actual = list(pool.map(_run, specs))

            assert actual == expected
            assert any(bs > 1 for bs in observed_batch_sizes)
        finally:
            srv.stop()

    def test_lazy_scheduler_startup_via_serve_forever_thread(self):
        model, tok = _make_model_and_tokenizer()
        srv = ChatCompletionServer(model=model, tokenizer=tok, host="127.0.0.1", port=0)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            deadline = time.time() + 2.0
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen(f"{base_url}/health", timeout=0.5) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.02)

            res = _post_json(
                base_url,
                {"messages": [{"role": "user", "content": "Hello"}], "temperature": 0.0, "max_tokens": 4},
            )
            assert res["usage"]["completion_tokens"] == 4
            assert srv._scheduler._worker_thread is not None
        finally:
            srv.stop()
            t.join(timeout=2.0)
            if srv._scheduler._worker_thread is not None:
                assert not srv._scheduler._worker_thread.is_alive()

    def test_concurrent_batching_throughput_speedup_over_serialized(self):
        np.random.seed(11)
        tok = CharacterTokenizer(chars=[chr(i) for i in range(32, 127)])
        model = MiniTransformer(
            vocab_size=tok.vocab_size,
            block_size=128,
            n_layer=2,
            n_head=4,
            d_model=64,
            window_size=64,
        )
        model.eval()

        def _measure_concurrent(enable_batching: bool, n_clients: int = 6, max_tokens: int = 24) -> float:
            srv = start_server(
                model=model,
                tokenizer=tok,
                host="127.0.0.1",
                port=0,
                background=True,
                enable_batching=enable_batching,
                batch_window_ms=30.0,
                max_batch_size=8,
            )
            try:
                base_url = f"http://127.0.0.1:{srv.port}"
                # Warmup
                _post_json(
                    base_url,
                    {"messages": [{"role": "user", "content": "Warmup"}], "temperature": 0.0, "max_tokens": 4},
                )
                prompts = [f"Prompt {i} test" for i in range(n_clients)]
                barrier = threading.Barrier(n_clients)

                def _call(p):
                    barrier.wait(timeout=5.0)
                    return _post_json(
                        base_url,
                        {"messages": [{"role": "user", "content": p}], "temperature": 0.0, "max_tokens": max_tokens},
                    )

                t0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=n_clients) as pool:
                    results = list(pool.map(_call, prompts))
                elapsed = time.perf_counter() - t0
                assert len(results) == n_clients
                return elapsed
            finally:
                srv.stop()

        t_batched = _measure_concurrent(enable_batching=True)
        t_serial = _measure_concurrent(enable_batching=False)
        assert t_batched < t_serial, (
            f"Expected batched concurrent time ({t_batched:.4f}s) < serialized ({t_serial:.4f}s)"
        )


class TestDisconnectAndFaultIsolation:
    def test_abrupt_client_disconnect_does_not_corrupt_sibling_requests(self):
        model, tok = _make_model_and_tokenizer(seed=55)
        srv = start_server(
            model=model,
            tokenizer=tok,
            host="127.0.0.1",
            port=0,
            background=True,
            batch_window_ms=25.0,
            max_batch_size=8,
        )
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            msgs = [{"role": "user", "content": "Hello world!"}]
            expected = model.generate_with_cache(
                tokenizer=tok,
                prompt=format_chatml_prompt(msgs, tokenizer=tok),
                max_new_tokens=16,
                temperature=0.0,
                stream=False,
                include_prompt=False,
            )

            def _abort_client():
                body = json.dumps({
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": True,
                    "max_tokens": 32,
                    "stream_chunk_size": 4,
                }).encode("utf-8")
                req_bytes = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{srv.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n"
                ).encode("utf-8") + body
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect(("127.0.0.1", srv.port))
                s.sendall(req_bytes)
                try:
                    s.recv(64)
                except Exception:
                    pass
                s.close()

            def _good_client():
                return _post_sse(
                    base_url,
                    {"messages": msgs, "temperature": 0.0, "max_tokens": 16, "stream": True, "stream_chunk_size": 4},
                )

            with ThreadPoolExecutor(max_workers=5) as pool:
                f_aborts = [pool.submit(_abort_client) for _ in range(2)]
                f_goods = [pool.submit(_good_client) for _ in range(3)]
                for f in f_aborts:
                    f.result(timeout=5.0)
                for f in f_goods:
                    res = f.result(timeout=5.0)
                    assert res["done_received"] is True
                    assert res["full_text"] == expected

            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                assert resp.status == 200
        finally:
            srv.stop()

    def test_mid_batch_error_recovers_and_invalid_siblings_isolated(self):
        model, tok = _make_model_and_tokenizer(seed=33)
        orig_forward = model.forward
        fail_next = {"flag": True}

        def _flaky_forward(idx, past_kvs=None, use_cache=False):
            if fail_next["flag"]:
                fail_next["flag"] = False
                raise MemoryError("Simulated batch OOM")
            return orig_forward(idx, past_kvs=past_kvs, use_cache=use_cache)

        model.forward = _flaky_forward

        srv = start_server(model=model, tokenizer=tok, host="127.0.0.1", port=0, background=True)
        try:
            base_url = f"http://127.0.0.1:{srv.port}"

            # 1. Trigger OOM inside scheduler -> client receives 500 JSON, worker stays alive
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 4,
                    "stream": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=3.0)
            assert exc.value.code == 500

            # 2. Subsequent valid + invalid requests work cleanly
            def _post_bad():
                bad_req = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=json.dumps({
                        "messages": [{"role": "user", "content": "Hello"}],
                        "stream_chunk_size": 0,
                        "stream": True,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with pytest.raises(urllib.error.HTTPError) as bad_exc:
                    urllib.request.urlopen(bad_req, timeout=3.0)
                return bad_exc.value.code

            with ThreadPoolExecutor(max_workers=4) as pool:
                f_bad = pool.submit(_post_bad)
                f_good1 = pool.submit(
                    _post_json,
                    base_url,
                    {"messages": [{"role": "user", "content": "Hello"}], "temperature": 0.0, "max_tokens": 4},
                )
                f_good2 = pool.submit(
                    _post_sse,
                    base_url,
                    {"messages": [{"role": "user", "content": "Hello"}], "temperature": 0.0, "max_tokens": 4, "stream": True},
                )
                assert f_bad.result(timeout=5.0) == 400
                r1 = f_good1.result(timeout=5.0)
                r2 = f_good2.result(timeout=5.0)
                assert r2["done_received"] is True
                assert r1["choices"][0]["message"]["content"] == r2["full_text"]
        finally:
            srv.stop()

    def test_unbatched_fallback_chunked_sse_and_block_size_overflow_parity(self):
        # 1. Verify enable_batching=False fallback path produces identical chunked SSE & JSON
        model, tok = _make_model_and_tokenizer(seed=17, block_size=24, window_size=None)
        srv = start_server(
            model=model,
            tokenizer=tok,
            host="127.0.0.1",
            port=0,
            background=True,
            enable_batching=False,
            stream_chunk_size=4,
        )
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            msgs = [{"role": "user", "content": "Hello"}]
            ns = _post_json(
                base_url,
                {"messages": msgs, "temperature": 0.0, "max_tokens": 10, "stream": False},
            )
            sse = _post_sse(
                base_url,
                {"messages": msgs, "temperature": 0.0, "max_tokens": 10, "stream": True},
            )
            assert sse["done_received"] is True
            assert sse["full_text"] == ns["choices"][0]["message"]["content"]
            assert len(sse["content_events"]) == 3  # 4 + 4 + 2 tokens
            assert sse["events"][-1]["choices"][0]["finish_reason"] == "length"
        finally:
            srv.stop()

        # 2. Verify batched variable-length generation crossing model.block_size matches generate_with_cache
        srv2 = start_server(
            model=model,
            tokenizer=tok,
            host="127.0.0.1",
            port=0,
            background=True,
            enable_batching=True,
            batch_window_ms=30.0,
            max_batch_size=4,
        )
        try:
            base_url2 = f"http://127.0.0.1:{srv2.port}"
            specs = [
                {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 20, "temperature": 0.0, "stream": True},
                {"messages": [{"role": "user", "content": "Hello world today!"}], "max_tokens": 20, "temperature": 0.0, "stream": False},
            ]
            expected = [
                model.generate_with_cache(
                    tokenizer=tok,
                    prompt=format_chatml_prompt(s["messages"], tokenizer=tok),
                    max_new_tokens=20,
                    temperature=0.0,
                    stream=False,
                    include_prompt=False,
                )
                for s in specs
            ]
            barrier = threading.Barrier(2)

            def _run(s):
                barrier.wait(timeout=5.0)
                if s["stream"]:
                    return _post_sse(base_url2, s)["full_text"]
                return _post_json(base_url2, s)["choices"][0]["message"]["content"]

            with ThreadPoolExecutor(max_workers=2) as pool:
                actual = list(pool.map(_run, specs))
            assert actual == expected
        finally:
            srv2.stop()
