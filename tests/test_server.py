"""
Unit and Integration Test Suite for OpenAI-Compatible HTTP/SSE Server.
Covers Milestone 4 (Ecosystem Interoperability):
1. ChatCompletionServer initialization (both argument orders) and lifecycle (start/stop/close)
2. GET /health and GET /v1/models
3. POST /v1/chat/completions non-streaming JSON & greedy determinism & max_tokens=0
4. POST /v1/chat/completions SSE streaming & [DONE] termination
5. Error handling (HTTP 400 malformed JSON, empty/missing messages, HTTP 404, HTTP 405, HTTP 503)
6. Client disconnect / BrokenPipeError resilience
7. CLI parser and pure standard library constraint (no fastapi/flask/uvicorn)
"""

import json
import socket
import subprocess
import sys
import urllib.error
import urllib.request
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer
from mini_transformer.server import ChatCompletionServer, MAX_TOKENS_LIMIT, create_server, parse_args, start_server
from mini_transformer.tokenizer import BPETokenizer, CharacterTokenizer


@pytest.fixture
def tiny_model_and_tokenizer():
    np.random.seed(123)
    tok = BPETokenizer(
        vocab_size=64,
        special_tokens=["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"],
    )
    tok.train("Hello world! How are you today? I am fine.", verbose=False)
    model = MiniTransformer(
        vocab_size=max(64, tok.vocab_size),
        block_size=64,
        n_layer=1,
        n_head=2,
        d_model=16,
        window_size=16,
    )
    model.eval()
    return model, tok


@pytest.fixture
def running_server(tiny_model_and_tokenizer):
    model, tok = tiny_model_and_tokenizer
    srv = start_server(model=model, tokenizer=tok, host="127.0.0.1", port=0, background=True)
    yield srv, f"http://127.0.0.1:{srv.port}"
    srv.stop()


class TestServerLifecycleAndInit:
    def test_both_positional_argument_orders(self, tiny_model_and_tokenizer):
        model, tok = tiny_model_and_tokenizer
        srv1 = ChatCompletionServer(model, tok, "127.0.0.1", 0)
        try:
            assert srv1.model is model
            assert srv1.tokenizer is tok
            assert srv1.host == "127.0.0.1"
            assert srv1.port > 0
        finally:
            srv1.stop()

        srv2 = ChatCompletionServer("127.0.0.1", 0, model, tok)
        try:
            assert srv2.model is model
            assert srv2.tokenizer is tok
            assert srv2.host == "127.0.0.1"
            assert srv2.port > 0
        finally:
            srv2.stop()

    def test_create_and_stop_idempotent(self, tiny_model_and_tokenizer):
        model, tok = tiny_model_and_tokenizer
        srv = create_server(model=model, tokenizer=tok, host="127.0.0.1", port=0)
        srv.start(background=True)
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/health", timeout=2.0) as resp:
            assert resp.status == 200
        srv.stop()
        # Second stop must be safe and non-blocking
        srv.stop()


class TestServerEndpoints:
    def test_health_and_models_endpoints(self, running_server):
        _, base_url = running_server
        with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8")) == {"status": "ok"}

        with urllib.request.urlopen(f"{base_url}/v1/models", timeout=2.0) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["object"] == "list"
            assert len(body["data"]) == 1
            assert body["data"][0]["id"] == "mini-transformer"

    def test_chat_completions_json_and_deterministic_greedy(self, running_server):
        _, base_url = running_server

        def _call(max_tokens=4):
            payload = {
                "model": "mini-transformer",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Hello"},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": False,
            }
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                assert resp.status == 200
                return json.loads(resp.read().decode("utf-8"))

        r1 = _call(max_tokens=4)
        r2 = _call(max_tokens=4)
        assert r1["object"] == "chat.completion"
        assert r1["choices"][0]["message"]["role"] == "assistant"
        assert r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"]
        assert r1["usage"]["prompt_tokens"] > 0
        assert r1["usage"]["total_tokens"] == (
            r1["usage"]["prompt_tokens"] + r1["usage"]["completion_tokens"]
        )

        # max_tokens=0 returns empty completion cleanly
        r0 = _call(max_tokens=0)
        assert r0["choices"][0]["message"]["content"] == ""
        assert r0["usage"]["completion_tokens"] == 0

    def test_chat_completions_sse_streaming(self, running_server):
        _, base_url = running_server
        payload = {
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "Hello"}],
            "temperature": 0.0,
            "max_tokens": 5,
            "stream": True,
        }
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            events = []
            done = False
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    done = True
                    break
                events.append(json.loads(data_str))

        assert done is True
        assert len(events) >= 2
        assert events[0]["object"] == "chat.completion.chunk"
        assert events[0]["choices"][0]["delta"].get("role") == "assistant"
        assert events[-1]["choices"][0]["finish_reason"] in ("stop", "length")


class TestServerErrorHandling:
    def test_malformed_json_and_missing_messages_return_400(self, running_server):
        _, base_url = running_server

        for body in (
            b"{invalid",
            json.dumps({"model": "mini-transformer"}).encode("utf-8"),
            json.dumps({"model": "mini-transformer", "messages": []}).encode("utf-8"),
            json.dumps({"model": "mini-transformer", "messages": [{"role": "user"}]}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": -1}).encode("utf-8"),
        ):
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=2.0)
            assert exc.value.code == 400
            err = json.loads(exc.value.read().decode("utf-8"))
            assert "error" in err

    def test_unknown_path_404_and_unsupported_method_405(self, running_server):
        _, base_url = running_server

        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urllib.request.urlopen(f"{base_url}/v1/nonexistent", timeout=2.0)
        assert exc_404.value.code == 404

        req_del = urllib.request.Request(f"{base_url}/v1/chat/completions", method="DELETE")
        with pytest.raises(urllib.error.HTTPError) as exc_405:
            urllib.request.urlopen(req_del, timeout=2.0)
        assert exc_405.value.code == 405

        with pytest.raises(urllib.error.HTTPError) as exc_get:
            urllib.request.urlopen(f"{base_url}/v1/chat/completions", timeout=2.0)
        assert exc_get.value.code == 405

    def test_unloaded_model_returns_503(self):
        srv = start_server(model=None, tokenizer=None, host="127.0.0.1", port=0, background=True)
        try:
            payload = {"messages": [{"role": "user", "content": "hi"}]}
            req = urllib.request.Request(
                f"http://127.0.0.1:{srv.port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=2.0)
            assert exc.value.code == 503
        finally:
            srv.stop()

    def test_client_disconnect_broken_pipe_handled_gracefully(self, running_server):
        srv, base_url = running_server
        body = json.dumps({
            "model": "mini-transformer",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "max_tokens": 10,
        }).encode("utf-8")
        req_bytes = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{srv.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode("utf-8") + body

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect(("127.0.0.1", srv.port))
        sock.sendall(req_bytes)
        try:
            sock.recv(32)
        except Exception:
            pass
        sock.close()

        # Server must remain responsive after abrupt client disconnect
        with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
            assert resp.status == 200

    def _post_raw(self, base_url: str, raw_bytes: bytes):
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=raw_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=3.0)

    def test_max_tokens_exceeds_limit_returns_400(self):
        # Non-SWA model (window_size=None) should reject excessive max_tokens cleanly with 400
        np.random.seed(123)
        tok = CharacterTokenizer(chars=[chr(i) for i in range(32, 127)])
        model = MiniTransformer(
            vocab_size=tok.vocab_size,
            block_size=32,
            n_layer=1,
            n_head=2,
            d_model=16,
            window_size=None,
        )
        srv = start_server(model=model, tokenizer=tok, host="127.0.0.1", port=0, background=True)
        try:
            for bad_max in (MAX_TOKENS_LIMIT + 1, 10**12):
                body = json.dumps({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": bad_max,
                }).encode("utf-8")
                with pytest.raises(urllib.error.HTTPError) as exc:
                    self._post_raw(f"http://127.0.0.1:{srv.port}", body)
                assert exc.value.code == 400
                err = json.loads(exc.value.read().decode("utf-8"))
                assert err["error"]["type"] == "invalid_request_error"
                assert str(MAX_TOKENS_LIMIT) in err["error"]["message"]
        finally:
            srv.stop()

    def test_generation_memory_error_returns_500_without_dropping(self, running_server, monkeypatch):
        _, base_url = running_server
        import mini_transformer.server as server_mod

        def _oom_generate(*args, **kwargs):
            raise MemoryError("Simulated OOM")

        monkeypatch.setattr(server_mod, "generate", _oom_generate)

        for stream_flag in (False, True):
            body = json.dumps({
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 4,
                "stream": stream_flag,
            }).encode("utf-8")
            with pytest.raises(urllib.error.HTTPError) as exc:
                self._post_raw(base_url, body)
            assert exc.value.code == 500
            err = json.loads(exc.value.read().decode("utf-8"))
            assert err["error"]["type"] == "server_error"

    def test_deeply_nested_json_recursion_error_returns_400(self, running_server):
        _, base_url = running_server
        depth = 5000
        deep_json = (b'{"a":' * depth) + b"1" + (b"}" * depth)
        with pytest.raises(urllib.error.HTTPError) as exc:
            self._post_raw(base_url, deep_json)
        assert exc.value.code == 400
        err = json.loads(exc.value.read().decode("utf-8"))
        assert err["error"]["type"] == "invalid_request_error"

    def test_oov_and_empty_prompt_return_400(self):
        np.random.seed(123)
        tok = CharacterTokenizer(chars=["a", "b", "c"])
        model = MiniTransformer(vocab_size=16, block_size=32, n_layer=1, n_head=2, d_model=16)
        srv = start_server(model=model, tokenizer=tok, host="127.0.0.1", port=0, background=True)
        try:
            for bad_content in ("xyz", ""):
                body = json.dumps({
                    "messages": [{"role": "user", "content": bad_content}],
                    "max_tokens": 2,
                }).encode("utf-8")
                with pytest.raises(urllib.error.HTTPError) as exc:
                    self._post_raw(f"http://127.0.0.1:{srv.port}", body)
                assert exc.value.code == 400
                err = json.loads(exc.value.read().decode("utf-8"))
                assert "tokenized" in err["error"]["message"].lower() or "empty" in err["error"]["message"].lower()
        finally:
            srv.stop()

        class _EmptyTokenizer:
            def encode(self, _text):
                return []

            def decode(self, _ids):
                return ""

        srv2 = start_server(model=model, tokenizer=_EmptyTokenizer(), host="127.0.0.1", port=0, background=True)
        try:
            body = json.dumps({
                "messages": [{"role": "user", "content": "abc"}],
                "max_tokens": 2,
            }).encode("utf-8")
            with pytest.raises(urllib.error.HTTPError) as exc:
                self._post_raw(f"http://127.0.0.1:{srv2.port}", body)
            assert exc.value.code == 400
        finally:
            srv2.stop()

    def test_invalid_seed_and_stream_and_sampling_params_return_400(self, running_server):
        _, base_url = running_server

        invalid_payloads = [
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "seed": "bad_seed"}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "seed": -1}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "seed": 2**32}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "seed": True}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "seed": 1.5}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "stream": "false"}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "stream": 1}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "stream": None}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "top_p": -0.5}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "top_p": 1.5}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "repetition_penalty": 0.0}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "repetition_penalty": -1.0}).encode("utf-8"),
            json.dumps({"messages": [{"role": "user", "content": "Hello"}], "temperature": True}).encode("utf-8"),
            b'{"messages": [{"role": "user", "content": "Hello"}], "temperature": NaN}',
            b'{"messages": [{"role": "user", "content": "Hello"}], "temperature": Infinity}',
            b'{"messages": [{"role": "user", "content": "Hello"}], "top_p": NaN}',
            b'{"messages": [{"role": "user", "content": "Hello"}], "repetition_penalty": Infinity}',
        ]
        for raw_body in invalid_payloads:
            with pytest.raises(urllib.error.HTTPError) as exc:
                self._post_raw(base_url, raw_body)
            assert exc.value.code == 400, f"Expected 400 for {raw_body!r}"

        # Valid seed=42 succeeds
        ok_body = json.dumps({
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 2,
            "seed": 42,
        }).encode("utf-8")
        with self._post_raw(base_url, ok_body) as resp:
            assert resp.status == 200

    def test_top_level_exception_handler_returns_500(self, running_server, monkeypatch):
        _, base_url = running_server
        import mini_transformer.server as server_mod

        def _boom(*args, **kwargs):
            raise RuntimeError("Unexpected handler failure")

        monkeypatch.setattr(server_mod._ChatRequestHandler, "_clean_path", _boom)

        with pytest.raises(urllib.error.HTTPError) as exc_get:
            urllib.request.urlopen(f"{base_url}/health", timeout=2.0)
        assert exc_get.value.code == 500
        err_get = json.loads(exc_get.value.read().decode("utf-8"))
        assert err_get["error"]["type"] == "server_error"

        with pytest.raises(urllib.error.HTTPError) as exc_post:
            self._post_raw(base_url, b"{}")
        assert exc_post.value.code == 500
        err_post = json.loads(exc_post.value.read().decode("utf-8"))
        assert err_post["error"]["type"] == "server_error"


class TestServerCLIAndDependencies:
    def test_cli_parse_args(self):
        args = parse_args([
            "--host", "0.0.0.0",
            "--port", "8080",
            "--checkpoint", "ckpt.npz",
            "--vocab", "vocab.json",
            "--temperature", "0.3",
            "--top-p", "0.9",
            "--max-tokens", "32",
        ])
        assert args.host == "0.0.0.0"
        assert args.port == 8080
        assert args.checkpoint == "ckpt.npz"
        assert args.vocab == "vocab.json"
        assert args.temperature == pytest.approx(0.3)
        assert args.top_p == pytest.approx(0.9)
        assert args.max_tokens == 32

    def test_cli_module_help(self):
        proc = subprocess.run(
            [sys.executable, "-m", "mini_transformer.server", "--help"],
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        assert proc.returncode == 0
        assert "--checkpoint" in proc.stdout
        assert "--port" in proc.stdout

    def test_no_external_web_frameworks_imported(self):
        for forbidden in ("fastapi", "flask", "starlette", "uvicorn", "aiohttp"):
            assert forbidden not in sys.modules
