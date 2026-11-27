"""
tests_e2e/v070/conftest.py
Shared Pytest Fixtures and Opaque-Box Helpers for mini-transformer v0.7.0 E2E Suite.

Provides deterministic, CPU/RAM-safe fixtures and helpers implemented purely with
NumPy and the Python standard library:
- Repository root & temporary artifact path fixtures (SafeTensors, GGUF, adapters)
- ChatML tokenizers (`DummyChatMLTokenizer` vocab=32, `ExtendedChatMLTokenizer` vocab=64)
- Tiny and CPU-safe long-context (4,096-8,192) Hybrid Attention model factories
- Ephemeral HTTP server factory & lifecycle manager supporting v0.6.0 & v0.7.0 kwargs
- SSE stream collector and opaque-box `http_post_json` / `http_get_json` helpers
- Deterministic SFT conversations and disjoint train/val SimPO preference datasets

All v0.7.0-only module/symbol imports are kept lazy inside factories and helpers
so test collection never fails prematurely during parallel implementation.
"""

import json
from pathlib import Path
import socket
import threading
import time
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Tuple, Union
import urllib.error
import urllib.request

import numpy as np
import pytest

from mini_transformer.tokenizer import VocabDict


CHATML_SPECIAL_TOKENS: List[str] = [
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|endoftext|>",
]


class DummyChatMLTokenizer:
    """
    Lightweight deterministic ChatML tokenizer (vocab_size=32) matching v0.6.0 conventions.

    Token ID mapping:
    - 0: `<|system|>`
    - 1: `<|user|>`
    - 2: `<|assistant|>`
    - 3: `<|endoftext|>` (also `eos_token_id`, `endoftext_token_id`, `pad_token_id`)
    - 4..31: ASCII characters `chr(32)..chr(59)` (`' '` through `';'`)

    Compatible with `MiniTransformer`, `mini_transformer.sft`, `mini_transformer.simpo`,
    `mini_transformer.sampler`, and `ChatCompletionServer`.
    """

    def __init__(self) -> None:
        self._special_token_list: List[str] = list(CHATML_SPECIAL_TOKENS)
        self.token_to_id: Dict[str, int] = {
            tok: idx for idx, tok in enumerate(self._special_token_list)
        }
        for code in range(32, 60):
            ch = chr(code)
            if ch not in self.token_to_id and len(self.token_to_id) < 32:
                self.token_to_id[ch] = len(self.token_to_id)

        self.id_to_token: Dict[int, str] = {v: k for k, v in self.token_to_id.items()}
        self.vocab_size: int = 32
        self.special_tokens: Dict[str, int] = {
            tok: self.token_to_id[tok] for tok in self._special_token_list
        }
        self.system_token_id: int = self.token_to_id["<|system|>"]
        self.user_token_id: int = self.token_to_id["<|user|>"]
        self.assistant_token_id: int = self.token_to_id["<|assistant|>"]
        self.eos_token_id: int = self.token_to_id["<|endoftext|>"]
        self.endoftext_token_id: int = self.token_to_id["<|endoftext|>"]
        self.pad_token_id: int = self.token_to_id["<|endoftext|>"]
        self.unk_token_id: int = 4  # Space character ' '
        self.inverse_vocab: Dict[str, int] = self.token_to_id

        vocab_dict = VocabDict(self.id_to_token)
        vocab_dict.set_inverse(self.token_to_id)
        self.vocab: VocabDict = vocab_dict

    def encode(self, text: str, allowed_special: str = "all", **kwargs: Any) -> List[int]:
        """
        Encode text into integer token IDs, matching ChatML special tokens atomically.
        Accepts `allowed_special` and extra kwargs for BPETokenizer API compatibility.
        """
        tokens: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            if allowed_special != "none":
                for st in self._special_token_list:
                    if text.startswith(st, i):
                        tokens.append(self.token_to_id[st])
                        i += len(st)
                        matched = True
                        break
            if not matched:
                ch = text[i]
                tokens.append(self.token_to_id.get(ch, self.unk_token_id) % self.vocab_size)
                i += 1
        return tokens

    def decode(self, token_ids: Union[int, np.integer, Iterable[int], np.ndarray]) -> str:
        """Decode token ID(s) back into a string."""
        if isinstance(token_ids, (int, np.integer)):
            ids = [int(token_ids)]
        elif isinstance(token_ids, np.ndarray):
            ids = token_ids.flatten().tolist()
        else:
            ids = [int(t) for t in token_ids]
        return "".join(self.id_to_token.get(int(t), "?") for t in ids)


class ExtendedChatMLTokenizer:
    """
    Extended deterministic ChatML tokenizer (vocab_size=64) for needle-retention,
    multi-token generation, SFT convergence, and SimPO alignment E2E tests.

    Token ID mapping (exact 64-entry vocabulary):
    - 0..3: `<|system|>`, `<|user|>`, `<|assistant|>`, `<|endoftext|>`
    - 4..5: `' '`, `'\\n'`
    - 6..15: digits `'0'`..`'9'`
    - 16..41: lowercase letters `'a'`..`'z'`
    - 42..63: 22 punctuation/symbol chars `.,!?;:'\"-_()[]{}/+=*@#`

    Every lowercase word, number, and standard punctuation sequence round-trips
    losslessly (`decode(encode(s)) == s`).
    """

    _WHITESPACE: str = " \n"
    _DIGITS: str = "0123456789"
    _LOWERCASE: str = "abcdefghijklmnopqrstuvwxyz"
    _PUNCTUATION: str = ".,!?;:'\"-_()[]{}/+=*@#"

    def __init__(self) -> None:
        self._special_token_list: List[str] = list(CHATML_SPECIAL_TOKENS)
        self.token_to_id: Dict[str, int] = {
            tok: idx for idx, tok in enumerate(self._special_token_list)
        }
        charset = self._WHITESPACE + self._DIGITS + self._LOWERCASE + self._PUNCTUATION
        for ch in charset:
            if ch not in self.token_to_id:
                self.token_to_id[ch] = len(self.token_to_id)

        assert len(self.token_to_id) == 64, f"Expected vocab_size 64, got {len(self.token_to_id)}"
        self.id_to_token: Dict[int, str] = {v: k for k, v in self.token_to_id.items()}
        self.vocab_size: int = 64
        self.special_tokens: Dict[str, int] = {
            tok: self.token_to_id[tok] for tok in self._special_token_list
        }
        self.system_token_id: int = self.token_to_id["<|system|>"]
        self.user_token_id: int = self.token_to_id["<|user|>"]
        self.assistant_token_id: int = self.token_to_id["<|assistant|>"]
        self.eos_token_id: int = self.token_to_id["<|endoftext|>"]
        self.endoftext_token_id: int = self.token_to_id["<|endoftext|>"]
        self.pad_token_id: int = self.token_to_id["<|endoftext|>"]
        self.unk_token_id: int = self.token_to_id[" "]
        self.inverse_vocab: Dict[str, int] = self.token_to_id

        vocab_dict = VocabDict(self.id_to_token)
        vocab_dict.set_inverse(self.token_to_id)
        self.vocab: VocabDict = vocab_dict

    def encode(self, text: str, allowed_special: str = "all", **kwargs: Any) -> List[int]:
        """
        Encode text into integer token IDs, matching ChatML special tokens atomically.
        Unknown characters fall back to `unk_token_id` (' ').
        """
        tokens: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            if allowed_special != "none":
                for st in self._special_token_list:
                    if text.startswith(st, i):
                        tokens.append(self.token_to_id[st])
                        i += len(st)
                        matched = True
                        break
            if not matched:
                ch = text[i]
                tokens.append(self.token_to_id.get(ch, self.unk_token_id) % self.vocab_size)
                i += 1
        return tokens

    def decode(self, token_ids: Union[int, np.integer, Iterable[int], np.ndarray]) -> str:
        """Decode token ID(s) back into a string."""
        if isinstance(token_ids, (int, np.integer)):
            ids = [int(token_ids)]
        elif isinstance(token_ids, np.ndarray):
            ids = token_ids.flatten().tolist()
        else:
            ids = [int(t) for t in token_ids]
        return "".join(self.id_to_token.get(int(t), "?") for t in ids)


class ServerURL(str):
    """
    String subclass representing a running server's base URL while optionally
    exposing the underlying `ChatCompletionServer` instance via `.server`.
    """

    server: Any

    def __new__(cls, url: str, server: Any = None) -> "ServerURL":
        instance = super().__new__(cls, url)
        instance.server = server
        return instance


def _allocate_free_port() -> int:
    """Allocate an ephemeral unused TCP port on 127.0.0.1 with SO_REUSEADDR."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _stop_server_safely(server: Any) -> None:
    """Best-effort deterministic server teardown calling stop/shutdown/server_close."""
    for method_name in ("stop", "shutdown", "server_close"):
        method = getattr(server, method_name, None)
        if callable(method):
            try:
                method()
            except Exception:
                pass


def parse_sse_stream(response_fp: Iterable[Union[bytes, str]]) -> Dict[str, Any]:
    """
    Parse a `text/event-stream` SSE response stream (e.g., from `urllib.request.urlopen`).

    Returns:
        dict with keys:
        - `chunks`: List of parsed JSON event dicts (`data: <json>`).
        - `tokens`: List of non-empty `choices[0].delta.content` strings received.
        - `full_text`: Concatenated string of all `tokens`.
        - `done_received`: True if `data: [DONE]` sentinel was observed.
        - `event_count`: Number of parsed JSON event dicts (`len(chunks)`).
        - `raw_lines`: List of stripped non-empty decoded lines in stream order.
    """
    chunks: List[Dict[str, Any]] = []
    tokens: List[str] = []
    raw_lines: List[str] = []
    done_received = False

    for raw_line in response_fp:
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace").strip()
        else:
            line = str(raw_line).strip()
        if not line:
            continue
        raw_lines.append(line)
        if line.startswith("data: "):
            payload = line[6:].strip()
            if payload == "[DONE]":
                done_received = True
                break
            parsed = json.loads(payload)
            chunks.append(parsed)
            choices = parsed.get("choices")
            if isinstance(choices, list) and len(choices) > 0:
                delta = choices[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    tokens.append(content)

    return {
        "chunks": chunks,
        "tokens": tokens,
        "full_text": "".join(tokens),
        "done_received": done_received,
        "event_count": len(chunks),
        "raw_lines": raw_lines,
    }


def http_post_json(
    url: str,
    payload: Dict[str, Any],
    timeout: float = 10.0,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Any]:
    """
    Send an HTTP POST request with a JSON body and return `(status_code, parsed_json)`.

    Handles both 2xx responses and 4xx/5xx `HTTPError` responses cleanly without
    raising, returning `(error.code, parsed_error_body)` on HTTP errors.
    """
    body_bytes = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw else {}
            return int(resp.status), parsed
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return int(err.code), parsed


def http_get_json(
    url: str,
    timeout: float = 5.0,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Any]:
    """
    Send an HTTP GET request and return `(status_code, parsed_json)`.

    Handles both 2xx responses and 4xx/5xx `HTTPError` responses cleanly without
    raising, returning `(error.code, parsed_error_body)` on HTTP errors.
    """
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw else {}
            return int(resp.status), parsed
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return int(err.code), parsed


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the absolute Path to the repository root directory."""
    return Path(__file__).resolve().parent.parent.parent


@pytest.fixture
def dummy_tokenizer() -> DummyChatMLTokenizer:
    """Provide a fast deterministic ChatML tokenizer with vocab_size=32."""
    return DummyChatMLTokenizer()


@pytest.fixture
def extended_tokenizer() -> ExtendedChatMLTokenizer:
    """Provide an extended ChatML tokenizer (vocab_size=64) with lowercase, digits, and punctuation."""
    return ExtendedChatMLTokenizer()


@pytest.fixture
def extended_chatml_tokenizer(extended_tokenizer: ExtendedChatMLTokenizer) -> ExtendedChatMLTokenizer:
    """Alias for `extended_tokenizer` matching TEST_INFRA.md naming."""
    return extended_tokenizer


@pytest.fixture
def tiny_model_config() -> Dict[str, Any]:
    """Deterministic small MiniTransformer hyperparameter config for fast E2E execution."""
    return {
        "vocab_size": 32,
        "d_model": 16,
        "n_head": 2,
        "n_kv_heads": 2,
        "n_layer": 2,
        "d_ff": 32,
        "block_size": 64,
        "window_size": 16,
        "use_rope": True,
        "tie_weights": False,
        "dropout": 0.0,
    }


@pytest.fixture
def tiny_transformer_factory(tiny_model_config: Dict[str, Any]) -> Callable[..., Any]:
    """
    Factory creating deterministic lightweight `MiniTransformer` instances.

    Usage:
        model = tiny_transformer_factory(seed=42, vocab_size=64, block_size=128)
    """

    def _create_model(seed: int = 42, **kwargs: Any) -> Any:
        from mini_transformer.model import MiniTransformer

        np.random.seed(seed)
        cfg = tiny_model_config.copy()
        cfg.update(kwargs)
        return MiniTransformer(**cfg)

    return _create_model


@pytest.fixture
def long_context_hybrid_config() -> Dict[str, Any]:
    """
    CPU-RAM-safe Hybrid Attention config supporting 4,096-8,192 token contexts
    within tight host memory (<150 MiB peak delta RAM).
    """
    return {
        "vocab_size": 32,
        "d_model": 16,
        "n_head": 2,
        "n_kv_heads": 1,
        "n_layer": 2,
        "d_ff": 32,
        "block_size": 8192,
        "window_size": 128,
        "global_attn_every": 2,
        "sink_tokens": 4,
        "use_rope": True,
        "norm_type": "rmsnorm",
        "tie_weights": False,
        "dropout": 0.0,
    }


@pytest.fixture
def long_context_hybrid_factory(
    long_context_hybrid_config: Dict[str, Any],
) -> Callable[..., Any]:
    """
    Factory creating CPU-safe long-context Hybrid Attention `MiniTransformer` models
    from `long_context_hybrid_config` with optional keyword overrides.
    """

    def _create_hybrid_model(seed: int = 42, **kwargs: Any) -> Any:
        from mini_transformer.model import MiniTransformer

        np.random.seed(seed)
        cfg = long_context_hybrid_config.copy()
        cfg.update(kwargs)
        return MiniTransformer(**cfg)

    return _create_hybrid_model


@pytest.fixture
def free_port() -> int:
    """Allocate and return an unused ephemeral TCP port on 127.0.0.1."""
    return _allocate_free_port()


@pytest.fixture
def http_server_factory(
    tiny_transformer_factory: Callable[..., Any],
    dummy_tokenizer: DummyChatMLTokenizer,
    extended_tokenizer: ExtendedChatMLTokenizer,
) -> Generator[Callable[..., ServerURL], None, None]:
    """
    Factory fixture launching `ChatCompletionServer` instances on localhost.

    Supports both v0.6.0 constructor kwargs (`model`, `tokenizer`, `host`, `port`,
    `default_temperature`, `default_top_p`, `default_top_k`, `default_max_tokens`,
    `model_name`) and v0.7.0 kwargs (`stream_chunk_size`, `enable_batching`,
    `batch_window_ms`, `max_batch_size`). Polls `GET /health` up to 4.0s and
    guarantees `stop()`/`shutdown()`/`server_close()` for every spawned server on
    fixture teardown.
    """
    started_servers: List[Any] = []

    def _start(
        model: Any = None,
        tokenizer: Any = None,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        stream_chunk_size: Optional[int] = None,
        enable_batching: Optional[bool] = None,
        batch_window_ms: Optional[float] = None,
        max_batch_size: Optional[int] = None,
        **server_kwargs: Any,
    ) -> ServerURL:
        from mini_transformer.server import ChatCompletionServer

        if tokenizer is None:
            if model is not None and getattr(model, "vocab_size", 64) <= 32:
                srv_tok = dummy_tokenizer
            else:
                srv_tok = extended_tokenizer
        else:
            srv_tok = tokenizer
        if model is None:
            srv_model = tiny_transformer_factory(
                seed=42,
                vocab_size=getattr(srv_tok, "vocab_size", 64),
                init_scale=0.1,
            )
        else:
            srv_model = model
        srv_port = _allocate_free_port() if port is None else int(port)

        extra_kwargs: Dict[str, Any] = dict(server_kwargs)
        if stream_chunk_size is not None:
            extra_kwargs["stream_chunk_size"] = stream_chunk_size
        if enable_batching is not None:
            extra_kwargs["enable_batching"] = enable_batching
        if batch_window_ms is not None:
            extra_kwargs["batch_window_ms"] = batch_window_ms
        if max_batch_size is not None:
            extra_kwargs["max_batch_size"] = max_batch_size

        try:
            server = ChatCompletionServer(
                model=srv_model,
                tokenizer=srv_tok,
                host=host,
                port=srv_port,
                **extra_kwargs,
            )
        except TypeError:
            if extra_kwargs:
                raise
            server = ChatCompletionServer(
                host,
                srv_port,
                srv_model,
                srv_tok,
            )

        started_servers.append(server)
        actual_port = int(getattr(server, "port", srv_port))

        if hasattr(server, "start"):
            server.start(background=True)
        elif hasattr(server, "serve_forever"):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

        base_url = f"http://{host}:{actual_port}"
        deadline = time.time() + 4.0
        ready = False
        while time.time() < deadline:
            try:
                req = urllib.request.Request(f"{base_url}/health")
                with urllib.request.urlopen(req, timeout=0.5) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.05)

        if not ready:
            _stop_server_safely(server)
            raise RuntimeError(f"ChatCompletionServer at {base_url} failed /health check within 4.0s")

        return ServerURL(base_url, server=server)

    try:
        yield _start
    finally:
        for srv in reversed(started_servers):
            _stop_server_safely(srv)


@pytest.fixture
def ephemeral_http_server(
    http_server_factory: Callable[..., ServerURL],
) -> Generator[ServerURL, None, None]:
    """
    Spin up a default `ChatCompletionServer` on an ephemeral localhost port,
    poll `/health` up to 4.0s, yield `base_url`, and guarantee teardown.
    """
    base_url = http_server_factory()
    yield base_url


@pytest.fixture
def sse_chunk_collector() -> Callable[[Iterable[Union[bytes, str]]], Dict[str, Any]]:
    """
    Return the SSE parser helper `parse_sse_stream(response_fp)` which consumes a
    `text/event-stream` response and returns `chunks`, `tokens`, `full_text`,
    `done_received`, `event_count`, and `raw_lines`.
    """
    return parse_sse_stream


@pytest.fixture
def sample_sft_conversations() -> List[List[Dict[str, str]]]:
    """
    Deterministic multi-turn/single-turn ChatML conversations suitable for
    LoRA, DoRA, and QLoRA SFT convergence tests.
    """
    return [
        [
            {"role": "system", "content": "be concise and exact."},
            {"role": "user", "content": "compute 2+2."},
            {"role": "assistant", "content": "2+2=4."},
        ],
        [
            {"role": "system", "content": "be concise and exact."},
            {"role": "user", "content": "compute 3*5."},
            {"role": "assistant", "content": "3*5=15."},
        ],
        [
            {"role": "user", "content": "compute 7-4."},
            {"role": "assistant", "content": "7-4=3."},
        ],
        [
            {"role": "user", "content": "compute 9+1."},
            {"role": "assistant", "content": "9+1=10."},
        ],
        [
            {"role": "user", "content": "compute 8/2."},
            {"role": "assistant", "content": "8/2=4."},
        ],
    ]


@pytest.fixture
def sample_preference_pairs() -> List[Dict[str, str]]:
    """
    Deterministic training preference pairs (disjoint from `val_preference_pairs`)
    for SimPO alignment and regularization tests.
    """
    return [
        {
            "prompt": "<|user|>\nwhat is 2+2?<|endoftext|>\n<|assistant|>\n",
            "chosen": "2+2=4.<|endoftext|>\n",
            "rejected": "maybe 5 or 7 or 99.<|endoftext|>\n",
        },
        {
            "prompt": "<|user|>\nname the capital of france.<|endoftext|>\n<|assistant|>\n",
            "chosen": "paris.<|endoftext|>\n",
            "rejected": "london is maybe the answer.<|endoftext|>\n",
        },
        {
            "prompt": "<|user|>\ncompute 6*2.<|endoftext|>\n<|assistant|>\n",
            "chosen": "6*2=12.<|endoftext|>\n",
            "rejected": "6*2 could be 99 or 100.<|endoftext|>\n",
        },
        {
            "prompt": "<|user|>\nis water wet?<|endoftext|>\n<|assistant|>\n",
            "chosen": "yes.<|endoftext|>\n",
            "rejected": "no, water is dry dust.<|endoftext|>\n",
        },
    ]


@pytest.fixture
def val_preference_pairs() -> List[Dict[str, str]]:
    """
    Held-out validation preference pairs completely disjoint from `sample_preference_pairs`
    for SimPO validation loss, perplexity, and length-bias evaluation.
    """
    return [
        {
            "prompt": "<|user|>\nwhat is 5+5?<|endoftext|>\n<|assistant|>\n",
            "chosen": "5+5=10.<|endoftext|>\n",
            "rejected": "5+5 is probably 31 or 42.<|endoftext|>\n",
        },
        {
            "prompt": "<|user|>\nname the capital of japan.<|endoftext|>\n<|assistant|>\n",
            "chosen": "tokyo.<|endoftext|>\n",
            "rejected": "osaka or maybe seoul.<|endoftext|>\n",
        },
        {
            "prompt": "<|user|>\ncompute 9-3.<|endoftext|>\n<|assistant|>\n",
            "chosen": "9-3=6.<|endoftext|>\n",
            "rejected": "9-3 is 17 or 25.<|endoftext|>\n",
        },
    ]


@pytest.fixture
def temp_safetensors_file(tmp_path: Path) -> Generator[Path, None, None]:
    """Provide path to a temporary `.safetensors` file with automatic cleanup."""
    st_path = tmp_path / "test_model.safetensors"
    try:
        yield st_path
    finally:
        if st_path.exists():
            st_path.unlink()


@pytest.fixture
def temp_gguf_file(tmp_path: Path) -> Generator[Path, None, None]:
    """Provide path to a temporary `.gguf` file with automatic cleanup."""
    gguf_path = tmp_path / "test_model.gguf"
    try:
        yield gguf_path
    finally:
        if gguf_path.exists():
            gguf_path.unlink()


@pytest.fixture
def temp_adapter_file(tmp_path: Path) -> Generator[Path, None, None]:
    """Provide path to a temporary adapter `.npz` file with automatic cleanup."""
    adapter_path = tmp_path / "test_adapter.npz"
    try:
        yield adapter_path
    finally:
        if adapter_path.exists():
            adapter_path.unlink()
