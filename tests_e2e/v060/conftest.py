"""
tests_e2e/v060/conftest.py
Shared Pytest Fixtures for mini-transformer v0.6.0 E2E Test Suite.
Provides fast, deterministic fixtures with pure NumPy and Python standard library.
"""

import gc
import json
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union
import urllib.error
import urllib.request
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer

if not hasattr(MiniTransformer, "get_params_and_grads"):
    MiniTransformer.get_params_and_grads = MiniTransformer.get_all_params_and_grads


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Returns the absolute Path to the repository root directory."""
    return Path(__file__).resolve().parent.parent.parent


@pytest.fixture
def tiny_model_config() -> Dict[str, Any]:
    """Lightweight hyperparameter config ensuring <5ms execution per forward/backward pass."""
    return {
        "vocab_size": 32,
        "d_model": 16,
        "n_head": 2,
        "n_kv_heads": 2,
        "n_layer": 1,
        "block_size": 32,
        "window_size": 16,
        "tie_weights": False,
        "dropout": 0.0,
    }


@pytest.fixture
def dummy_tokenizer():
    """
    Fast character-level or dummy BPE tokenizer with ChatML special tokens:
    <|system|>, <|user|>, <|assistant|>, <|endoftext|>.
    """
    class DummyChatMLTokenizer:
        def __init__(self):
            self.special_tokens = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]
            self.token_to_id = {tok: i for i, tok in enumerate(self.special_tokens)}
            for code in range(32, 60):
                ch = chr(code)
                if ch not in self.token_to_id and len(self.token_to_id) < 32:
                    self.token_to_id[ch] = len(self.token_to_id)
            self.id_to_token = {v: k for k, v in self.token_to_id.items()}
            self.vocab_size = 32
            self.eos_token_id = self.token_to_id["<|endoftext|>"]
            self.endoftext_token_id = self.token_to_id["<|endoftext|>"]
            self.unk_token_id = 4
            self.inverse_vocab = self.token_to_id
            self.vocab = self.id_to_token

        def encode(self, text: str) -> List[int]:
            tokens = []
            i = 0
            while i < len(text):
                matched = False
                for st in self.special_tokens:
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

        def decode(self, token_ids: Union[List[int], np.ndarray]) -> str:
            if isinstance(token_ids, np.ndarray):
                token_ids = token_ids.flatten().tolist()
            return "".join(self.id_to_token.get(int(t), "?") for t in token_ids)

    return DummyChatMLTokenizer()


@pytest.fixture
def tiny_transformer_factory(tiny_model_config):
    """
    Factory creating deterministic lightweight MiniTransformer models.
    """
    def _create_model(seed: int = 42, **kwargs) -> MiniTransformer:
        np.random.seed(seed)
        cfg = tiny_model_config.copy()
        cfg.update(kwargs)
        return MiniTransformer(**cfg)

    return _create_model


@pytest.fixture
def free_port() -> int:
    """Finds and allocates an ephemeral unused port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port = s.getsockname()[1]
    return port


@pytest.fixture
def ephemeral_http_server(free_port, tiny_transformer_factory, dummy_tokenizer) -> Generator[str, None, None]:
    """
    Spins up ChatCompletionServer on an ephemeral port in a daemon thread.
    Polls /health until responsive, yields base URL, and cleans up on teardown.
    """
    try:
        from mini_transformer.server import ChatCompletionServer
    except ImportError:
        pytest.skip("mini_transformer.server not yet implemented")

    model = tiny_transformer_factory()
    try:
        server = ChatCompletionServer(
            model=model,
            tokenizer=dummy_tokenizer,
            host="127.0.0.1",
            port=free_port,
        )
    except TypeError:
        server = ChatCompletionServer(
            host="127.0.0.1",
            port=free_port,
            model=model,
            tokenizer=dummy_tokenizer,
        )

    server_thread = None
    if hasattr(server, "start"):
        server.start(background=True)
    elif hasattr(server, "serve_forever"):
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

    base_url = f"http://127.0.0.1:{free_port}"

    # Poll /health endpoint until server is ready (timeout 3.0s)
    deadline = time.time() + 3.0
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
        if hasattr(server, "stop"):
            server.stop()
        if hasattr(server, "shutdown"):
            server.shutdown()
        if hasattr(server, "server_close"):
            server.server_close()
        raise RuntimeError("ephemeral_http_server failed to initialize within 3s")

    yield base_url

    # Teardown
    try:
        if hasattr(server, "stop"):
            server.stop()
        if hasattr(server, "shutdown"):
            server.shutdown()
        if hasattr(server, "server_close"):
            server.server_close()
    except Exception:
        pass


@pytest.fixture
def sse_chunk_collector() -> Callable:
    """
    Utility fixture to stream and parse SSE chunks from HTTP response.
    Returns parsed event payloads and full assembled text.
    """
    def _collect(response_fp) -> Dict[str, Any]:
        chunks = []
        collected_tokens = []
        done_received = False

        for raw_line in response_fp:
            if isinstance(raw_line, bytes):
                line = raw_line.decode("utf-8").strip()
            else:
                line = str(raw_line).strip()
            if not line:
                continue
            if line.startswith("data: "):
                payload = line[6:].strip()
                if payload == "[DONE]":
                    done_received = True
                    break
                parsed = json.loads(payload)
                chunks.append(parsed)
                if "choices" in parsed and len(parsed["choices"]) > 0:
                    delta = parsed["choices"][0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        collected_tokens.append(content)

        return {
            "chunks": chunks,
            "tokens": collected_tokens,
            "full_text": "".join(collected_tokens),
            "done_received": done_received,
        }

    return _collect


@pytest.fixture
def temp_safetensors_file(tmp_path: Path) -> Generator[Path, None, None]:
    """Provides path to a temporary .safetensors file with automatic cleanup."""
    st_path = tmp_path / "test_model.safetensors"
    yield st_path
    if st_path.exists():
        st_path.unlink()


@pytest.fixture
def temp_adapter_file(tmp_path: Path) -> Generator[Path, None, None]:
    """Provides path to a temporary adapter .npz file with automatic cleanup."""
    adapter_path = tmp_path / "test_adapter.npz"
    yield adapter_path
    if adapter_path.exists():
        adapter_path.unlink()


@pytest.fixture
def sample_preference_pairs() -> List[Dict[str, str]]:
    """Standard sample list of preference dialogue pairs for SimPO testing."""
    return [
        {
            "prompt": "<|user|>\nWhat is 2+2?<|endoftext|>\n<|assistant|>\n",
            "chosen": "2+2 equals 4.<|endoftext|>\n",
            "rejected": "I think it might be 5 or maybe 7.<|endoftext|>\n",
        },
        {
            "prompt": "<|user|>\nName the capital of France.<|endoftext|>\n<|assistant|>\n",
            "chosen": "The capital of France is Paris.<|endoftext|>\n",
            "rejected": "London is the capital.<|endoftext|>\n",
        },
        {
            "prompt": "<|user|>\nIs the earth round?<|endoftext|>\n<|assistant|>\n",
            "chosen": "Yes, Earth is an oblate spheroid.<|endoftext|>\n",
            "rejected": "No, it is flat.<|endoftext|>\n",
        },
    ]
