"""
Shared Pytest Fixtures for mini-transformer v0.5.0 E2E Test Suite.

Provides session and function-scoped fixtures for:
- chatml_messages: Standard multi-turn dialogue message lists.
- chatml_tokenizer: Pre-configured BPETokenizer with ChatML special tokens.
- gqa_small_transformer_factory: Deterministic GQA MiniTransformer model factory.
- temp_quantized_checkpoint: Temporary INT8 quantized .npz checkpoint lifecycle fixture.
- streaming_collector: Generator token consumer and streaming validator.
- v050_subprocess_chat_runner: Subprocess runner for mini_transformer.chat CLI.
"""

import inspect
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Dict, Generator, List, Tuple
import numpy as np
import pytest


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Returns the absolute Path to the repository root directory."""
    return Path(__file__).resolve().parent.parent.parent


@pytest.fixture(scope="session")
def bpe_vocab_path(repo_root: Path) -> Path:
    """Returns the absolute Path to data/vocab_bpe.json."""
    path = repo_root / "data" / "vocab_bpe.json"
    assert path.is_file(), f"BPE vocab file not found at {path}"
    return path


@pytest.fixture(scope="session")
def pretrained_checkpoint_path(repo_root: Path) -> Path:
    """Returns the absolute Path to data/model_v03.npz."""
    path = repo_root / "data" / "model_v03.npz"
    assert path.is_file(), f"Pretrained checkpoint not found at {path}"
    return path


@pytest.fixture
def chatml_messages() -> List[Dict[str, str]]:
    """
    Standard multi-turn dialogue message list adhering to ChatML role conventions.
    """
    return [
        {
            "role": "system",
            "content": "You are a helpful Shakespearean AI assistant.",
        },
        {
            "role": "user",
            "content": "Tell me of fair Verona.",
        },
        {
            "role": "assistant",
            "content": "Two households, both alike in dignity, In fair Verona, where we lay our scene.",
        },
    ]


@pytest.fixture
def chatml_tokenizer(bpe_vocab_path: Path):
    """
    Pre-configured BPETokenizer instance with registered ChatML special tokens:
    <|system|>, <|user|>, <|assistant|>, <|endoftext|>.
    """
    from mini_transformer.tokenizer import BPETokenizer

    tokenizer = BPETokenizer.load(str(bpe_vocab_path))
    if hasattr(tokenizer, "add_special_tokens"):
        tokenizer.add_special_tokens(
            ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]
        )
    return tokenizer


@pytest.fixture
def gqa_small_transformer_factory():
    """
    Factory fixture creating deterministic, lightweight GQA MiniTransformer instances
    for fast unit and integration testing.
    """
    def _create_model(
        vocab_size: int = 32,
        d_model: int = 16,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        n_layers: int = 1,
        max_seq_len: int = 16,
        dropout: float = 0.0,
        seed: int = 42,
        **kwargs,
    ):
        np.random.seed(seed)
        from mini_transformer.model import MiniTransformer

        sig = inspect.signature(MiniTransformer.__init__)
        init_kwargs = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "max_seq_len": max_seq_len,
        }
        if "dropout" in sig.parameters:
            init_kwargs["dropout"] = dropout
        if "n_kv_heads" in sig.parameters:
            init_kwargs["n_kv_heads"] = n_kv_heads

        init_kwargs.update(kwargs)
        return MiniTransformer(**init_kwargs)

    return _create_model


@pytest.fixture
def temp_quantized_checkpoint(tmp_path: Path) -> Generator[Path, None, None]:
    """
    Creates a temporary INT8 quantized .npz model checkpoint and yields its path.
    Guarantees cleanup after test completion.
    """
    checkpoint_path = tmp_path / "temp_quantized_checkpoint.npz"
    np.random.seed(42)

    weights_dict = {
        "config_vocab_size": np.array(32),
        "config_d_model": np.array(16),
        "config_n_heads": np.array(4),
        "config_n_kv_heads": np.array(2),
        "config_n_layers": np.array(1),
        "config_max_seq_len": np.array(16),
        "config_quantized_int8": np.array(True),
        "param_tok_emb.w": np.random.randn(32, 16).astype(np.float32),
        "param_blocks.0.attn.q_proj.w_qint8": np.random.randint(-127, 128, size=(16, 16), dtype=np.int8),
        "param_blocks.0.attn.q_proj.w_scale": np.full(16, 0.01, dtype=np.float32),
        "param_blocks.0.attn.k_proj.w_qint8": np.random.randint(-127, 128, size=(16, 8), dtype=np.int8),
        "param_blocks.0.attn.k_proj.w_scale": np.full(16, 0.01, dtype=np.float32),
        "param_blocks.0.attn.v_proj.w_qint8": np.random.randint(-127, 128, size=(16, 8), dtype=np.int8),
        "param_blocks.0.attn.v_proj.w_scale": np.full(16, 0.01, dtype=np.float32),
        "param_blocks.0.attn.out_proj.w_qint8": np.random.randint(-127, 128, size=(16, 16), dtype=np.int8),
        "param_blocks.0.attn.out_proj.w_scale": np.full(16, 0.01, dtype=np.float32),
        "param_blocks.0.ln1.gamma": np.ones(16, dtype=np.float32),
        "param_blocks.0.ln2.gamma": np.ones(16, dtype=np.float32),
        "param_ln_f.gamma": np.ones(16, dtype=np.float32),
    }
    np.savez(checkpoint_path, **weights_dict)
    yield checkpoint_path
    if checkpoint_path.exists():
        checkpoint_path.unlink()


@pytest.fixture
def streaming_collector() -> Callable:
    """
    Helper fixture to consume and validate generator streaming tokens.
    Returns a dict with tokens list, joined full text, and chunk count.
    """
    def _collect(generator) -> Dict[str, Any]:
        chunks = []
        for chunk in generator:
            assert isinstance(chunk, str), f"Expected string token chunk, got {type(chunk)}"
            chunks.append(chunk)
        return {
            "tokens": chunks,
            "full_text": "".join(chunks),
            "num_chunks": len(chunks),
        }

    return _collect


@pytest.fixture
def v050_subprocess_chat_runner(repo_root: Path) -> Callable:
    """
    Subprocess execution wrapper for mini_transformer.chat supporting v0.5.0 CLI options
    (--top-p, --repetition-penalty, --no-cache) and interactive stdin input.
    """
    def _run(
        args: List[str],
        input_text: str = "",
        timeout: float = 10.0,
        cwd: str = None,
        env: dict = None,
    ) -> Tuple[int, str, str]:
        if cwd is None:
            cwd = str(repo_root)

        run_env = os.environ.copy()
        pythonpath = str(repo_root)
        if "PYTHONPATH" in run_env:
            pythonpath = f"{pythonpath}:{run_env['PYTHONPATH']}"
        run_env["PYTHONPATH"] = pythonpath

        if env:
            run_env.update(env)

        cmd = [sys.executable, "-m", "mini_transformer.chat"] + list(args)

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=cwd,
            env=run_env,
        )

        try:
            stdout, stderr = proc.communicate(input=input_text, timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            return -9, stdout, stderr

        return proc.returncode, stdout, stderr

    return _run
