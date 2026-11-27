"""
Shared Pytest Fixtures for mini-transformer E2E Test Suite.
Provides reusable corpus paths, pretrained checkpoints, lightweight deterministic models,
and CLI execution subprocess helpers.
"""

import inspect
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Returns the absolute Path to the repository root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def corpus_80k_path(repo_root: Path) -> Path:
    """Returns the absolute Path to the 80,000-character input corpus (data/input.txt)."""
    path = repo_root / "data" / "input.txt"
    assert path.is_file(), f"Corpus file not found at {path}"
    return path


@pytest.fixture(scope="session")
def corpus_80k_text(corpus_80k_path: Path) -> str:
    """Returns the full text contents of data/input.txt as a Python string."""
    return corpus_80k_path.read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def pretrained_checkpoint_path(repo_root: Path) -> Path:
    """Returns the absolute Path to data/model_v03.npz."""
    path = repo_root / "data" / "model_v03.npz"
    assert path.is_file(), f"Pretrained checkpoint not found at {path}"
    return path


@pytest.fixture(scope="session")
def bpe_vocab_path(repo_root: Path) -> Path:
    """Returns the absolute Path to data/vocab_bpe.json."""
    path = repo_root / "data" / "vocab_bpe.json"
    assert path.is_file(), f"BPE vocab file not found at {path}"
    return path


@pytest.fixture
def small_transformer_factory():
    """
    Factory fixture creating deterministic, lightweight MiniTransformer instances
    for fast unit and integration testing.
    """
    def _create_model(
        vocab_size: int = 32,
        d_model: int = 16,
        n_heads: int = 2,
        n_layers: int = 1,
        max_seq_len: int = 16,
        dropout: float = 0.0,
        seed: int = 42,
        **kwargs,
    ) -> MiniTransformer:
        np.random.seed(seed)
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
        init_kwargs.update(kwargs)
        return MiniTransformer(**init_kwargs)

    return _create_model


@pytest.fixture
def subprocess_chat_runner(repo_root: Path):
    """
    Helper fixture running `python3 -m mini_transformer.chat` via subprocess.
    Returns (returncode, stdout, stderr).
    """
    def _run(
        args: list[str],
        input_text: str = "",
        timeout: float = 10.0,
        cwd: str = None,
        env: dict = None,
    ) -> tuple[int, str, str]:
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
