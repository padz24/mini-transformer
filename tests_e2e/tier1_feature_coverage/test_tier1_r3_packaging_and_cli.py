"""
Tier 1 Feature Coverage: R3 Packaging, Test Suite, and Interactive CLI.
Covers:
- pyproject.toml packaging and module availability
- KV-Cache numerical equivalence (cached vs non-cached absolute difference is 0.0 or within float tolerance)
- Interactive CLI module (`python -m mini_transformer.chat`) execution
"""

import sys
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer
from mini_transformer.tokenizer import BPETokenizer
from mini_transformer.sampler import generate


class TestFeaturePackagingAndCLI:
    """Verifies packaging, KV-Cache equivalence, and CLI chat execution."""

    def test_pyproject_toml_exists_and_package_importable(self, repo_root):
        """Repository must have standard pyproject.toml and clean importability."""
        pyproject_path = repo_root / "pyproject.toml"
        assert pyproject_path.is_file(), "Missing pyproject.toml at repository root"

        import mini_transformer
        assert hasattr(mini_transformer, "__version__")
        assert hasattr(mini_transformer, "MiniTransformer")
        assert hasattr(mini_transformer, "BPETokenizer")
        assert hasattr(mini_transformer, "Dropout")
        assert hasattr(mini_transformer, "CosineAnnealingWarmupLR")

    def test_kv_cache_numerical_equivalence(self, small_transformer_factory):
        """Cached generation logits must be 100% numerically equivalent to non-cached generation."""
        model = small_transformer_factory(d_model=16, n_heads=2, n_layers=2, max_seq_len=32, use_rope=True)
        model.eval()

        prompt_tokens = np.array([[3, 7, 12, 19]], dtype=np.int64)

        # Non-cached forward
        logits_full = model.forward(prompt_tokens, use_cache=False)

        # Cached forward
        logits_cached, kv_caches = model.forward(prompt_tokens, use_cache=True)

        np.testing.assert_allclose(
            logits_cached,
            logits_full,
            rtol=1e-12,
            atol=1e-12,
            err_msg="Initial prompt logits with cache must match non-cached forward pass bit-exactly",
        )

        # Generate next token with and without cache
        next_token = np.array([[5]], dtype=np.int64)
        extended_tokens = np.concatenate([prompt_tokens, next_token], axis=1)

        logits_full_extended = model.forward(extended_tokens, use_cache=False)
        logits_next_cached, _ = model.forward(next_token, past_kvs=kv_caches, use_cache=True)

        np.testing.assert_allclose(
            logits_next_cached[:, -1, :],
            logits_full_extended[:, -1, :],
            rtol=1e-12,
            atol=1e-12,
            err_msg="Cached single-step token decoding logits must be numerically identical to full-context forward",
        )

    def test_interactive_cli_prompt_mode(self, subprocess_chat_runner, pretrained_checkpoint_path):
        """CLI with --prompt flag must generate output text and exit with returncode 0."""
        code, stdout, stderr = subprocess_chat_runner(
            ["--checkpoint", str(pretrained_checkpoint_path), "--prompt", "ROMEO:", "--max-new-tokens", "10"],
            timeout=10.0,
        )
        assert code == 0, f"CLI exited with error code {code}. Stderr: {stderr}"
        assert len(stdout.strip()) > 0, "CLI produced empty output"
        assert "ROMEO:" in stdout, "Generated text should contain prompt"

    def test_interactive_cli_piped_stdin_mode(self, subprocess_chat_runner, pretrained_checkpoint_path):
        """CLI receiving prompt via stdin pipe must respond and cleanly exit."""
        code, stdout, stderr = subprocess_chat_runner(
            ["--checkpoint", str(pretrained_checkpoint_path), "--max-new-tokens", "10"],
            input_text="To be\nquit\n",
            timeout=10.0,
        )
        assert code == 0, f"CLI exited with error code {code}. Stderr: {stderr}"
        assert "Mini-Transformer:" in stdout or "Exiting chat session" in stdout
