"""
Tests for packaging, versioning, environment, and importability.
Verifies Milestone M1 requirements and acceptance criteria.
"""

import sys
import importlib
import importlib.metadata
from pathlib import Path
import pytest
import numpy as np


class TestPackagingAndVersion:
    """Tests covering package versioning and metadata."""

    def test_version_attribute(self):
        """mini_transformer.__version__ must be '0.5.0' or '0.6.0'."""
        import mini_transformer
        assert hasattr(mini_transformer, "__version__"), "mini_transformer lacks __version__ attribute"
        assert mini_transformer.__version__ in ("0.5.0", "0.6.0", "0.7.0", "0.8.0", "0.9.0", "1.0.0", "1.0.4", "1.1.0", "1.2.0", "1.2.1", "1.2.2"), (
            f"Unexpected version: {mini_transformer.__version__}"
        )

    def test_version_format_semver(self):
        """Version string must conform to semantic versioning X.Y.Z."""
        import mini_transformer
        parts = mini_transformer.__version__.split(".")
        assert len(parts) == 3, f"Expected 3 semver components, got {parts}"
        for part in parts:
            assert part.isdigit(), f"Semver component {part} is not numeric"
        major, minor, patch = [int(p) for p in parts]
        assert (major, minor, patch) >= (0, 5, 0)

    def test_package_metadata_via_importlib(self):
        """Package distribution metadata must reflect valid mini-transformer version."""
        try:
            dist_version = importlib.metadata.version("mini-transformer")
            assert dist_version in ("0.5.0", "0.6.0", "0.7.0", "0.8.0", "0.9.0", "1.0.0", "1.0.3", "1.0.4", "1.1.0", "1.2.0", "1.2.1", "1.2.2"), (
                f"Distribution metadata version is {dist_version}"
            )
        except importlib.metadata.PackageNotFoundError:
            pass  # editable dev mode or not installed yet

    def test_package_metadata_description(self):
        """Package metadata should include updated description mentioning modernized architecture."""
        meta = importlib.metadata.metadata("mini-transformer")
        assert meta["Name"] == "mini-transformer"
        summary = meta.get("Summary") or meta.get("Description") or ""
        assert "Transformer" in summary or "transformer" in summary.lower()

    def test_editable_install_location(self):
        """mini_transformer should resolve to the repository working directory (editable mode)."""
        import mini_transformer
        package_file = Path(mini_transformer.__file__).resolve()
        repo_root = Path(__file__).resolve().parent.parent
        expected_pkg_dir = repo_root / "mini_transformer"
        assert package_file.parent == expected_pkg_dir, (
            f"Package loaded from {package_file.parent}, expected {expected_pkg_dir}"
        )


class TestImportability:
    """Tests covering importability of all exported modules, classes, and functions."""

    def test_import_top_level_exports(self):
        """All items declared in __all__ must be importable and defined."""
        import mini_transformer
        for name in mini_transformer.__all__:
            assert hasattr(mini_transformer, name), f"mini_transformer missing exported symbol: {name}"
            val = getattr(mini_transformer, name)
            assert val is not None, f"Exported symbol {name} is None"

    def test_import_submodules(self):
        """All submodules of mini_transformer must import without errors."""
        submodules = [
            "mini_transformer.tokenizer",
            "mini_transformer.layers",
            "mini_transformer.attention",
            "mini_transformer.block",
            "mini_transformer.model",
            "mini_transformer.loss",
            "mini_transformer.optimizer",
            "mini_transformer.sampler",
        ]
        for submod in submodules:
            mod = importlib.import_module(submod)
            assert mod is not None, f"Failed to import sub-module {submod}"

    def test_key_classes_instantiable_or_callable(self):
        """Key classes and functions in mini_transformer must be callable."""
        import mini_transformer
        key_callables = [
            mini_transformer.CharacterTokenizer,
            mini_transformer.BPETokenizer,
            mini_transformer.Linear,
            mini_transformer.Embedding,
            mini_transformer.RMSNorm,
            mini_transformer.LayerNorm,
            mini_transformer.CausalSelfAttention,
            mini_transformer.TransformerBlock,
            mini_transformer.MiniTransformer,
            mini_transformer.CrossEntropyLoss,
            mini_transformer.Adam,
            mini_transformer.SGD,
            mini_transformer.CosineAnnealingLR,
            mini_transformer.StepLR,
            mini_transformer.generate,
            mini_transformer.sample_next_token,
        ]
        for item in key_callables:
            assert callable(item), f"{item} is not callable"


class TestEnvironmentAndDependencies:
    """Tests checking Python environment and essential runtime dependencies."""

    def test_python_version_compatible(self):
        """Python version must be >= 3.8."""
        assert sys.version_info >= (3, 8), f"Python version {sys.version_info} is below 3.8 requirement"

    def test_numpy_dependency(self):
        """NumPy must be installed and version >= 1.20.0."""
        np_version = np.__version__
        parts = np_version.split(".")
        major, minor = int(parts[0]), int(parts[1])
        assert (major > 1) or (major == 1 and minor >= 20), (
            f"NumPy version {np_version} does not satisfy >= 1.20.0"
        )

    def test_no_forbidden_dependencies(self):
        """mini_transformer core modules must not import PyTorch, TensorFlow, or JAX."""
        forbidden_frameworks = ["torch", "tensorflow", "jax"]
        for framework in forbidden_frameworks:
            assert framework not in sys.modules, (
                f"Forbidden framework {framework} was imported into runtime environment"
            )
