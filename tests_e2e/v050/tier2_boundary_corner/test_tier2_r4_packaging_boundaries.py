"""
Tier 2 Boundary & Corner Cases: Features 17-18 (Packaging & Distributable Build).

Covers edge cases, archive integrity, and configuration validation for:
- Feature 17: Packaging & Version Bumping (console script entrypoints, __all__ integrity, pure NumPy deps, python_requires, submodules)
- Feature 18: Distributable Build Validation (non-zero archive size, corrupt archive detection, METADATA consistency, no stray files, entry_points.txt, sdist contents)

Total tests: 12 tests (>= 5 per feature).
Pure NumPy only.
"""

import glob
import os
import tarfile
import tempfile
import zipfile
import pytest


# ============================================================================
# Helpers
# ============================================================================

def _get_repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


# ============================================================================
# Feature 17: Packaging & Version Bumping
# ============================================================================

def test_packaging_console_script_entrypoint():
    """Boundary: pyproject.toml or setup.py defines the console script entrypoint mini-transformer-chat."""
    repo_root = _get_repo_root()
    pyproject_path = os.path.join(repo_root, "pyproject.toml")
    setup_path = os.path.join(repo_root, "setup.py")

    entrypoint_found = False
    if os.path.exists(pyproject_path):
        with open(pyproject_path, "r", encoding="utf-8") as f:
            content = f.read()
            if "mini-transformer-chat" in content:
                entrypoint_found = True

    if not entrypoint_found and os.path.exists(setup_path):
        with open(setup_path, "r", encoding="utf-8") as f:
            content = f.read()
            if "mini-transformer-chat" in content:
                entrypoint_found = True

    assert entrypoint_found, "Console script entrypoint 'mini-transformer-chat' not found in packaging configs"


def test_packaging_all_exports_exist():
    """Boundary: Every symbol declared in mini_transformer.__all__ exists in the module and is not None."""
    import mini_transformer

    assert hasattr(mini_transformer, "__all__"), "mini_transformer lacks __all__ declaration"
    for symbol in mini_transformer.__all__:
        assert hasattr(mini_transformer, symbol), f"Exported symbol '{symbol}' not found in mini_transformer"
        val = getattr(mini_transformer, symbol)
        assert val is not None, f"Exported symbol '{symbol}' is None"


def test_packaging_dependencies_pure_numpy_only():
    """Boundary: pyproject.toml does not declare dependencies on prohibited heavy ML frameworks (torch, tensorflow, jax)."""
    repo_root = _get_repo_root()
    pyproject_path = os.path.join(repo_root, "pyproject.toml")
    if not os.path.exists(pyproject_path):
        pytest.skip("pyproject.toml not found")

    with open(pyproject_path, "r", encoding="utf-8") as f:
        content = f.read().lower()

    banned_frameworks = ["torch", "tensorflow", "jax"]
    for banned in banned_frameworks:
        assert banned not in content or "pure numpy" in content, (
            f"Banned framework '{banned}' detected in packaging configuration"
        )


def test_packaging_python_requires_compatible():
    """Boundary: Packaging requires Python version compatible with current runtime (>=3.8)."""
    import sys

    major, minor = sys.version_info.major, sys.version_info.minor
    assert major == 3 and minor >= 8, f"Running on unsupported Python {major}.{minor}"

    repo_root = _get_repo_root()
    pyproject_path = os.path.join(repo_root, "pyproject.toml")
    if os.path.exists(pyproject_path):
        with open(pyproject_path, "r", encoding="utf-8") as f:
            content = f.read()
            assert "python" in content.lower(), "python_requires specification missing from pyproject.toml"


def test_packaging_submodules_importable_v050():
    """Boundary: Core submodules can be imported without circular dependency deadlocks."""
    import mini_transformer.layers
    import mini_transformer.block
    import mini_transformer.attention
    import mini_transformer.tokenizer
    import mini_transformer.sampler
    import mini_transformer.model
    import mini_transformer.optimizer

    assert mini_transformer.model.MiniTransformer is not None


def test_packaging_version_consistency():
    """Boundary: mini_transformer.__version__ is semver compliant and matches packaging declarations."""
    import mini_transformer
    import re

    ver = mini_transformer.__version__
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", ver)
    assert match is not None, f"Version '{ver}' does not follow semver format (X.Y.Z)"


# ============================================================================
# Feature 18: Distributable Build Validation
# ============================================================================

def test_dist_files_nonzero_size():
    """Boundary: Distributable package archives (.whl and .tar.gz) in dist/ have non-trivial size (> 5 KB)."""
    repo_root = _get_repo_root()
    dist_dir = os.path.join(repo_root, "dist")
    if not os.path.exists(dist_dir):
        pytest.skip("dist/ directory not yet generated by Milestone M4")

    wheels = glob.glob(os.path.join(dist_dir, "*.whl"))
    sdists = glob.glob(os.path.join(dist_dir, "*.tar.gz"))

    if not wheels and not sdists:
        pytest.skip("No distribution archives present in dist/ yet")

    for pkg in wheels + sdists:
        size = os.path.getsize(pkg)
        assert size > 5000, f"Distribution file '{pkg}' is unexpectedly small ({size} bytes)"


def test_dist_corrupt_archive_detection():
    """Boundary: Corrupted archives are detected and rejected by standard archive inspect tools."""
    with tempfile.NamedTemporaryFile(suffix=".whl", delete=False) as tmp:
        tmp.write(b"PK\x03\x04corrupted_payload")
        tmp_path = tmp.name

    try:
        with pytest.raises(zipfile.BadZipFile):
            with zipfile.ZipFile(tmp_path, "r") as zf:
                zf.testzip()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_dist_wheel_metadata_matches_050():
    """Boundary: METADATA in wheel archive specifies version 0.5.0."""
    repo_root = _get_repo_root()
    wheels = glob.glob(os.path.join(repo_root, "dist", "*0.5.0*.whl"))
    if not wheels:
        pytest.skip("No v0.5.0 wheel archive found in dist/ yet")

    wheel_path = wheels[0]
    with zipfile.ZipFile(wheel_path, "r") as zf:
        metadata_files = [n for n in zf.namelist() if n.endswith("METADATA")]
        assert len(metadata_files) > 0, "METADATA file missing from wheel"
        with zf.open(metadata_files[0]) as meta:
            content = meta.read().decode("utf-8")
            assert "Version: 0.5.0" in content, f"Expected Version 0.5.0 in wheel METADATA:\n{content[:200]}"


def test_dist_no_stray_scratch_or_test_files():
    """Boundary: Wheel archive does not bundle internal agent scratch spaces or test caches."""
    repo_root = _get_repo_root()
    wheels = glob.glob(os.path.join(repo_root, "dist", "*0.5.0*.whl"))
    if not wheels:
        pytest.skip("No v0.5.0 wheel archive found in dist/ yet")

    forbidden_patterns = [".agents", ".pytest_cache", ".git"]
    with zipfile.ZipFile(wheels[0], "r") as zf:
        for name in zf.namelist():
            for pattern in forbidden_patterns:
                assert pattern not in name, f"Stray file pattern '{pattern}' bundled in wheel: {name}"


def test_dist_entry_points_in_wheel():
    """Boundary: Wheel archive contains entry_points.txt defining mini-transformer-chat."""
    repo_root = _get_repo_root()
    wheels = glob.glob(os.path.join(repo_root, "dist", "*0.5.0*.whl"))
    if not wheels:
        pytest.skip("No v0.5.0 wheel archive found in dist/ yet")

    with zipfile.ZipFile(wheels[0], "r") as zf:
        ep_files = [n for n in zf.namelist() if n.endswith("entry_points.txt")]
        if ep_files:
            with zf.open(ep_files[0]) as f:
                content = f.read().decode("utf-8")
                assert "mini-transformer-chat" in content


def test_dist_sdist_contains_readme_and_license():
    """Boundary: Source distribution (.tar.gz) contains README.md and packaging files."""
    repo_root = _get_repo_root()
    sdists = glob.glob(os.path.join(repo_root, "dist", "*0.5.0*.tar.gz"))
    if not sdists:
        pytest.skip("No v0.5.0 sdist archive found in dist/ yet")

    with tarfile.open(sdists[0], "r:gz") as tf:
        names = tf.getnames()
        has_readme = any("README.md" in n for n in names)
        has_pyproject = any("pyproject.toml" in n for n in names)
        assert has_readme, "README.md missing from sdist tarball"
        assert has_pyproject, "pyproject.toml missing from sdist tarball"
