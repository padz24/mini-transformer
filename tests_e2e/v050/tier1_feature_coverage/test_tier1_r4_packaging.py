"""
Tier 1 Feature Coverage: Release Packaging & Distribution (Features 17-18).

Covers:
- Feature 17: Packaging & Version Bumping (pyproject.toml, setup.py, __init__.py)
- Feature 18: Distributable Build (dist/*.whl, dist/*.tar.gz)
"""

import importlib
import re
import tarfile
import zipfile
from pathlib import Path
import pytest


# ==============================================================================
# Feature 17: Packaging & Version Bumping
# ==============================================================================

def test_version_string_050():
    """F17: mini_transformer.__version__ is 0.5.0 or 0.6.0."""
    import mini_transformer

    assert mini_transformer.__version__ in ("0.5.0", "0.6.0"), (
        f"Expected version 0.5.0 or 0.6.0, found {mini_transformer.__version__}"
    )


def test_semver_components_050():
    """F17: Semantic version breakdown confirms Major=0, Minor=5 or 6, Patch=0."""
    import mini_transformer

    parts = [int(p) for p in mini_transformer.__version__.split(".")]
    assert len(parts) == 3, f"Expected 3 semver components, got {parts}"
    assert (parts[0], parts[1], parts[2]) in ((0, 5, 0), (0, 6, 0))


def test_pyproject_toml_version_050(repo_root):
    """F17: pyproject.toml defines version = '0.5.0' or '0.6.0'."""
    pyproject_path = repo_root / "pyproject.toml"
    assert pyproject_path.is_file(), "pyproject.toml not found"
    content = pyproject_path.read_text(encoding="utf-8")
    assert re.search(r'version\s*=\s*["\']0\.[56]\.0["\']', content), (
        "pyproject.toml does not declare version = '0.5.0' or '0.6.0'"
    )


def test_setup_py_version_050(repo_root):
    """F17: setup.py defines version='0.5.0' or '0.6.0'."""
    setup_path = repo_root / "setup.py"
    assert setup_path.is_file(), "setup.py not found"
    content = setup_path.read_text(encoding="utf-8")
    assert re.search(r'version\s*=\s*["\']0\.[56]\.0["\']', content), (
        "setup.py does not declare version='0.5.0' or '0.6.0'"
    )


def test_all_submodules_importable_v050():
    """F17: All core submodules including sft and quantization can be imported."""
    modules = [
        "mini_transformer.tokenizer",
        "mini_transformer.layers",
        "mini_transformer.attention",
        "mini_transformer.block",
        "mini_transformer.model",
        "mini_transformer.loss",
        "mini_transformer.optimizer",
        "mini_transformer.sampler",
        "mini_transformer.chat",
        "mini_transformer.quantization",
        "mini_transformer.sft",
    ]
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None, f"Failed to import {mod_name}"


def test_public_all_exports_match_definitions():
    """F17: All symbols declared in mini_transformer.__all__ exist and are accessible."""
    import mini_transformer

    assert hasattr(mini_transformer, "__all__")
    assert isinstance(mini_transformer.__all__, list)
    for sym in mini_transformer.__all__:
        assert hasattr(mini_transformer, sym), f"Symbol '{sym}' in __all__ not found in package"


# ==============================================================================
# Feature 18: Distributable Build
# ==============================================================================

def test_wheel_file_exists(repo_root):
    """F18: Wheel package mini_transformer-0.5.0-*.whl exists in dist/."""
    dist_dir = repo_root / "dist"
    assert dist_dir.is_dir(), "dist/ directory not found"
    wheels = list(dist_dir.glob("mini_transformer-0.5.0-*.whl"))
    assert len(wheels) >= 1, f"No 0.5.0 wheel found in dist/: {list(dist_dir.iterdir())}"


def test_sdist_file_exists(repo_root):
    """F18: Source distribution mini_transformer-0.5.0*.tar.gz exists in dist/."""
    dist_dir = repo_root / "dist"
    assert dist_dir.is_dir(), "dist/ directory not found"
    sdists = list(dist_dir.glob("mini_transformer-0.5.0*.tar.gz"))
    assert len(sdists) >= 1, f"No 0.5.0 sdist found in dist/: {list(dist_dir.iterdir())}"


def test_wheel_is_valid_zip(repo_root):
    """F18: Wheel package opens as a valid zip archive without corruption."""
    dist_dir = repo_root / "dist"
    wheels = list(dist_dir.glob("mini_transformer-0.5.0-*.whl"))
    assert len(wheels) >= 1
    with zipfile.ZipFile(wheels[0], "r") as zf:
        namelist = zf.namelist()
        assert len(namelist) > 0
        corrupted = zf.testzip()
        assert corrupted is None, f"Corrupted file in wheel: {corrupted}"


def test_sdist_is_valid_tar(repo_root):
    """F18: Source distribution opens as a valid tar archive without corruption."""
    dist_dir = repo_root / "dist"
    sdists = list(dist_dir.glob("mini_transformer-0.5.0*.tar.gz"))
    assert len(sdists) >= 1
    with tarfile.open(sdists[0], "r:gz") as tf:
        members = tf.getmembers()
        assert len(members) > 0


def test_wheel_contains_all_modules(repo_root):
    """F18: Wheel package contains all required modules (quantization, sft, attention, etc.)."""
    dist_dir = repo_root / "dist"
    wheels = list(dist_dir.glob("mini_transformer-0.5.0-*.whl"))
    assert len(wheels) >= 1
    with zipfile.ZipFile(wheels[0], "r") as zf:
        namelist = zf.namelist()
        expected_modules = [
            "mini_transformer/tokenizer.py",
            "mini_transformer/attention.py",
            "mini_transformer/model.py",
            "mini_transformer/quantization.py",
            "mini_transformer/sft.py",
            "mini_transformer/sampler.py",
            "mini_transformer/chat.py",
        ]
        for exp in expected_modules:
            assert any(name.endswith(exp) for name in namelist), f"Module {exp} missing in wheel"


def test_dist_files_nonzero_size(repo_root):
    """F18: Both wheel and sdist files are non-empty and exceed 10 KB."""
    dist_dir = repo_root / "dist"
    wheels = list(dist_dir.glob("mini_transformer-0.5.0-*.whl"))
    sdists = list(dist_dir.glob("mini_transformer-0.5.0*.tar.gz"))
    assert len(wheels) >= 1
    assert len(sdists) >= 1

    whl_size = wheels[0].stat().st_size
    sdist_size = sdists[0].stat().st_size
    assert whl_size > 10 * 1024, f"Wheel size {whl_size} too small (expected > 10 KB)"
    assert sdist_size > 10 * 1024, f"Sdist size {sdist_size} too small (expected > 10 KB)"
