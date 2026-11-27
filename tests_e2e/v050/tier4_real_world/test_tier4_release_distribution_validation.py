"""
Tier 4 Real-World Application Scenario D:
Release Distribution Validation & Package Integrity E2E.

Lifecycle:
Verification of v0.5.0 version synchronization across pyproject.toml, setup.py, __init__.py
-> Distributable build generation in dist/ (.whl and .tar.gz)
-> Archive integrity and file manifest inspection
-> Simulated package installation and public API export verification.
"""

import email
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import zipfile
import pytest


# ==============================================================================
# Scenario D: Test Cases
# ==============================================================================

def test_tier4_release_version_synchronization(repo_root: Path):
    """
    Scenario D.1: Version synchronization across package source and build configs:
    - Verifies that mini_transformer.__version__ is '0.5.0' or '0.6.0'.
    - Verifies that pyproject.toml defines version = '0.5.0' or '0.6.0'.
    - Verifies that setup.py defines version='0.5.0' or '0.6.0'.
    - Verifies SemVer components: (0, 5, 0) or (0, 6, 0).
    """
    import mini_transformer

    # 1. Package __version__
    assert mini_transformer.__version__ in ("0.5.0", "0.6.0"), (
        f"mini_transformer.__version__ is {mini_transformer.__version__}, expected '0.5.0' or '0.6.0'"
    )

    parts = [int(p) for p in mini_transformer.__version__.split(".")]
    assert len(parts) == 3, f"Expected 3 semver components, got {parts}"
    assert (parts[0], parts[1], parts[2]) in ((0, 5, 0), (0, 6, 0))

    # 2. pyproject.toml
    pyproject_path = repo_root / "pyproject.toml"
    assert pyproject_path.is_file(), f"pyproject.toml missing at {pyproject_path}"
    pyproject_text = pyproject_path.read_text(encoding="utf-8")
    assert re.search(r'version\s*=\s*["\']0\.[56]\.0["\']', pyproject_text), (
        "pyproject.toml does not declare version = '0.5.0' or '0.6.0'"
    )

    # 3. setup.py
    setup_path = repo_root / "setup.py"
    assert setup_path.is_file(), f"setup.py missing at {setup_path}"
    setup_text = setup_path.read_text(encoding="utf-8")
    assert re.search(r'version\s*=\s*["\']0\.[56]\.0["\']', setup_text), (
        "setup.py does not declare version = '0.5.0' or '0.6.0'"
    )


def test_tier4_distributable_build_generation_and_integrity(repo_root: Path):
    """
    Scenario D.2: Distributable build generation and archive integrity:
    - Verifies existence of mini_transformer-0.5.0 wheel (.whl) and source distribution (.tar.gz) in dist/.
    - Verifies file sizes > 10 KB.
    - Tests wheel archive integrity using zipfile.testzip() (must return None indicating zero corrupted files).
    - Tests source archive integrity using tarfile.open() without read errors.
    """
    dist_dir = repo_root / "dist"
    assert dist_dir.is_dir(), f"dist/ directory missing at {dist_dir}"

    wheels = sorted(dist_dir.glob("mini_transformer-0.5.0*.whl"))
    assert len(wheels) >= 1, f"No 0.5.0 wheel found in dist/: {list(dist_dir.iterdir())}"
    wheel_path = wheels[0]

    sdists = sorted(dist_dir.glob("mini_transformer-0.5.0*.tar.gz"))
    assert len(sdists) >= 1, f"No 0.5.0 sdist found in dist/: {list(dist_dir.iterdir())}"
    sdist_path = sdists[0]

    # File size validation
    whl_size = wheel_path.stat().st_size
    assert whl_size > 10 * 1024, f"Wheel file size {whl_size} bytes is unexpectedly small (< 10 KB)"

    sdist_size = sdist_path.stat().st_size
    assert sdist_size > 10 * 1024, f"Sdist file size {sdist_size} bytes is unexpectedly small (< 10 KB)"

    # Wheel integrity test
    with zipfile.ZipFile(wheel_path, "r") as zf:
        corrupted = zf.testzip()
        assert corrupted is None, f"Corrupted file found in wheel: {corrupted}"
        namelist = zf.namelist()
        assert len(namelist) >= 10, f"Wheel archive has suspiciously few files: {len(namelist)}"

    # Sdist integrity test
    with tarfile.open(sdist_path, "r:gz") as tf:
        members = tf.getmembers()
        assert len(members) >= 10, f"Sdist archive has suspiciously few members: {len(members)}"


def test_tier4_archive_file_manifest_inspection(repo_root: Path):
    """
    Scenario D.3: Inspection of wheel file manifest and cleanliness:
    - Confirms all core modules (quantization, sft, attention, etc.) are present in the wheel.
    - Confirms console script entrypoint mini-transformer-chat is configured in entry_points.txt.
    - Confirms hygiene: wheel does NOT bundle tests, test caches, .agents/, or git directories.
    """
    dist_dir = repo_root / "dist"
    wheels = sorted(dist_dir.glob("mini_transformer-0.5.0*.whl"))
    assert len(wheels) >= 1, f"No 0.5.0 wheel found in {dist_dir}"
    wheel_path = wheels[0]

    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = zf.namelist()

    # Core modules that must exist
    required_modules = [
        "mini_transformer/__init__.py",
        "mini_transformer/tokenizer.py",
        "mini_transformer/layers.py",
        "mini_transformer/attention.py",
        "mini_transformer/block.py",
        "mini_transformer/model.py",
        "mini_transformer/loss.py",
        "mini_transformer/optimizer.py",
        "mini_transformer/sampler.py",
        "mini_transformer/chat.py",
        "mini_transformer/quantization.py",
        "mini_transformer/sft.py",
    ]
    for mod in required_modules:
        assert any(n.endswith(mod) for n in names), f"Required module '{mod}' missing from wheel manifest"

    # Hygiene check: forbidden paths
    forbidden_prefixes = ["tests/", "tests_e2e/", ".agents/", ".git/", ".pytest_cache/"]
    for n in names:
        for forbidden in forbidden_prefixes:
            assert not n.startswith(forbidden), f"Stray path '{n}' found in distributable wheel"

    # Entry point check
    entry_point_files = [n for n in names if n.endswith("entry_points.txt")]
    assert len(entry_point_files) >= 1, "Wheel is missing entry_points.txt"
    with zipfile.ZipFile(wheel_path, "r") as zf:
        ep_content = zf.read(entry_point_files[0]).decode("utf-8")
    assert "mini-transformer-chat" in ep_content, f"Console script 'mini-transformer-chat' missing in entry_points.txt:\n{ep_content}"


def test_tier4_wheel_metadata_and_pure_numpy_dependencies(repo_root: Path):
    """
    Scenario D.4: Wheel METADATA verification:
    - Reads METADATA file from wheel's .dist-info.
    - Asserts Name is mini-transformer and Version is 0.5.0.
    - Asserts Requires-Python is defined.
    - Pure NumPy constraint: asserts numpy is listed, and strictly asserts torch, tensorflow,
      and jax are NOT in dependencies.
    """
    dist_dir = repo_root / "dist"
    wheels = sorted(dist_dir.glob("mini_transformer-0.5.0*.whl"))
    assert len(wheels) >= 1, f"No 0.5.0 wheel found in {dist_dir}"
    wheel_path = wheels[0]

    with zipfile.ZipFile(wheel_path, "r") as zf:
        metadata_files = [n for n in zf.namelist() if n.endswith("METADATA")]
        assert len(metadata_files) >= 1, "Wheel is missing METADATA"
        metadata_text = zf.read(metadata_files[0]).decode("utf-8")

    meta = email.message_from_string(metadata_text)
    assert meta.get("Name") == "mini-transformer", f"Expected Name 'mini-transformer', got {meta.get('Name')}"
    assert meta.get("Version") == "0.5.0", f"Expected Version '0.5.0', got {meta.get('Version')}"
    assert meta.get("Requires-Python") is not None, "Requires-Python not defined in wheel METADATA"

    requires_dist = meta.get_all("Requires-Dist") or []
    # Must require numpy
    assert any("numpy" in req.lower() for req in requires_dist), f"NumPy dependency missing in {requires_dist}"

    # Pure NumPy constraint: no torch, tensorflow, or jax
    forbidden_frameworks = ["torch", "tensorflow", "jax", "keras", "flax"]
    for req in requires_dist:
        for forbidden in forbidden_frameworks:
            assert forbidden not in req.lower(), f"Forbidden framework '{forbidden}' found in dependencies: {req}"


def test_tier4_simulated_isolated_package_installation_and_runtime(repo_root: Path, tmp_path: Path):
    """
    Scenario D.5: Simulated isolated package extraction and runtime execution:
    - Unpacks wheel into a clean temporary site-packages directory.
    - Spawns an isolated Python subprocess with PYTHONPATH set strictly to that directory.
    - Verifies mini_transformer can be imported, version matches 0.5.0, public API is accessible,
      and a forward pass through a GQA MiniTransformer executes cleanly without errors.
    """
    dist_dir = repo_root / "dist"
    wheels = sorted(dist_dir.glob("mini_transformer-0.5.0*.whl"))
    assert len(wheels) >= 1, f"No 0.5.0 wheel found in {dist_dir}"
    wheel_path = wheels[0]

    site_packages_dir = tmp_path / "isolated_site_packages"
    site_packages_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(wheel_path, "r") as zf:
        zf.extractall(str(site_packages_dir))

    # Python verification script
    verify_script = (
        "import sys, os\n"
        "import numpy as np\n"
        "import mini_transformer\n"
        "assert mini_transformer.__version__ in ('0.5.0', '0.6.0'), f'Version mismatch: {mini_transformer.__version__}'\n"
        "from mini_transformer import MiniTransformer, BPETokenizer, CrossEntropyLoss, quantize_weights\n"
        "model = MiniTransformer(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2, n_layers=1, max_seq_len=16)\n"
        "x = np.array([[1, 2, 3]], dtype=np.int64)\n"
        "out = model.forward(x)\n"
        "assert out.shape == (1, 3, 32), f'Shape mismatch: {out.shape}'\n"
        "print('ISOLATED_OK')\n"
    )

    clean_env = os.environ.copy()
    clean_env["PYTHONPATH"] = str(site_packages_dir)

    proc = subprocess.run(
        [sys.executable, "-c", verify_script],
        capture_output=True,
        text=True,
        env=clean_env,
        timeout=20.0,
    )

    assert proc.returncode == 0, (
        f"Isolated wheel runtime verification failed with code {proc.returncode}.\n"
        f"Stdout:\n{proc.stdout}\nStderr:\n{proc.stderr}"
    )
    assert "ISOLATED_OK" in proc.stdout
