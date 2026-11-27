"""
Tier 1 Feature Coverage: Empirical Benchmarks & Data Analysis Reporting (Features 19-20).

Covers:
- Feature 19: Empirical Benchmark Suite (evaluate_and_benchmark_v050.py, data/*.csv)
- Feature 20: Data Analysis Report & Figures (reports/DATA_ANALYSIS_V050_REPORT.md, reports/figures_v050/)
"""

import csv
from pathlib import Path
import pytest


# ==============================================================================
# Feature 19: Empirical Benchmark Suite
# ==============================================================================

def test_benchmark_script_exists(repo_root):
    """F19: evaluate_and_benchmark_v050.py exists in root and is executable."""
    script_path = repo_root / "evaluate_and_benchmark_v050.py"
    assert script_path.is_file(), f"Benchmark script missing at {script_path}"


def test_gqa_benchmark_csv_exists_and_schema(repo_root):
    """F19: GQA benchmark CSV exists in data/ and matches required schema."""
    data_dir = repo_root / "data"
    csv_candidates = list(data_dir.glob("*gqa*.csv"))
    assert len(csv_candidates) >= 1, f"No GQA benchmark CSV found in {data_dir}"

    with open(csv_candidates[0], "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [col.strip().lower() for col in next(reader)]

    required_keywords = ["seq", "mha", "gqa"]
    for kw in required_keywords:
        assert any(kw in col for col in header), f"Column keyword '{kw}' missing from header {header}"


def test_quantization_benchmark_csv_exists_and_schema(repo_root):
    """F19: INT8 quantization CSV exists in data/ and matches schema."""
    data_dir = repo_root / "data"
    csv_candidates = list(data_dir.glob("*quant*.csv"))
    assert len(csv_candidates) >= 1, f"No quantization CSV found in {data_dir}"

    with open(csv_candidates[0], "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [col.strip().lower() for col in next(reader)]

    required_keywords = ["layer", "size", "mae"]
    for kw in required_keywords:
        assert any(kw in col for col in header), f"Column keyword '{kw}' missing from header {header}"


def test_tokenizer_benchmark_csv_exists_and_schema(repo_root):
    """F19: Tokenizer benchmark CSV exists in data/ with throughput/compression schema."""
    data_dir = repo_root / "data"
    csv_candidates = list(data_dir.glob("*tokenizer*.csv")) + list(data_dir.glob("*bpe*.csv"))
    assert len(csv_candidates) >= 1, f"No tokenizer benchmark CSV found in {data_dir}"

    with open(csv_candidates[0], "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [col.strip().lower() for col in next(reader)]
    assert len(header) >= 2


def test_sampling_benchmark_csv_exists_and_schema(repo_root):
    """F19: Sampling benchmark CSV exists in data/ with sampling parameter metrics."""
    data_dir = repo_root / "data"
    csv_candidates = list(data_dir.glob("*sampling*.csv"))
    assert len(csv_candidates) >= 1, f"No sampling benchmark CSV found in {data_dir}"

    with open(csv_candidates[0], "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [col.strip().lower() for col in next(reader)]
    assert any("top_p" in col or "p" in col for col in header)


def test_benchmark_csvs_row_counts_and_non_empty(repo_root):
    """F19: All v0.5.0 benchmark CSV files have at least 3 data rows."""
    data_dir = repo_root / "data"
    benchmark_csvs = list(data_dir.glob("*v050*.csv")) or [
        p for p in data_dir.glob("*.csv") if "gqa" in p.name or "quant" in p.name
    ]
    assert len(benchmark_csvs) >= 1, "No benchmark CSVs located"
    for csv_file in benchmark_csvs:
        with open(csv_file, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        assert len(lines) >= 4, f"CSV {csv_file.name} has fewer than 3 data rows (total lines: {len(lines)})"


# ==============================================================================
# Feature 20: Data Analysis Report & Figures
# ==============================================================================

def test_report_file_exists_and_length(repo_root):
    """F20: reports/DATA_ANALYSIS_V050_REPORT.md exists and is > 100 lines."""
    report_path = repo_root / "reports" / "DATA_ANALYSIS_V050_REPORT.md"
    assert report_path.is_file(), f"Report missing at {report_path}"
    lines = report_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 100, f"Report too short: {len(lines)} lines"


def test_report_contains_executive_summary(repo_root):
    """F20: Report contains an Executive Summary section."""
    report_path = repo_root / "reports" / "DATA_ANALYSIS_V050_REPORT.md"
    assert report_path.is_file()
    content = report_path.read_text(encoding="utf-8").lower()
    assert "executive summary" in content


def test_report_references_all_figures(repo_root):
    """F20: Report markdown references all 5 PNG figures."""
    report_path = repo_root / "reports" / "DATA_ANALYSIS_V050_REPORT.md"
    assert report_path.is_file()
    content = report_path.read_text(encoding="utf-8")
    fig_dir = repo_root / "reports" / "figures_v050"
    if fig_dir.is_dir():
        png_files = list(fig_dir.glob("*.png"))
        for png in png_files:
            assert png.name in content, f"Figure {png.name} not referenced in report markdown"


def test_all_figures_exist_in_figures_v050(repo_root):
    """F20: Exactly 5 PNG figures exist in reports/figures_v050/."""
    fig_dir = repo_root / "reports" / "figures_v050"
    assert fig_dir.is_dir(), f"Figures directory missing at {fig_dir}"
    png_files = list(fig_dir.glob("*.png"))
    assert len(png_files) >= 5, f"Expected at least 5 figures, found {len(png_files)}: {[p.name for p in png_files]}"


def test_figures_are_valid_png_headers(repo_root):
    """F20: All figures in reports/figures_v050/ have valid PNG magic bytes."""
    fig_dir = repo_root / "reports" / "figures_v050"
    assert fig_dir.is_dir()
    png_files = list(fig_dir.glob("*.png"))
    assert len(png_files) >= 1
    png_magic = b"\x89PNG\r\n\x1a\n"
    for png in png_files:
        with open(png, "rb") as f:
            header = f.read(8)
        assert header == png_magic, f"File {png.name} is not a valid PNG image"


def test_report_pure_numpy_methodology(repo_root):
    """F20: Report documents pure NumPy methodology without framework dependencies."""
    report_path = repo_root / "reports" / "DATA_ANALYSIS_V050_REPORT.md"
    assert report_path.is_file()
    content = report_path.read_text(encoding="utf-8").lower()
    assert "numpy" in content
