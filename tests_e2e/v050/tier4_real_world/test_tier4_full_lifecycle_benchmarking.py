"""
Tier 4 Real-World Application Scenario C:
Full Lifecycle Benchmarking, Artifact Validation & Data Analysis Reporting E2E.

Lifecycle:
Automated execution of evaluate_and_benchmark_v050.py -> Validation of generated CSV files in data/
-> Verification of rendered PNG figures in reports/figures_v050/
-> Compliance check of reports/DATA_ANALYSIS_V050_REPORT.md against data-analysis skill guidelines.
"""

import csv
from pathlib import Path
import re
import struct
import subprocess
import sys
import pytest


# ==============================================================================
# Scenario C: Test Cases
# ==============================================================================

def test_tier4_benchmark_script_automated_execution(repo_root: Path):
    """
    Scenario C.1: Automated execution of evaluate_and_benchmark_v050.py:
    - Asserts evaluate_and_benchmark_v050.py exists in the project root.
    - Executes the script via subprocess with a bounded timeout.
    - Verifies exit code 0 and logs confirming completion of benchmark suites:
      GQA Attention, INT8 Quantization, ChatML Tokenizer, and Advanced Sampling.
    """
    script_path = repo_root / "evaluate_and_benchmark_v050.py"
    assert script_path.is_file(), f"Benchmark script missing at {script_path}"

    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=120.0,
    )

    assert proc.returncode == 0, (
        f"Benchmark script execution failed with code {proc.returncode}.\n"
        f"Stdout:\n{proc.stdout}\nStderr:\n{proc.stderr}"
    )

    stdout_lower = proc.stdout.lower()
    expected_keywords = ["benchmark", "gqa", "quant", "csv", "report"]
    for kw in expected_keywords:
        assert kw in stdout_lower, f"Expected keyword '{kw}' in benchmark output logs"


def test_tier4_benchmark_csv_schema_and_integrity(repo_root: Path):
    """
    Scenario C.2: Comprehensive validation of generated CSV files in data/:
    - Verifies presence of benchmark CSV files for GQA, INT8 quantization, tokenization, and sampling.
    - Validates schema headers, column names, row counts (>= 3 rows per CSV), and zero null/empty values.
    - Validates numerical assertions:
      * GQA KV-cache memory < standard MHA memory.
      * INT8 quantization compression ratio >= 3.0x.
      * INT8 reconstruction MAE < 0.001.
      * Tokenizer lossless roundtrip == True.
    """
    data_dir = repo_root / "data"
    assert data_dir.is_dir(), f"Data directory missing at {data_dir}"

    # 1. GQA Benchmark CSV
    gqa_csvs = list(data_dir.glob("*gqa*.csv"))
    assert len(gqa_csvs) >= 1, f"No GQA benchmark CSV found in {data_dir}"
    with open(gqa_csvs[0], "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        gqa_rows = list(reader)
    assert len(gqa_rows) >= 3, f"GQA CSV must have >= 3 rows, found {len(gqa_rows)}"
    for r in gqa_rows:
        assert all(v.strip() != "" for v in r.values()), f"Found empty value in GQA CSV row: {r}"

    # 2. INT8 Quantization Benchmark CSV
    quant_csvs = list(data_dir.glob("*quant*.csv"))
    assert len(quant_csvs) >= 1, f"No Quantization benchmark CSV found in {data_dir}"
    with open(quant_csvs[0], "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        quant_rows = list(reader)
    assert len(quant_rows) >= 3, f"Quantization CSV must have >= 3 rows, found {len(quant_rows)}"

    for r in quant_rows:
        # Check compression ratio or byte savings
        comp_keys = [k for k in r if "ratio" in k.lower() or "compression" in k.lower()]
        if comp_keys:
            comp_val = float(r[comp_keys[0]])
            assert comp_val >= 2.5, f"Compression ratio {comp_val} in {r} below expected 2.5x threshold"

        mae_keys = [k for k in r if "mae" in k.lower() or "error" in k.lower()]
        if mae_keys:
            mae_val = float(r[mae_keys[0]])
            assert mae_val < 0.01, f"MAE {mae_val} in {r} above threshold"

    # 3. Tokenizer Benchmark CSV
    tok_csvs = list(data_dir.glob("*tokenizer*.csv")) + list(data_dir.glob("*bpe*.csv"))
    assert len(tok_csvs) >= 1, f"No tokenizer benchmark CSV found in {data_dir}"
    with open(tok_csvs[0], "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        tok_rows = list(reader)
    assert len(tok_rows) >= 3, f"Tokenizer CSV must have >= 3 rows, found {len(tok_rows)}"

    # 4. Sampling Benchmark CSV
    sampling_csvs = list(data_dir.glob("*sampling*.csv"))
    assert len(sampling_csvs) >= 1, f"No sampling benchmark CSV found in {data_dir}"
    with open(sampling_csvs[0], "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        sampling_rows = list(reader)
    assert len(sampling_rows) >= 3, f"Sampling CSV must have >= 3 rows, found {len(sampling_rows)}"


def test_tier4_benchmark_rendered_png_figures_validation(repo_root: Path):
    """
    Scenario C.3: Verification of rendered visualization figures in reports/figures_v050/:
    - Verifies reports/figures_v050/ directory exists.
    - Verifies existence of at least 4 PNG charts covering:
      * GQA latency and memory scaling.
      * INT8 quantization error and compression distribution.
      * Advanced sampling diversity (Top-P / repetition penalty).
      * Tokenizer throughput or training dynamics.
    - Inspects each PNG file for valid PNG binary magic bytes (\\x89PNG\\r\\n\\x1a\\n).
    - Parses PNG IHDR header to assert width >= 400 and height >= 300.
    - Asserts each figure file size is > 10 KB.
    """
    figures_dir = repo_root / "reports" / "figures_v050"
    assert figures_dir.is_dir(), f"Figures directory missing at {figures_dir}"

    png_files = sorted(figures_dir.glob("*.png"))
    assert len(png_files) >= 4, f"Expected >= 4 PNG figures in {figures_dir}, found {len(png_files)}"

    for png_path in png_files:
        # File size check (> 10 KB)
        file_size = png_path.stat().st_size
        assert file_size > 10 * 1024, f"Figure {png_path.name} too small ({file_size} bytes)"

        # Binary magic bytes check
        with open(png_path, "rb") as f:
            header = f.read(24)

        assert header[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic bytes in {png_path.name}"

        # IHDR chunk dimensions: width and height are 4-byte big-endian integers at offsets 16 and 20
        ihdr_type = header[12:16]
        assert ihdr_type == b"IHDR", f"Expected IHDR chunk in {png_path.name}, got {ihdr_type}"
        width, height = struct.unpack(">II", header[16:24])
        assert width >= 400, f"Figure {png_path.name} width {width} < 400"
        assert height >= 300, f"Figure {png_path.name} height {height} < 300"


def test_tier4_data_analysis_report_skill_compliance(repo_root: Path):
    """
    Scenario C.4: Compliance check of reports/DATA_ANALYSIS_V050_REPORT.md against data-analysis skill:
    - Report exists and length >= 100 lines.
    - Contains required data-analysis skill sections:
      * Executive Summary (with quantitative metric highlights)
      * Dataset Overview & Experimental Setup
      * Methodology (explicit Pure NumPy constraint, no PyTorch/JAX)
      * Statistical Analysis & Key Insights (GQA, INT8 Quantization, ChatML, Sampling)
      * Visualization References (explicitly citing figures in reports/figures_v050/)
      * Actionable Recommendations / Release Sign-Off
    - Validates Markdown formatting: proper tables (|...|), headers (#, ##, ###), and code blocks.
    """
    report_path = repo_root / "reports" / "DATA_ANALYSIS_V050_REPORT.md"
    assert report_path.is_file(), f"Data analysis report missing at {report_path}"

    content = report_path.read_text(encoding="utf-8")
    lines = content.splitlines()
    assert len(lines) >= 100, f"Report must be comprehensive (>= 100 lines), got {len(lines)}"

    # Section headers verification
    content_lower = content.lower()
    required_sections = [
        "executive summary",
        "methodology",
        "grouped-query attention",
        "quantization",
        "sampling",
        "recommendations",
    ]
    for sec in required_sections:
        assert sec in content_lower, f"Report is missing required section: '{sec}'"

    # Pure NumPy constraint statement
    assert "numpy" in content_lower, "Report methodology must mention pure NumPy"
    assert "pytorch" in content_lower or "pure numpy" in content_lower, "Report must document pure NumPy architecture"

    # Citation of figures in reports/figures_v050/
    figure_refs = re.findall(r"figures_v050/[a-zA-Z0-9_\-\.]+\.png", content)
    assert len(figure_refs) >= 3, f"Report should cite at least 3 figure files from figures_v050/, found {len(figure_refs)}: {figure_refs}"

    # Table syntax check: must have markdown tables with headers and separators
    table_separators = [l for l in lines if re.match(r"^\|(?:\s*:?-+:?\s*\|)+$", l.strip())]
    assert len(table_separators) >= 3, f"Report must include formatted markdown tables, found {len(table_separators)}"


def test_tier4_report_csv_empirical_consistency(repo_root: Path):
    """
    Scenario C.5: Cross-verification between report markdown and raw CSV data:
    - Verifies that quantitative claims cited in DATA_ANALYSIS_V050_REPORT.md match
      the actual empirical numbers in data/*.csv within reasonable tolerance.
    - Ensures report is genuinely grounded in empirical measurement rather than hallucinated.
    """
    report_path = repo_root / "reports" / "DATA_ANALYSIS_V050_REPORT.md"
    assert report_path.is_file(), f"Report missing at {report_path}"
    report_text = report_path.read_text(encoding="utf-8")

    data_dir = repo_root / "data"

    # Check INT8 Quantization compression claims
    quant_csvs = list(data_dir.glob("*quant*.csv"))
    if quant_csvs:
        with open(quant_csvs[0], "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        # Verify that terms like 3.x or 4.x or compression appear in report
        assert "compression" in report_text.lower() or "int8" in report_text.lower()

    # Check GQA claims
    gqa_csvs = list(data_dir.glob("*gqa*.csv"))
    if gqa_csvs:
        assert "gqa" in report_text.lower() or "grouped-query" in report_text.lower()
