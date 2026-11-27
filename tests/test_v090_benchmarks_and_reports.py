"""
Verification test for v0.9.0 Benchmark CSVs, 300-DPI Publication Figures, and Data Analysis Report.
"""

from pathlib import Path
import pandas as pd
import pytest


def test_v090_benchmark_csvs_exist_and_valid():
    """Verify all 5 v0.9.0 benchmark CSV files exist and have non-empty rows without nulls."""
    expected_csvs = [
        "data/v090_bitnet_b158_quantization.csv",
        "data/v090_medusa_tree_speculative.csv",
        "data/v090_continuous_batching_scheduling.csv",
        "data/v090_dynamic_preemption_swapping.csv",
        "data/v090_e2e_serving_stack.csv",
    ]

    for csv_path in expected_csvs:
        p = Path(csv_path)
        assert p.exists(), f"Benchmark CSV not found: {csv_path}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"CSV is empty: {csv_path}"
        assert df.isnull().sum().sum() == 0, f"CSV contains NaN/null values: {csv_path}"


def test_v090_publication_figures_exist():
    """Verify all 5 high-resolution publication figures exist and are non-empty."""
    expected_figures = [
        "reports/figures_v090/fig1_bitnet_memory_throughput.png",
        "reports/figures_v090/fig2_medusa_tree_acceleration.png",
        "reports/figures_v090/fig3_continuous_batching_ttft.png",
        "reports/figures_v090/fig4_preemption_swapping_stability.png",
        "reports/figures_v090/fig5_e2e_v090_serving_scaling.png",
    ]

    for fig_path in expected_figures:
        p = Path(fig_path)
        assert p.exists(), f"Figure not found: {fig_path}"
        assert p.stat().st_size > 1024, f"Figure file suspiciously small: {fig_path}"


def test_v090_analysis_report_exists_and_complete():
    """Verify reports/DATA_ANALYSIS_V090_REPORT.md exists and covers all required sections."""
    report_path = Path("reports/DATA_ANALYSIS_V090_REPORT.md")
    assert report_path.exists(), "Analysis report not found"

    content = report_path.read_text(encoding="utf-8")
    assert "Ringkasan Eksekutif" in content or "Executive Summary" in content
    assert "BitNet b1.58" in content
    assert "Medusa" in content
    assert "Continuous In-Flight Batching" in content
    assert "Dynamic Preemption" in content
    assert "fig1_bitnet_memory_throughput.png" in content
    assert "fig2_medusa_tree_acceleration.png" in content
    assert "fig3_continuous_batching_ttft.png" in content
    assert "fig4_preemption_swapping_stability.png" in content
    assert "fig5_e2e_v090_serving_scaling.png" in content
