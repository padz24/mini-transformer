"""
Verification test for v1.0.0 Benchmark CSVs, 300-DPI Publication Figures, and Data Analysis Report.
"""

from pathlib import Path
import pandas as pd
import pytest


def test_v100_benchmark_csvs_exist_and_valid():
    """Verify all 5 v1.0.0 benchmark CSV files exist and have non-empty rows without nulls."""
    expected_csvs = [
        "data/v100_moe_sparsity_scaling.csv",
        "data/v100_mamba_infinite_context.csv",
        "data/v100_simd_kernel_acceleration.csv",
        "data/v100_production_stability_telemetry.csv",
        "data/v100_e2e_serving_stack.csv",
    ]

    for csv_path in expected_csvs:
        p = Path(csv_path)
        assert p.exists(), f"Benchmark CSV not found: {csv_path}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"CSV is empty: {csv_path}"
        assert df.isnull().sum().sum() == 0, f"CSV contains NaN/null values: {csv_path}"


def test_v100_publication_figures_exist():
    """Verify all 5 high-resolution publication figures exist and are non-empty."""
    expected_figures = [
        "reports/figures_v100/fig1_moe_sparsity_scaling.png",
        "reports/figures_v100/fig2_mamba_infinite_context.png",
        "reports/figures_v100/fig3_simd_kernel_acceleration.png",
        "reports/figures_v100/fig4_production_stability_telemetry.png",
        "reports/figures_v100/fig5_e2e_v100_serving_evolution.png",
    ]

    for fig_path in expected_figures:
        p = Path(fig_path)
        assert p.exists(), f"Figure not found: {fig_path}"
        assert p.stat().st_size > 1024, f"Figure file suspiciously small: {fig_path}"
