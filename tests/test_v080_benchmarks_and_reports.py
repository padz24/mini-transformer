"""
Verification suite for Milestone v0.8.0: Benchmark Datasets, Visualizations & Data Analysis Report.
Pure NumPy & standard library validation (zero PyTorch/JAX/TensorFlow dependencies).
"""

import csv
from pathlib import Path
from typing import Dict, List
from PIL import Image
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
FIGURES_DIR = REPO_ROOT / "reports" / "figures_v080"
REPORT_PATH = REPO_ROOT / "reports" / "DATA_ANALYSIS_V080_REPORT.md"

EXPECTED_CSVS: Dict[str, List[str]] = {
    "v080_speculative_decoding_benchmark.csv": [
        "draft_k",
        "temperature",
        "tokens_generated",
        "target_forward_passes",
        "draft_forward_passes",
        "acceptance_rate_pct",
        "tokens_per_target_pass",
        "decode_time_ms",
        "decode_throughput_tok_s",
        "speedup_factor",
    ],
    "v080_paged_attention_benchmark.csv": [
        "concurrent_requests",
        "cache_mode",
        "total_active_tokens",
        "allocated_memory_bytes",
        "allocated_memory_kb",
        "wasted_slots_tokens",
        "internal_fragmentation_pct",
        "memory_savings_pct",
        "prefix_cache_hit_rate",
        "step_latency_ms",
    ],
    "v080_dora_convergence_benchmark.csv": [
        "method",
        "step",
        "train_loss",
        "val_loss",
        "loss_gap_to_full_sft",
        "val_perplexity",
        "param_count_trainable",
        "trainable_param_ratio_pct",
        "step_time_ms",
    ],
    "v080_orpo_alignment_benchmark.csv": [
        "alignment_approach",
        "step",
        "stage",
        "total_wall_clock_ms",
        "sft_loss",
        "preference_loss",
        "mean_margin",
        "win_rate",
        "chosen_perplexity",
        "relative_compute_savings_pct",
    ],
    "v080_smoothquant_fp8_benchmark.csv": [
        "precision_mode",
        "bits",
        "weights_memory_bytes",
        "memory_reduction_pct",
        "mean_abs_error",
        "max_abs_error",
        "eval_perplexity",
        "gemm_latency_ms",
        "tokens_per_sec",
        "throughput_speedup",
    ],
}

EXPECTED_FIGURES = [
    "fig1_speculative_decoding_speedup.png",
    "fig2_paged_attention_memory_fragmentation.png",
    "fig3_dora_convergence_parity.png",
    "fig4_orpo_alignment_efficiency.png",
    "fig5_smoothquant_fp8_performance.png",
]

INVALID_CELL_TOKENS = {"", "nan", "null", "none", "n/a", "inf", "-inf"}


def _read_csv_rows(csv_path: Path):
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        headers = list(reader.fieldnames or [])
        rows = list(reader)
    return headers, rows


class TestV080ArtifactIntegrity:
    @pytest.mark.parametrize("csv_name,expected_cols", list(EXPECTED_CSVS.items()))
    def test_csv_exists_has_correct_schema_and_non_empty(self, csv_name: str, expected_cols: List[str]):
        csv_path = DATA_DIR / csv_name
        assert csv_path.exists(), f"Benchmark CSV missing: {csv_path}"
        assert csv_path.stat().st_size > 0, f"Benchmark CSV is empty: {csv_path}"

        headers, rows = _read_csv_rows(csv_path)
        assert len(rows) > 0, f"Benchmark CSV {csv_name} has 0 data rows"

        for col in expected_cols:
            assert col in headers, f"Missing expected column '{col}' in {csv_name}"

        for r_idx, row in enumerate(rows):
            for col in expected_cols:
                val = row.get(col, "").strip()
                assert (
                    val.lower() not in INVALID_CELL_TOKENS
                ), f"Row {r_idx} in {csv_name} contains invalid/null cell for '{col}': {val!r}"

    @pytest.mark.parametrize("fig_name", EXPECTED_FIGURES)
    def test_figure_exists_valid_dimensions(self, fig_name: str):
        fig_path = FIGURES_DIR / fig_name
        assert fig_path.exists(), f"Figure missing: {fig_path}"
        assert fig_path.stat().st_size > 1024, f"Figure too small / corrupt: {fig_path}"

        with Image.open(fig_path) as im:
            w, h = im.size
            assert w >= 600, f"Figure width unexpectedly small ({w}px): {fig_name}"
            assert h >= 300, f"Figure height unexpectedly small ({h}px): {fig_name}"

    def test_report_exists_and_contains_required_sections(self):
        assert REPORT_PATH.exists(), f"Report missing: {REPORT_PATH}"
        text = REPORT_PATH.read_text(encoding="utf-8")
        assert len(text) > 1000, "Report is suspiciously short"

        required_keywords = [
            "Mini-Transformer v0.8.0",
            "Executive Summary",
            "Dataset & Benchmark Overview",
            "Statistical Summary",
            "Speculative Decoding",
            "PagedAttention",
            "DoRA",
            "ORPO",
            "SmoothQuant",
        ]
        for kw in required_keywords:
            assert kw.lower() in text.lower(), f"Report missing required section/keyword '{kw}'"
