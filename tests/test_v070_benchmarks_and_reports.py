"""
Verification suite for Milestone 6: v0.7.0 Benchmark Pipeline, Visualizations & Report.
Pure NumPy & standard library validation (zero PyTorch/JAX/TensorFlow dependencies).
"""

import csv
import math
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import pytest
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
FIGURES_DIR = REPO_ROOT / "reports" / "figures_v070"
REPORT_PATH = REPO_ROOT / "reports" / "DATA_ANALYSIS_V070_REPORT.md"

EXPECTED_CSVS: Dict[str, List[str]] = {
    "v070_hybrid_attention_benchmark.csv": [
        "context_len",
        "window_size",
        "sink_tokens",
        "std_kv_cache_bytes",
        "hybrid_kv_cache_bytes",
        "kv_memory_savings_pct",
        "std_decode_ms_per_tok",
        "hybrid_decode_ms_per_tok",
        "decode_speedup_factor",
        "needle_retention_pct",
    ],
    "v070_quantization_benchmark.csv": [
        "model_mode",
        "bits",
        "group_size",
        "weights_memory_bytes",
        "weights_memory_kb",
        "memory_reduction_pct",
        "mean_abs_error",
        "max_abs_error",
        "eval_perplexity",
        "forward_ms_per_tok",
    ],
    "v070_safetensors_benchmark.csv": [
        "profile_name",
        "num_tensors",
        "raw_payload_mb",
        "safetensors_bytes",
        "v060_save_mb_s",
        "v070_save_mb_s",
        "standard_load_mb_s",
        "mmap_load_mb_s",
        "mmap_speedup_factor",
        "max_abs_diff",
    ],
    "v070_server_batching_benchmark.csv": [
        "stream_chunk_size",
        "concurrent_clients",
        "time_to_first_token_ms",
        "total_latency_ms",
        "tokens_per_sec",
        "sse_event_count",
        "speedup_vs_chunk1",
    ],
    "v070_simpo_regularization_benchmark.csv": [
        "method",
        "step",
        "train_loss",
        "val_loss",
        "mean_margin",
        "mean_reward_chosen",
        "mean_reward_rejected",
        "train_win_rate",
        "val_win_rate",
        "val_perplexity",
        "mean_response_length",
    ],
}

EXPECTED_FIGURES = [
    "fig1_hybrid_attention_scaling.png",
    "fig2_quantization_memory_perplexity.png",
    "fig3_safetensors_io_mmap.png",
    "fig4_server_batching_streaming.png",
    "fig5_simpo_regularization_dynamics.png",
]

INVALID_CELL_TOKENS = {"", "nan", "null", "none", "n/a", "inf", "-inf"}


def _read_csv_rows(csv_path: Path) -> tuple[List[str], List[Dict[str, str]]]:
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        headers = list(reader.fieldnames or [])
        rows = list(reader)
    return headers, rows


class TestV070ArtifactIntegrity:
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
            "Mini-Transformer v0.7.0",
            "Executive Summary",
            "Dataset & Benchmark Overview",
            "Statistical Summary",
            "Hybrid Attention",
            "Quantization",
            "SafeTensors",
            "Concurrent",
            "SimPO",
            "Production Engineering Recommendations",
            "Reproduction & Verification Attestation",
        ]
        for kw in required_keywords:
            assert kw.lower() in text.lower(), f"Report missing required section/keyword: '{kw}'"

        for fig_name in EXPECTED_FIGURES:
            assert fig_name in text, f"Report should embed/reference figure '{fig_name}'"
