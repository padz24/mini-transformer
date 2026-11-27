"""
Verification suite for Milestone 5: v0.6.0 Benchmark Pipeline, Visualizations & Report.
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
FIGURES_DIR = REPO_ROOT / "reports" / "figures_v060"
REPORT_PATH = REPO_ROOT / "reports" / "DATA_ANALYSIS_V060_REPORT.md"

EXPECTED_CSVS: Dict[str, List[str]] = {
    "v060_lora_benchmark.csv": [
        "method",
        "rank",
        "step",
        "loss",
        "base_params",
        "trainable_params",
        "trainable_param_ratio",
        "param_reduction_pct",
        "adapter_disk_bytes",
        "step_time_ms",
    ],
    "v060_simpo_benchmark.csv": [
        "step",
        "simpo_loss",
        "mean_margin",
        "mean_reward_chosen",
        "mean_reward_rejected",
        "win_rate",
        "base_model_mb",
        "ref_model_overhead_mb",
        "dpo_equiv_ref_mb",
        "step_time_ms",
    ],
    "v060_swa_benchmark.csv": [
        "context_len",
        "window_size",
        "std_kv_cache_bytes",
        "swa_kv_cache_bytes",
        "kv_memory_savings_pct",
        "std_decode_ms_per_tok",
        "swa_decode_ms_per_tok",
        "decode_speedup_factor",
        "active_cached_tokens",
    ],
    "v060_server_benchmark.csv": [
        "max_tokens",
        "generated_tokens",
        "nonstream_total_ms",
        "stream_ttft_ms",
        "stream_total_ms",
        "stream_tokens_per_sec",
        "nonstream_tokens_per_sec",
        "ttft_reduction_pct",
    ],
    "v060_safetensors_benchmark.csv": [
        "profile_name",
        "num_tensors",
        "raw_payload_mb",
        "safetensors_bytes",
        "npz_bytes",
        "save_throughput_mb_s",
        "load_throughput_mb_s",
        "convert_throughput_mb_s",
        "max_abs_diff",
        "header_overhead_bytes",
    ],
}

EXPECTED_FIGURES = [
    "fig1_lora_efficiency.png",
    "fig2_simpo_alignment.png",
    "fig3_swa_memory_scaling.png",
    "fig4_server_streaming_latency.png",
    "fig5_safetensors_io_fidelity.png",
]

INVALID_CELL_TOKENS = {"", "nan", "null", "none", "n/a", "inf", "-inf"}


def _read_csv_rows(csv_path: Path) -> tuple[List[str], List[Dict[str, str]]]:
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        headers = list(reader.fieldnames or [])
        rows = list(reader)
    return headers, rows


class TestV060BenchmarkCSVs:
    """Validates existence, schema headers, data hygiene, and metric invariants for all 5 CSVs."""

    @pytest.mark.parametrize("filename,expected_cols", list(EXPECTED_CSVS.items()))
    def test_csv_exists_schema_and_no_nulls(self, filename: str, expected_cols: List[str]):
        csv_path = DATA_DIR / filename
        assert csv_path.exists(), f"Missing benchmark CSV: {csv_path}"
        assert csv_path.stat().st_size > 0, f"Empty benchmark CSV: {csv_path}"

        headers, rows = _read_csv_rows(csv_path)
        assert headers == expected_cols, f"{filename} schema mismatch: {headers} != {expected_cols}"
        assert len(rows) >= 4, f"{filename} expected >= 4 rows, got {len(rows)}"

        for idx, row in enumerate(rows):
            assert len(row) == len(expected_cols), f"{filename} row {idx} width mismatch"
            for col, val in row.items():
                assert val is not None, f"{filename} row {idx} col {col} is None"
                cleaned = val.strip().lower()
                assert cleaned not in INVALID_CELL_TOKENS, (
                    f"{filename} row {idx} col {col} has invalid token: {val!r}"
                )

    def test_lora_csv_numerical_invariants(self):
        _, rows = _read_csv_rows(DATA_DIR / "v060_lora_benchmark.csv")
        methods = {r["method"] for r in rows}
        assert {"full_finetune", "lora_r4", "lora_r8"}.issubset(methods)

        for r in rows:
            loss = float(r["loss"])
            ratio = float(r["trainable_param_ratio"])
            red_pct = float(r["param_reduction_pct"])
            disk_bytes = int(r["adapter_disk_bytes"])
            base_params = int(r["base_params"])
            train_params = int(r["trainable_params"])
            step_ms = float(r["step_time_ms"])

            assert math.isfinite(loss) and loss > 0.0
            assert 0.0 < ratio <= 1.0
            assert 0.0 <= red_pct < 100.0
            assert step_ms > 0.0

            if r["method"].startswith("lora_"):
                assert train_params < base_params
                assert red_pct > 80.0, f"Expected >80% param reduction, got {red_pct}"
                assert disk_bytes < 50 * 1024, f"Adapter {disk_bytes} B exceeds 50 KB"

    def test_simpo_csv_numerical_invariants(self):
        _, rows = _read_csv_rows(DATA_DIR / "v060_simpo_benchmark.csv")
        margins = []
        win_rates = []
        for r in rows:
            loss = float(r["simpo_loss"])
            margin = float(r["mean_margin"])
            win_rate = float(r["win_rate"])
            ref_mb = float(r["ref_model_overhead_mb"])
            dpo_mb = float(r["dpo_equiv_ref_mb"])
            base_mb = float(r["base_model_mb"])

            assert math.isfinite(loss) and loss > 0.0
            assert math.isfinite(margin)
            assert 0.0 <= win_rate <= 1.0
            assert ref_mb == 0.0, f"SimPO must have 0.0 MB ref overhead, got {ref_mb}"
            assert base_mb > 0.0 and dpo_mb == pytest.approx(base_mb, rel=1e-4)

            margins.append(margin)
            win_rates.append(win_rate)

        assert margins[-1] > margins[0], "SimPO mean margin should increase over training"
        assert win_rates[-1] >= win_rates[0], "SimPO win rate should not degrade"

    def test_swa_csv_numerical_invariants(self):
        _, rows = _read_csv_rows(DATA_DIR / "v060_swa_benchmark.csv")
        ctxs = [int(r["context_len"]) for r in rows]
        assert ctxs == [128, 256, 512, 1024]

        swa_bytes_list = [int(r["swa_kv_cache_bytes"]) for r in rows]
        assert len(set(swa_bytes_list)) == 1, "SWA RingBuffer memory must stay constant O(W)"
        assert swa_bytes_list[0] > 0

        for r in rows:
            t_len = int(r["context_len"])
            w_size = int(r["window_size"])
            std_b = int(r["std_kv_cache_bytes"])
            swa_b = int(r["swa_kv_cache_bytes"])
            sav = float(r["kv_memory_savings_pct"])
            std_ms = float(r["std_decode_ms_per_tok"])
            swa_ms = float(r["swa_decode_ms_per_tok"])
            speedup = float(r["decode_speedup_factor"])

            assert w_size == 128
            assert std_ms > 0.0 and swa_ms > 0.0 and speedup > 0.0
            assert 0.0 <= sav < 100.0
            if t_len == 128:
                assert swa_b == std_b and sav == pytest.approx(0.0, abs=0.1)
            else:
                assert swa_b < std_b
                expected_sav = (1.0 - w_size / t_len) * 100.0
                assert sav == pytest.approx(expected_sav, abs=0.2)

    def test_server_csv_numerical_invariants(self):
        _, rows = _read_csv_rows(DATA_DIR / "v060_server_benchmark.csv")
        max_toks = [int(r["max_tokens"]) for r in rows]
        assert max_toks == [8, 16, 32, 64]

        for r in rows:
            gen_tok = int(r["generated_tokens"])
            ns_ms = float(r["nonstream_total_ms"])
            ttft_ms = float(r["stream_ttft_ms"])
            st_ms = float(r["stream_total_ms"])
            st_tps = float(r["stream_tokens_per_sec"])
            ns_tps = float(r["nonstream_tokens_per_sec"])
            red_pct = float(r["ttft_reduction_pct"])

            assert gen_tok > 0
            assert ns_ms > 0.0 and ttft_ms > 0.0 and st_ms > 0.0
            assert ttft_ms < ns_ms, "SSE TTFT should be faster than waiting for full JSON response"
            assert st_tps > 0.0 and ns_tps > 0.0
            assert 0.0 < red_pct < 100.0

    def test_safetensors_csv_numerical_invariants(self):
        _, rows = _read_csv_rows(DATA_DIR / "v060_safetensors_benchmark.csv")
        for r in rows:
            assert int(r["num_tensors"]) > 0
            assert float(r["raw_payload_mb"]) > 0.0
            assert int(r["safetensors_bytes"]) > 0
            assert int(r["npz_bytes"]) > 0
            assert float(r["save_throughput_mb_s"]) > 0.0
            assert float(r["load_throughput_mb_s"]) > 0.0
            assert float(r["convert_throughput_mb_s"]) > 0.0
            assert float(r["max_abs_diff"]) == 0.0, "F32 SafeTensors roundtrip must be bit-exact"
            assert int(r["header_overhead_bytes"]) > 0


class TestV060VisualizationFigures:
    """Validates PNG headers, 300 DPI metadata, dimensions >= 1200x600, and aspect ratio."""

    @pytest.mark.parametrize("filename", EXPECTED_FIGURES)
    def test_figure_png_integrity_and_resolution(self, filename: str):
        fig_path = FIGURES_DIR / filename
        assert fig_path.exists(), f"Missing visualization figure: {fig_path}"
        assert fig_path.stat().st_size > 10_000, f"Figure too small: {fig_path}"

        raw_header = fig_path.read_bytes()[:24]
        assert raw_header[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic header in {filename}"
        width, height = struct.unpack(">II", raw_header[16:24])
        assert width >= 1200, f"{filename} width {width} < 1200 px"
        assert height >= 600, f"{filename} height {height} < 600 px"

        aspect = width / float(height)
        assert 1.2 <= aspect <= 3.0, f"{filename} aspect ratio {aspect:.2f} out of [1.2, 3.0]"

        with Image.open(fig_path) as im:
            assert im.size == (width, height)
            dpi = im.info.get("dpi")
            assert dpi is not None, f"{filename} missing DPI metadata"
            assert abs(dpi[0] - 300.0) <= 2.0 and abs(dpi[1] - 300.0) <= 2.0, (
                f"{filename} expected ~300 DPI, got {dpi}"
            )


class TestV060DataAnalysisReport:
    """Validates markdown report completeness, SKILL.md structure, tables, and references."""

    def test_report_structure_tables_and_links(self):
        assert REPORT_PATH.exists(), f"Missing report: {REPORT_PATH}"
        assert REPORT_PATH.stat().st_size > 3000, "Report content too short (<3000 bytes)"

        text = REPORT_PATH.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) >= 100, f"Report expected >= 100 lines, got {len(lines)}"

        lower = text.lower()
        required_sections = [
            "executive summary",
            "dataset",
            "statistical summary",
            "lora",
            "simpo",
            "sliding window attention",
            "http server",
            "safetensors",
            "recommendations",
        ]
        for sec in required_sections:
            assert sec in lower, f"Report missing required section/topic: {sec!r}"

        # Pure NumPy architecture statement
        assert "numpy" in lower
        assert "pytorch" in lower and "jax" in lower and "tensorflow" in lower

        # Explicit Statistical Summary metrics (Mean, Median, Std Dev, Min, Max)
        for stat_kw in ("mean", "median", "std dev", "min", "max"):
            assert stat_kw in lower, f"Missing statistical summary column: {stat_kw}"

        # Markdown tables
        table_seps = re.findall(r"^\|(?:\s*:?-+:?\s*\|)+$", text, flags=re.MULTILINE)
        assert len(table_seps) >= 5, f"Expected >= 5 markdown tables, found {len(table_seps)}"

        # Embedded figure references and CSV references
        for fig_name in EXPECTED_FIGURES:
            assert f"figures_v060/{fig_name}" in text, f"Report missing figure link: figures_v060/{fig_name}"
        for csv_name in EXPECTED_CSVS:
            assert csv_name in text, f"Report missing CSV reference: {csv_name}"


class TestV060BenchmarkScriptExecution:
    """Executes evaluate_and_benchmark_v060.py --quick in an isolated tmp_path."""

    def test_quick_mode_isolated_execution(self, tmp_path: Path):
        out_data = tmp_path / "data"
        out_figs = tmp_path / "figures_v060"
        out_report = tmp_path / "DATA_ANALYSIS_V060_REPORT.md"

        cmd = [
            sys.executable,
            str(REPO_ROOT / "evaluate_and_benchmark_v060.py"),
            "--quick",
            "--seed",
            "42",
            "--output-dir",
            str(out_data),
            "--figures-dir",
            str(out_figs),
            "--report-path",
            str(out_report),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
        elapsed = time.perf_counter() - t0

        assert proc.returncode == 0, f"Script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert elapsed < 15.0, f"--quick mode took {elapsed:.2f}s (expected < 15s)"

        for csv_name in EXPECTED_CSVS:
            p = out_data / csv_name
            assert p.exists() and p.stat().st_size > 0, f"Missing tmp CSV: {p}"

        for fig_name in EXPECTED_FIGURES:
            p = out_figs / fig_name
            assert p.exists() and p.stat().st_size > 10_000, f"Missing tmp PNG: {p}"
            assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        assert out_report.exists() and out_report.stat().st_size > 3000
        # Verify temporary internal workspace was cleaned up
        assert not (out_data / "_bench_tmp_v060").exists()
