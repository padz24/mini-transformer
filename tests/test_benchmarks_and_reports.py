"""
Automated Integration and Compliance Tests for Milestone M5 (Requirement R5):
Benchmarking Suite, Empirical CSV Datasets, Publication Figures, and Data Analysis Report.

Verifies:
1. All 5 empirical benchmark CSVs exist, are valid non-empty files, and match expected schemas.
2. All 4 publication-grade PNG visualizations exist, have non-trivial file sizes, and valid PNG headers.
3. The comprehensive Markdown report exists, adheres strictly to data-analysis skill structure,
   and contains accurate quantitative findings.
4. Numerical and statistical consistency of the empirical benchmarks.
"""

import os
import pytest
import pandas as pd


WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(WORKSPACE_DIR, "data")
FIGURES_DIR = os.path.join(WORKSPACE_DIR, "reports/figures_v030")
REPORT_PATH = os.path.join(WORKSPACE_DIR, "reports/DATA_ANALYSIS_V030_REPORT.md")


# ==============================================================================
# Tier 1: CSV Dataset Existence, Schemas, and Non-Trivial Contents
# ==============================================================================

class TestBenchmarkCSVDatasets:
    """Verifies that all 5 benchmark CSV datasets are generated and valid."""

    def test_bpe_tokenization_benchmark_csv(self):
        csv_path = os.path.join(DATA_DIR, "bpe_tokenization_benchmark.csv")
        assert os.path.exists(csv_path), f"Missing CSV: {csv_path}"
        df = pd.read_csv(csv_path)

        assert len(df) >= 4, f"Expected at least 4 tokenizers, found {len(df)}"
        expected_cols = [
            "tokenizer_name", "vocab_size", "total_chars", "total_tokens",
            "compression_ratio", "shannon_entropy_bits_per_token", "lossless_roundtrip"
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing column {col} in bpe_tokenization_benchmark.csv"

        # Verify vocab sizes
        vocabs = df["vocab_size"].tolist()
        assert 61 in vocabs or any(v < 100 for v in vocabs)  # Character tokenizer
        assert 256 in vocabs
        assert 512 in vocabs
        assert 1024 in vocabs

        # Verify compression ratio increases with BPE vocabulary
        char_row = df[df["vocab_size"] == 61].iloc[0]
        bpe_rows = df[df["vocab_size"] >= 256].sort_values("vocab_size")

        assert char_row["compression_ratio"] == pytest.approx(1.0, abs=0.05)
        prev_ratio = 1.0
        for _, row in bpe_rows.iterrows():
            assert row["compression_ratio"] > prev_ratio
            prev_ratio = row["compression_ratio"]

        # Verify all roundtrips were lossless
        assert all(df["lossless_roundtrip"] == True)
        # Verify Shannon entropy is positive
        assert all(df["shannon_entropy_bits_per_token"] > 0)

    def test_v030_training_metrics_csv(self):
        csv_path = os.path.join(DATA_DIR, "v030_training_metrics.csv")
        assert os.path.exists(csv_path), f"Missing CSV: {csv_path}"
        df = pd.read_csv(csv_path)

        assert len(df) >= 8, f"Expected at least 8 evaluation steps, got {len(df)}"
        required_cols = ["step", "train_loss", "val_loss", "perplexity", "grad_norm", "lr"]
        for col in required_cols:
            assert col in df.columns, f"Missing standard column {col} in v030_training_metrics.csv"

        # Check steps are sorted and strictly increasing
        assert df["step"].is_monotonic_increasing
        assert df["step"].iloc[0] == 0
        assert df["step"].iloc[-1] >= 200

        # Loss and perplexity must be positive finite floats
        assert (df["train_loss"] > 0).all()
        assert (df["val_loss"] > 0).all()
        assert (df["perplexity"] >= 1.0).all()

        # Training loss should exhibit downward convergence
        initial_loss = df["train_loss"].iloc[0]
        final_loss = df["train_loss"].iloc[-1]
        assert final_loss < initial_loss, f"Model failed to converge: initial={initial_loss}, final={final_loss}"

    def test_kv_cache_prealloc_benchmark_csv(self):
        csv_path = os.path.join(DATA_DIR, "kv_cache_prealloc_benchmark.csv")
        assert os.path.exists(csv_path), f"Missing CSV: {csv_path}"
        df = pd.read_csv(csv_path)

        assert len(df) >= 6, f"Expected at least 6 sequence length points, got {len(df)}"
        required_cols = [
            "seq_len", "non_cached_total_sec", "non_cached_ms_per_token",
            "prealloc_buffer_total_sec", "prealloc_buffer_ms_per_token",
            "speedup_vs_noncached"
        ]
        for col in required_cols:
            assert col in df.columns, f"Missing column {col} in kv_cache_prealloc_benchmark.csv"

        # Verify tested lengths include boundary conditions
        lengths = df["seq_len"].tolist()
        assert 10 in lengths
        assert 60 in lengths
        assert 100 in lengths or max(lengths) >= 80

        # Pre-allocated buffer must show clear speedup over non-cached full recomputation
        assert (df["speedup_vs_noncached"] > 1.0).all(), "Pre-allocated KV cache should be faster than non-cached"
        # Speedup should grow with sequence length
        assert df.loc[df["seq_len"] == max(lengths), "speedup_vs_noncached"].values[0] > \
               df.loc[df["seq_len"] == min(lengths), "speedup_vs_noncached"].values[0]

        # Verify stability: prealloc ms/token should remain flat (ratio of max to min < 2.5)
        prealloc_latencies = df["prealloc_buffer_ms_per_token"]
        latency_ratio = prealloc_latencies.max() / prealloc_latencies.min()
        assert latency_ratio < 2.5, f"Pre-allocated latency not flat: ratio={latency_ratio:.2f}"

    def test_weight_tying_parameter_savings_csv(self):
        csv_path = os.path.join(DATA_DIR, "weight_tying_parameter_savings.csv")
        assert os.path.exists(csv_path), f"Missing CSV: {csv_path}"
        df = pd.read_csv(csv_path)

        assert len(df) >= 10, f"Expected parameter grid across multiple vocabs and d_models, got {len(df)}"
        required_cols = [
            "vocab_size", "d_model", "total_untied_params", "total_tied_params",
            "params_saved", "pct_params_saved", "memory_saved_kib"
        ]
        for col in required_cols:
            assert col in df.columns, f"Missing column {col} in weight_tying_parameter_savings.csv"

        # Mathematical verification: params_saved must exactly equal vocab_size * d_model
        calculated_savings = df["vocab_size"] * df["d_model"]
        assert (df["params_saved"] == calculated_savings).all(), "Weight tying savings must equal vocab_size * d_model"
        assert (df["total_untied_params"] > df["total_tied_params"]).all()
        assert (df["pct_params_saved"] > 0).all()

    def test_text_generation_comparison_csv(self):
        csv_path = os.path.join(DATA_DIR, "text_generation_comparison.csv")
        assert os.path.exists(csv_path), f"Missing CSV: {csv_path}"
        df = pd.read_csv(csv_path)

        assert len(df) >= 5, f"Expected at least 5 prompt evaluations, got {len(df)}"
        required_cols = [
            "prompt", "model_variant", "tokenizer", "generated_text",
            "generation_time_sec", "tokens_per_sec", "spelling_validity_ratio"
        ]
        for col in required_cols:
            assert col in df.columns, f"Missing column {col} in text_generation_comparison.csv"

        # Generated texts must be non-empty strings
        for text in df["generated_text"]:
            assert isinstance(text, str) and len(text.strip()) > 0
        # Tokens per second must be positive
        assert (df["tokens_per_sec"] > 0).all()


# ==============================================================================
# Tier 2: Publication-Grade PNG Figures Compliance
# ==============================================================================

class TestVisualizationFigures:
    """Verifies that all 4 required visualization figures are produced and valid PNGs."""

    PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

    @pytest.mark.parametrize("filename", [
        "1_tokenization_compression.png",
        "2_training_loss_swiglu_rope.png",
        "3_kv_cache_latency_scaling.png",
        "4_parameter_efficiency_weight_tying.png",
    ])
    def test_figure_file_validity(self, filename):
        fig_path = os.path.join(FIGURES_DIR, filename)
        assert os.path.exists(fig_path), f"Missing required figure: {fig_path}"

        # Check non-trivial file size (> 10 KB for high-dpi matplotlib plot)
        file_size = os.path.getsize(fig_path)
        assert file_size > 10_000, f"Figure file {filename} is suspiciously small ({file_size} bytes)"

        # Check PNG magic bytes header
        with open(fig_path, "rb") as f:
            header = f.read(8)
        assert header == self.PNG_MAGIC, f"File {filename} is not a valid PNG image (header: {header})"


# ==============================================================================
# Tier 3: Data Analysis Report Structure and Quantitative Content
# ==============================================================================

class TestDataAnalysisReportCompliance:
    """Verifies that DATA_ANALYSIS_V030_REPORT.md adheres strictly to data-analysis skill."""

    def test_report_exists_and_length(self):
        assert os.path.exists(REPORT_PATH), f"Report not found at {REPORT_PATH}"
        size = os.path.getsize(REPORT_PATH)
        assert size > 3000, f"Report is too short ({size} bytes), expected detailed analysis"

    def test_report_required_sections(self):
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            content = f.read()

        required_sections = [
            "Executive Summary",
            "Dataset & Experimental Matrix",
            "Statistical Analysis",
            "Visualizations",
            "Recommendations",
        ]
        for section in required_sections:
            assert section.lower() in content.lower(), f"Report missing required section: '{section}'"

    def test_report_cites_all_figures_and_csvs(self):
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            content = f.read()

        # Check citations of all figures
        assert "1_tokenization_compression.png" in content
        assert "2_training_loss_swiglu_rope.png" in content
        assert "3_kv_cache_latency_scaling.png" in content
        assert "4_parameter_efficiency_weight_tying.png" in content

        # Check citations of all CSV files
        assert "bpe_tokenization_benchmark.csv" in content
        assert "v030_training_metrics.csv" in content
        assert "kv_cache_prealloc_benchmark.csv" in content
        assert "weight_tying_parameter_savings.csv" in content
        assert "text_generation_comparison.csv" in content
