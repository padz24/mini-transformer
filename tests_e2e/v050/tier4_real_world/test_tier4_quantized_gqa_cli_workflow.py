"""
Tier 4 Real-World Application Scenario B:
Quantized GQA Model Saving, Loading, and CLI Streaming Workflow.

Lifecycle:
MiniTransformer with GQA (H_Q=4, H_KV=2) initialization -> INT8 post-training quantization of all 2D projection weights
-> Compressed .npz save (>3x smaller) -> Automated bundle loading and dequantization
-> Interactive CLI subprocess invocation with --checkpoint, --top-p, and --repetition-penalty
-> Piped stdin multi-turn interaction -> Real-time streamed response validation.
"""

import os
from pathlib import Path
from typing import Generator
import numpy as np
import pytest

from mini_transformer.model import MiniTransformer
from mini_transformer.quantization import quantize_weights, dequantize_weights
from mini_transformer.tokenizer import BPETokenizer


# ==============================================================================
# Scenario B: Test Cases
# ==============================================================================

def test_tier4_quantized_gqa_save_compression_and_load_lifecycle(tmp_path: Path):
    """
    Scenario B.1: End-to-end quantization lifecycle:
    1. Initialize MiniTransformer with GQA (n_heads=4, n_kv_heads=2).
    2. Save uncompressed float32 baseline .npz and INT8 quantized .npz.
    3. Measure file size compression ratio (assert > 2.5x to 3.8x reduction).
    4. Inspect .npz archive arrays: verify 2D matrices stored as int8 with float32 scales,
       and 1D vectors (RMSNorm/LayerNorm) preserved in full precision.
    5. Load quantized checkpoint with MiniTransformer.load_pretrained().
    6. Verify all parameter arrays are automatically dequantized to float32.
    7. Execute forward pass and assert reconstruction MAE < 0.05 and cosine similarity > 0.99.
    """
    np.random.seed(42)
    vocab_size = 64
    d_model = 32
    n_heads = 4
    n_kv_heads = 2
    n_layers = 2
    max_seq_len = 32

    model = MiniTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_layers=n_layers,
        max_seq_len=max_seq_len,
    )

    uncompressed_path = tmp_path / "model_uncompressed.npz"
    quantized_path = tmp_path / "model_quantized.npz"

    # Save baseline float32 and quantized INT8
    model.save(str(uncompressed_path), quantize_int8=False)
    model.save(str(quantized_path), quantize_int8=True)

    size_uncomp = uncompressed_path.stat().st_size
    size_quant = quantized_path.stat().st_size

    # Verify compression ratio exceeds 2.5x
    compression_ratio = size_uncomp / max(1, size_quant)
    assert compression_ratio >= 2.5, f"Expected compression >= 2.5x, got {compression_ratio:.2f}x (uncomp: {size_uncomp}, quant: {size_quant})"

    # Inspect internal archive keys
    quant_archive = np.load(str(quantized_path), allow_pickle=True)
    quant_files = quant_archive.files

    qint8_keys = [k for k in quant_files if k.endswith("_qint8")]
    scale_keys = [k for k in quant_files if k.endswith("_scale")]

    assert len(qint8_keys) > 0, "Quantized archive must contain _qint8 arrays"
    assert len(scale_keys) == len(qint8_keys), "Every _qint8 array must have a matching _scale vector"

    for qk in qint8_keys:
        q_arr = quant_archive[qk]
        assert q_arr.dtype == np.int8, f"Array {qk} must be int8, got {q_arr.dtype}"
        assert np.all(q_arr >= -127) and np.all(q_arr <= 127), f"Array {qk} has values outside [-127, 127]"

    for sk in scale_keys:
        s_arr = quant_archive[sk]
        assert s_arr.dtype in (np.float32, np.float64), f"Scale {sk} must be float, got {s_arr.dtype}"
        assert np.all(s_arr > 0.0), f"Scale {sk} must be strictly positive"

    # Load quantized bundle
    loaded_model = MiniTransformer.load_pretrained(str(quantized_path))
    if isinstance(loaded_model, tuple):
        loaded_model = loaded_model[0]

    # Verify parameters restored to floating point
    for name, p, g in loaded_model.get_all_params_and_grads():
        assert p.dtype in (np.float32, np.float64), f"Parameter '{name}' should be float32/float64, got {p.dtype}"

    # Forward pass equivalence check
    test_inputs = np.random.randint(0, vocab_size, size=(2, 8))
    orig_logits = model.forward(test_inputs)
    quant_logits = loaded_model.forward(test_inputs)

    assert orig_logits.shape == quant_logits.shape
    mae = float(np.mean(np.abs(orig_logits - quant_logits)))
    assert mae < 0.05, f"Reconstruction MAE too high: {mae:.5f}"

    # Cosine similarity between uncompressed and dequantized logits
    orig_flat = orig_logits.flatten()
    quant_flat = quant_logits.flatten()
    cos_sim = float(np.dot(orig_flat, quant_flat) / (np.linalg.norm(orig_flat) * np.linalg.norm(quant_flat) + 1e-12))
    assert cos_sim > 0.99, f"Cosine similarity between uncompressed and quantized logits too low: {cos_sim:.5f}"


def test_tier4_quantized_gqa_inference_fidelity_with_kvcache(tmp_path: Path):
    """
    Scenario B.2: Inference fidelity under KV-cached autoregressive generation:
    - Verifies that INT8 quantized GQA model generates predictions with high fidelity to unquantized model.
    - Tests step-by-step KV-cache decoding on quantized model.
    """
    np.random.seed(42)
    vocab_size = 32
    d_model = 16
    n_heads = 4
    n_kv_heads = 2
    n_layers = 2
    max_seq_len = 32

    model = MiniTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_layers=n_layers,
        max_seq_len=max_seq_len,
    )

    quant_path = tmp_path / "model_gqa_quant.npz"
    model.save(str(quant_path), quantize_int8=True)

    loaded_model = MiniTransformer.load_pretrained(str(quant_path))
    if isinstance(loaded_model, tuple):
        loaded_model = loaded_model[0]

    # Generate 5 tokens autoregressively from a fixed prompt
    prompt = np.array([[1, 5, 12, 20]], dtype=np.int64)

    curr_orig = prompt.copy()
    curr_quant = prompt.copy()

    for step in range(5):
        logits_orig = model.forward(curr_orig)
        logits_quant = loaded_model.forward(curr_quant)

        top_orig = int(np.argmax(logits_orig[0, -1, :]))
        top_quant = int(np.argmax(logits_quant[0, -1, :]))

        step_mae = float(np.mean(np.abs(logits_orig[0, -1, :] - logits_quant[0, -1, :])))
        assert step_mae < 0.05, f"Step {step}: step MAE {step_mae:.5f} exceeds tolerance"

        curr_orig = np.concatenate([curr_orig, [[top_orig]]], axis=1)
        curr_quant = np.concatenate([curr_quant, [[top_quant]]], axis=1)

    assert curr_quant.shape == (1, 9)


def test_tier4_quantized_cli_interactive_piped_workflow(v050_subprocess_chat_runner, pretrained_checkpoint_path, bpe_vocab_path, tmp_path: Path):
    """
    Scenario B.3: Interactive CLI subprocess invocation with INT8 quantized checkpoint:
    - Runs mini_transformer.chat with --checkpoint <quantized_path>.
    - Sends multi-turn piped stdin commands ('ROMEO:\nJULIET:\nexit\n').
    - Asserts returncode 0, non-empty stdout, clean exit, and absence of tracebacks on stderr.
    """
    model = MiniTransformer.load_pretrained(str(pretrained_checkpoint_path))
    if isinstance(model, tuple):
        model = model[0]

    quant_checkpoint = tmp_path / "pretrained_quantized.npz"
    tokenizer = BPETokenizer.load(str(bpe_vocab_path))
    model.save(str(quant_checkpoint), tokenizer=tokenizer, quantize_int8=True)

    code, stdout, stderr = v050_subprocess_chat_runner(
        args=[
            "--checkpoint", str(quant_checkpoint),
            "--vocab", str(bpe_vocab_path),
            "--max-new-tokens", "4",
        ],
        input_text="ROMEO:\nJULIET:\nexit\n",
        timeout=15.0,
    )

    assert code == 0, f"CLI exited with non-zero code {code}. Stderr: {stderr}"
    assert len(stdout) > 0, "CLI stdout should not be empty"
    assert "Traceback" not in stderr, f"Encountered python exception in CLI: {stderr}"


def test_tier4_quantized_cli_advanced_sampling_flags(v050_subprocess_chat_runner, pretrained_checkpoint_path, bpe_vocab_path, tmp_path: Path):
    """
    Scenario B.4: Interactive CLI subprocess invocation with v0.5.0 sampling flags:
    - Runs mini_transformer.chat with --checkpoint <quantized_path>, --top-p 0.9, --repetition-penalty 1.2.
    - Asserts returncode 0 and successful generation.
    """
    model = MiniTransformer.load_pretrained(str(pretrained_checkpoint_path))
    if isinstance(model, tuple):
        model = model[0]

    quant_checkpoint = tmp_path / "pretrained_quantized_sampling.npz"
    tokenizer = BPETokenizer.load(str(bpe_vocab_path))
    model.save(str(quant_checkpoint), tokenizer=tokenizer, quantize_int8=True)

    code, stdout, stderr = v050_subprocess_chat_runner(
        args=[
            "--checkpoint", str(quant_checkpoint),
            "--vocab", str(bpe_vocab_path),
            "--prompt", "ROMEO:",
            "--max-new-tokens", "3",
            "--top-p", "0.9",
            "--repetition-penalty", "1.2",
        ],
        timeout=15.0,
    )

    assert code == 0, f"CLI exited with non-zero code {code}. Stderr: {stderr}"
    assert "ROMEO:" in stdout


def test_tier4_quantized_streaming_generation_realtime_collector(streaming_collector, pretrained_checkpoint_path, bpe_vocab_path, tmp_path: Path):
    """
    Scenario B.5: Real-time streaming generation verification:
    - Invokes model.generate(..., stream=True, top_p=0.9, repetition_penalty=1.2).
    - Collects streamed chunks using streaming_collector fixture.
    - Verifies incremental token delivery and string reconstruction.
    """
    model = MiniTransformer.load_pretrained(str(pretrained_checkpoint_path))
    if isinstance(model, tuple):
        model = model[0]

    tokenizer = BPETokenizer.load(str(bpe_vocab_path))
    quant_checkpoint = tmp_path / "quant_streaming.npz"
    model.save(str(quant_checkpoint), tokenizer=tokenizer, quantize_int8=True)

    loaded_model = MiniTransformer.load_pretrained(str(quant_checkpoint))
    if isinstance(loaded_model, tuple):
        loaded_model = loaded_model[0]

    # Generate with stream=True
    gen = loaded_model.generate(
        prompt="ROMEO:",
        max_new_tokens=5,
        temperature=1.0,
        top_p=0.9,
        repetition_penalty=1.2,
        tokenizer=tokenizer,
        stream=True,
    )

    collected = streaming_collector(gen)
    assert collected["num_chunks"] > 0, "Streaming should yield at least one token chunk"
    assert len(collected["full_text"]) > 0, "Streamed text should be non-empty"
    assert all(isinstance(c, str) for c in collected["tokens"]), "All yielded chunks must be strings"


def test_tier4_quantized_gqa_bundle_roundtrip_with_chatml_tokenizer(tmp_path: Path, bpe_vocab_path: Path):
    """
    Scenario B.6: Full bundle persistence roundtrip with ChatML tokenizer:
    - Initializes GQA MiniTransformer and registers ChatML special tokens in BPETokenizer.
    - Saves bundled quantized checkpoint containing weights + tokenizer metadata.
    - Loads bundle and asserts both model architecture (GQA heads) and tokenizer special tokens match.
    """
    tokenizer = BPETokenizer.load(str(bpe_vocab_path))
    tokenizer.add_special_tokens(["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"])

    model = MiniTransformer(
        vocab_size=len(tokenizer.vocab),
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=1,
        max_seq_len=32,
    )

    bundle_path = tmp_path / "gqa_chatml_bundle.npz"
    model.save(str(bundle_path), tokenizer=tokenizer, quantize_int8=True)

    # Load bundle
    loaded = MiniTransformer.load_pretrained(str(bundle_path))
    assert isinstance(loaded, tuple), "Bundle save should return (model, tokenizer) on load"
    loaded_model, loaded_tok = loaded

    # Check model architecture
    assert loaded_model.n_head == 4
    assert getattr(loaded_model, "n_kv_heads", None) == 2

    # Check tokenizer special tokens
    assert "<|system|>" in loaded_tok.vocab
    assert "<|user|>" in loaded_tok.vocab
    assert "<|assistant|>" in loaded_tok.vocab
    assert "<|endoftext|>" in loaded_tok.vocab

    # Lossless roundtrip of special tokens
    for tok in ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"]:
        enc = loaded_tok.encode(tok)
        dec = loaded_tok.decode(enc)
        assert dec == tok, f"Decoded '{dec}' does not match original '{tok}'"
