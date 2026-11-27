"""
Tier 3: Cross-Feature Combinations E2E Test Suite for mini-transformer v0.5.0.

Validates pairwise and multi-feature interactions across subsystem boundaries:
- ChatML Tokenizer & SFT Loss Masking
- GQA Attention & Pre-allocated KVCache
- GQA Attention & RoPE Rotary Embeddings
- INT8 Quantization & GQA Model Persistence
- INT8 Quantization & BPETokenizer with ChatML
- Top-P Nucleus Sampling & Repetition Penalty
- Generator Streaming & Advanced Sampling
- Generator Streaming & GQA KVCache
- CLI Streaming & INT8 Quantized Checkpoint
- CLI Arguments & Advanced Sampling Flags
- SFT Loss Masking & GQA Backward Pass
- SFT Loss Masking & Modern Architecture (SwiGLU, RMSNorm, Weight Tying)
- Release Packaging & Empirical Benchmarking Integration
"""
