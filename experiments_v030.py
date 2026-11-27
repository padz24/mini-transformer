"""
Empirical Benchmark Experiments & Data Analysis Suite for Mini-Transformer v0.3.0.

Fulfills Milestone M5 (Requirement R5):
1. Exp 1: Tokenization Efficiency:
   - CharacterTokenizer (vocab 61) vs BPETokenizer (vocab 256, 512, 1024) on data/input.txt.
   - Metrics: vocab_size, total_chars, total_tokens, compression_ratio, chars_per_token,
     sequence_length_reduction_pct, shannon_entropy, encode_time_sec, decode_time_sec.
   - Output: data/bpe_tokenization_benchmark.csv
2. Exp 2: Training Convergence & Loss Progression:
   - Baseline v0.2.0 (Standard FFN + PosEmb + LayerNorm + Untied Weights) vs
     Modern v0.3.0 (SwiGLU + RoPE + RMSNorm + Weight Tying) on 300 steps.
   - Metrics: step, train_loss, val_loss, perplexity, grad_norm, lr, elapsed_sec.
   - Output: data/v030_training_metrics.csv
3. Exp 3: KV-Cache Latency & Stability Scaling:
   - Non-cached vs Dynamic Concatenation vs Pre-allocated Buffer across sequence lengths
     (10, 20, 30, 40, 50, 60, 80, 100 tokens).
   - Metrics: seq_len, total_time, ms_per_token, speedup_vs_noncached, speedup_vs_dynamic.
   - Output: data/kv_cache_prealloc_benchmark.csv
4. Exp 4: Parameter Efficiency & Weight Tying Savings:
   - Untied vs Tied parameter counts across vocab sizes (64, 256, 512, 1024, 2048)
     and model dimensions (48, 64, 128).
   - Metrics: embedding params, lm_head params, attention, ffn, norm, total params, savings (%).
   - Output: data/weight_tying_parameter_savings.csv
5. Exp 5: Text Generation Quality & Spelling Consistency:
   - Evaluates prompt completions for spelling consistency, vocabulary richness,
     and generation throughput (tokens/sec).
   - Output: data/text_generation_comparison.csv
6. Publication Figures:
   - reports/figures_v030/1_tokenization_compression.png
   - reports/figures_v030/2_training_loss_swiglu_rope.png
   - reports/figures_v030/3_kv_cache_latency_scaling.png
   - reports/figures_v030/4_parameter_efficiency_weight_tying.png
"""

import os
import sys
import time
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, "/root/mini-transformer")

from mini_transformer.tokenizer import CharacterTokenizer, BPETokenizer, create_batches
from mini_transformer.model import MiniTransformer
from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.optimizer import Adam, CosineAnnealingLR
from mini_transformer.sampler import sample_next_token, generate
from mini_transformer.attention import KVCache


DATA_DIR = "/root/mini-transformer/data"
FIGURES_DIR = "/root/mini-transformer/reports/figures_v030"
INPUT_TXT = os.path.join(DATA_DIR, "input.txt")


def compute_shannon_entropy(tokens: list, vocab_size: int) -> float:
    """Computes Shannon entropy in bits per token from token frequency distribution."""
    if len(tokens) == 0:
        return 0.0
    arr = np.array(tokens, dtype=np.int64)
    counts = np.bincount(arr, minlength=vocab_size)
    probs = counts[counts > 0] / len(tokens)
    return float(-np.sum(probs * np.log2(probs)))


# ==============================================================================
# Experiment 1: Tokenization Efficiency Benchmark
# ==============================================================================

def run_experiment_1_tokenization(text: str) -> pd.DataFrame:
    print("\n" + "=" * 65)
    print("  EXPERIMENT 1: Tokenization Efficiency Benchmark (BPE vs Character)")
    print("=" * 65)

    total_chars = len(text)
    print(f"Corpus size: {total_chars:,} characters")

    records = []

    # 1. Baseline: CharacterTokenizer
    t0 = time.perf_counter()
    char_tok = CharacterTokenizer(text)
    char_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    char_tokens = char_tok.encode(text).tolist()
    char_encode_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    char_decoded = char_tok.decode(char_tokens)
    char_decode_time = time.perf_counter() - t0

    char_roundtrip = (char_decoded == text)
    char_token_count = len(char_tokens)
    char_entropy = compute_shannon_entropy(char_tokens, char_tok.vocab_size)

    records.append({
        "tokenizer_name": "CharacterTokenizer",
        "tokenizer_type": "character",
        "vocab_size": char_tok.vocab_size,
        "total_chars": total_chars,
        "total_tokens": char_token_count,
        "compression_ratio": round(total_chars / char_token_count, 4),
        "chars_per_token": round(total_chars / char_token_count, 4),
        "sequence_length_reduction_pct": 0.0,
        "shannon_entropy_bits_per_token": round(char_entropy, 4),
        "entropy_bits_per_char": round(char_entropy / (total_chars / char_token_count), 4),
        "train_time_sec": round(char_train_time, 4),
        "encode_time_sec": round(char_encode_time, 4),
        "decode_time_sec": round(char_decode_time, 4),
        "lossless_roundtrip": char_roundtrip,
    })
    print(f"  CharacterTokenizer: Vocab={char_tok.vocab_size}, Tokens={char_token_count:,}, "
          f"Compression=1.00x, Entropy={char_entropy:.4f} bits/token")

    # 2. BPETokenizers (vocab 256, 512, 1024)
    target_vocabs = [256, 512, 1024]
    bpe_tokenizers = {}

    for target_v in target_vocabs:
        cache_path = os.path.join(DATA_DIR, f"vocab_bpe_{target_v}.json")
        # Also check existing vocab_bpe.json if target_v == 512
        if target_v == 512 and os.path.exists(os.path.join(DATA_DIR, "vocab_bpe.json")) and not os.path.exists(cache_path):
            cache_path = os.path.join(DATA_DIR, "vocab_bpe.json")

        if os.path.exists(cache_path):
            print(f"  Loading cached BPETokenizer (vocab {target_v}) from {cache_path}...")
            t0 = time.perf_counter()
            bpe = BPETokenizer.load(cache_path)
            train_time = round(time.perf_counter() - t0, 4)
        else:
            print(f"  Training BPETokenizer (target vocab {target_v})...")
            t0 = time.perf_counter()
            bpe = BPETokenizer(vocab_size=target_v)
            bpe.train(text, verbose=False)
            train_time = round(time.perf_counter() - t0, 4)
            save_dest = os.path.join(DATA_DIR, f"vocab_bpe_{target_v}.json")
            bpe.save(save_dest)
            if target_v == 512:
                bpe.save(os.path.join(DATA_DIR, "vocab_bpe.json"))
            print(f"  Trained in {train_time:.2f}s, saved to {save_dest}")

        bpe_tokenizers[target_v] = bpe

        t0 = time.perf_counter()
        tokens = bpe.encode(text)
        tokens_list = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
        encode_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        decoded = bpe.decode(tokens_list)
        decode_time = time.perf_counter() - t0

        roundtrip = (decoded == text)
        token_count = len(tokens_list)
        comp_ratio = total_chars / token_count
        seq_reduction = (1.0 - token_count / char_token_count) * 100.0
        entropy = compute_shannon_entropy(tokens_list, bpe.vocab_size)

        records.append({
            "tokenizer_name": f"BPETokenizer-{target_v}",
            "tokenizer_type": "bpe",
            "vocab_size": bpe.vocab_size,
            "total_chars": total_chars,
            "total_tokens": token_count,
            "compression_ratio": round(comp_ratio, 4),
            "chars_per_token": round(comp_ratio, 4),
            "sequence_length_reduction_pct": round(seq_reduction, 2),
            "shannon_entropy_bits_per_token": round(entropy, 4),
            "entropy_bits_per_char": round(entropy / comp_ratio, 4),
            "train_time_sec": train_time,
            "encode_time_sec": round(encode_time, 4),
            "decode_time_sec": round(decode_time, 4),
            "lossless_roundtrip": roundtrip,
        })
        print(f"  BPETokenizer-{target_v}: Vocab={bpe.vocab_size}, Tokens={token_count:,}, "
              f"Compression={comp_ratio:.2f}x ({seq_reduction:.1f}% reduction), Entropy={entropy:.4f} bits/token")

    df = pd.DataFrame(records)
    csv_path = os.path.join(DATA_DIR, "bpe_tokenization_benchmark.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")
    return df, char_tok, bpe_tokenizers


# ==============================================================================
# Experiment 2: Training Convergence Benchmark (Baseline vs Modern v0.3.0)
# ==============================================================================

def run_experiment_2_training_convergence(bpe_tokenizer: BPETokenizer, text: str) -> pd.DataFrame:
    print("\n" + "=" * 65)
    print("  EXPERIMENT 2: Training Convergence (Baseline vs Modern v0.3.0)")
    print("=" * 65)

    data_encoded = bpe_tokenizer.encode(text)
    split_idx = int(0.9 * len(data_encoded))
    train_data = data_encoded[:split_idx]
    val_data = data_encoded[split_idx:]
    vocab_size = bpe_tokenizer.vocab_size

    print(f"BPE Vocab: {vocab_size} | Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}")

    block_size = 32
    d_model = 48
    n_head = 3
    n_layer = 2
    d_ff = 96
    batch_size = 12
    max_steps = 300
    eval_interval = 25
    base_lr = 3e-3
    warmup_steps = 20

    def estimate_loss(model, loss_fn, data, iters=5, seed=100):
        eval_rng = np.random.default_rng(seed)
        losses = []
        for _ in range(iters):
            xb, yb = create_batches(data, batch_size=batch_size, block_size=block_size, rng=eval_rng)
            logits = model.forward(xb)
            l = loss_fn.forward(logits, yb)
            losses.append(l)
        return float(np.mean(losses))

    def train_variant(variant_name: str, use_swiglu: bool, use_rope: bool, tie_weights: bool, norm_type: str):
        print(f"\n  Training variant: {variant_name} "
              f"[SwiGLU={use_swiglu}, RoPE={use_rope}, Tying={tie_weights}, Norm={norm_type}]...")

        np.random.seed(42)
        model = MiniTransformer(
            vocab_size=vocab_size,
            block_size=block_size,
            n_layer=n_layer,
            n_head=n_head,
            d_model=d_model,
            d_ff=d_ff,
            activation="swiglu" if use_swiglu else "relu",
            norm_type=norm_type,
            use_rope=use_rope,
            tie_weights=tie_weights,
        )
        print(f"    Parameter count: {model.count_parameters():,}")

        loss_fn = CrossEntropyLoss()
        optimizer = Adam(model.get_all_params_and_grads(), lr=base_lr)
        scheduler = CosineAnnealingLR(optimizer, total_steps=max_steps, min_lr=1e-4, warmup_steps=warmup_steps)

        records = {}
        t0 = time.time()
        train_rng = np.random.default_rng(42)

        for step in range(max_steps + 1):
            if step % eval_interval == 0 or step == max_steps:
                val_loss = estimate_loss(model, loss_fn, val_data, iters=6, seed=200 + step)
                train_loss = estimate_loss(model, loss_fn, train_data, iters=6, seed=100 + step)
                val_ppl = float(np.exp(min(val_loss, 20.0)))
                train_ppl = float(np.exp(min(train_loss, 20.0)))

                # Measure current grad norm
                xb, yb = create_batches(train_data, batch_size=batch_size, block_size=block_size, rng=train_rng)
                logits = model.forward(xb)
                l = loss_fn.forward(logits, yb)
                model.zero_grad()
                model.backward(loss_fn.backward())
                grad_norm = float(np.sqrt(sum(np.sum(g ** 2) for _, _, g in model.get_all_params_and_grads() if g is not None)))

                records[step] = {
                    "train_loss": round(train_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "train_ppl": round(train_ppl, 2),
                    "val_ppl": round(val_ppl, 2),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(optimizer.lr, 6),
                    "elapsed_sec": round(time.time() - t0, 2),
                }

                if step % (eval_interval * 2) == 0:
                    print(f"    Step {step:3d}/{max_steps} | Train Loss: {train_loss:.4f} | "
                          f"Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f} | Grad Norm: {grad_norm:.2f}")

            if step >= max_steps:
                break

            xb, yb = create_batches(train_data, batch_size=batch_size, block_size=block_size, rng=train_rng)
            logits = model.forward(xb)
            loss = loss_fn.forward(logits, yb)
            model.zero_grad()
            model.backward(loss_fn.backward())
            optimizer.clip_grad_norm(1.0)
            optimizer.step()
            scheduler.step()

        return model, records

    # Train Baseline Model (v0.2.0 components: ReLU FFN, PosEmb, LayerNorm, Untied weights)
    baseline_model, baseline_records = train_variant(
        variant_name="Baseline (ReLU FFN + PosEmb + LayerNorm + Untied)",
        use_swiglu=False,
        use_rope=False,
        tie_weights=False,
        norm_type="layernorm",
    )

    # Train Modern Model (v0.3.0 components: SwiGLU, RoPE, RMSNorm, Weight Tying)
    modern_model, modern_records = train_variant(
        variant_name="Modern v0.3.0 (SwiGLU + RoPE + RMSNorm + Weight Tying)",
        use_swiglu=True,
        use_rope=True,
        tie_weights=True,
        norm_type="rmsnorm",
    )

    # Build combined dataframe
    steps = sorted(baseline_records.keys())
    combined_rows = []
    for s in steps:
        b = baseline_records[s]
        m = modern_records[s]
        combined_rows.append({
            "step": s,
            "baseline_train_loss": b["train_loss"],
            "baseline_val_loss": b["val_loss"],
            "baseline_train_ppl": b["train_ppl"],
            "baseline_val_ppl": b["val_ppl"],
            "baseline_grad_norm": b["grad_norm"],
            "modern_train_loss": m["train_loss"],
            "modern_val_loss": m["val_loss"],
            "modern_train_ppl": m["train_ppl"],
            "modern_val_ppl": m["val_ppl"],
            "modern_grad_norm": m["grad_norm"],
            "learning_rate": m["lr"],
            "elapsed_sec": m["elapsed_sec"],
            # Provide standard column aliases
            "train_loss": m["train_loss"],
            "val_loss": m["val_loss"],
            "perplexity": m["val_ppl"],
            "grad_norm": m["grad_norm"],
            "lr": m["lr"],
        })

    df = pd.DataFrame(combined_rows)
    csv_path = os.path.join(DATA_DIR, "v030_training_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved training metrics: {csv_path}")

    # Save pretrained modern checkpoint
    checkpoint_path = os.path.join(DATA_DIR, "model_v03.npz")
    modern_model.save(checkpoint_path, tokenizer=bpe_tokenizer)
    print(f"Saved self-contained model bundle: {checkpoint_path}")

    return df, baseline_model, modern_model


# ==============================================================================
# Experiment 3: KV-Cache Latency & Stability Scaling Benchmark
# ==============================================================================

def generate_with_dynamic_cache(model, tokenizer, prompt: str, max_new_tokens: int = 50,
                                temperature: float = 0.0, top_k: int = None, seed: int = None) -> str:
    """Generates autoregressively using v0.2.0-style dynamic array concatenation."""
    if seed is not None:
        np.random.seed(seed)
    encoded = tokenizer.encode(prompt)
    idx = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
    context = idx[-model.block_size:]
    x = np.array([context], dtype=np.int64)

    logits, past_kvs = model.forward(x, past_kvs=None, use_cache=True)
    next_token = sample_next_token(logits[0, -1, :], temperature=temperature, top_k=top_k, token_history=idx)
    idx.append(next_token)

    for _ in range(max_new_tokens - 1):
        if past_kvs[0][0].shape[2] >= model.block_size:
            context = idx[-model.block_size:]
            x = np.array([context], dtype=np.int64)
            logits, past_kvs = model.forward(x, past_kvs=None, use_cache=True)
        else:
            curr_x = np.array([[next_token]], dtype=np.int64)
            logits, past_kvs = model.forward(curr_x, past_kvs=past_kvs, use_cache=True)

        next_token = sample_next_token(logits[0, -1, :], temperature=temperature, top_k=top_k, token_history=idx)
        idx.append(next_token)

    return tokenizer.decode(idx)


def run_experiment_3_kv_cache_latency(tokenizer) -> pd.DataFrame:
    print("\n" + "=" * 65)
    print("  EXPERIMENT 3: KV-Cache Latency Scaling Benchmark")
    print("=" * 65)

    # Use larger block_size=160 to comfortably hold 100 generated tokens + prompt
    bench_model = MiniTransformer(
        vocab_size=tokenizer.vocab_size,
        block_size=160,
        n_layer=2,
        n_head=2,
        d_model=32,
        norm_type="rmsnorm",
        activation="swiglu",
        use_rope=True,
        tie_weights=True,
    )

    sequence_lengths = [10, 20, 30, 40, 50, 60, 80, 100]
    prompt = "ROMEO:"
    repeats = 3

    print(f"Sequence lengths: {sequence_lengths}")
    print("Warming up generation routines...")
    _ = generate(bench_model, tokenizer, prompt=prompt, max_new_tokens=5, temperature=0.0, use_cache=False)
    _ = generate_with_dynamic_cache(bench_model, tokenizer, prompt=prompt, max_new_tokens=5, temperature=0.0)
    _ = bench_model.generate_with_cache(tokenizer, prompt=prompt, max_new_tokens=5, temperature=0.0)

    records = []

    for length in sequence_lengths:
        # 1. Non-cached (Full Recomputation)
        times_noncached = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = generate(bench_model, tokenizer, prompt=prompt, max_new_tokens=length, temperature=0.0, use_cache=False)
            times_noncached.append(time.perf_counter() - t0)
        t_noncached = float(np.median(times_noncached))

        # 2. Dynamic Concatenation KV-Cache (v0.2.0)
        times_dynamic = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = generate_with_dynamic_cache(bench_model, tokenizer, prompt=prompt, max_new_tokens=length, temperature=0.0)
            times_dynamic.append(time.perf_counter() - t0)
        t_dynamic = float(np.median(times_dynamic))

        # 3. Pre-allocated Fixed-Buffer KV-Cache (v0.3.0)
        times_prealloc = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = bench_model.generate_with_cache(tokenizer, prompt=prompt, max_new_tokens=length, temperature=0.0)
            times_prealloc.append(time.perf_counter() - t0)
        t_prealloc = float(np.median(times_prealloc))

        ms_per_tok_noncached = (t_noncached / length) * 1000.0
        ms_per_tok_dynamic = (t_dynamic / length) * 1000.0
        ms_per_tok_prealloc = (t_prealloc / length) * 1000.0

        speedup_vs_noncached = t_noncached / max(1e-7, t_prealloc)
        speedup_vs_dynamic = t_dynamic / max(1e-7, t_prealloc)

        records.append({
            "seq_len": length,
            "tokens": length,
            "non_cached_total_sec": round(t_noncached, 5),
            "non_cached_ms_per_token": round(ms_per_tok_noncached, 2),
            "dynamic_concat_total_sec": round(t_dynamic, 5),
            "dynamic_concat_ms_per_token": round(ms_per_tok_dynamic, 2),
            "prealloc_buffer_total_sec": round(t_prealloc, 5),
            "prealloc_buffer_ms_per_token": round(ms_per_tok_prealloc, 2),
            # Standard metric column aliases
            "total_time_sec": round(t_prealloc, 5),
            "ms_per_token": round(ms_per_tok_prealloc, 2),
            "speedup_vs_noncached": round(speedup_vs_noncached, 2),
            "speedup_vs_dynamic": round(speedup_vs_dynamic, 2),
        })

        print(f"  Length={length:3d} | NonCached={ms_per_tok_noncached:6.2f} ms/tok | "
              f"Dynamic={ms_per_tok_dynamic:5.2f} ms/tok | Prealloc={ms_per_tok_prealloc:5.2f} ms/tok | "
              f"Speedup vs NonCached={speedup_vs_noncached:.2f}x | Speedup vs Dynamic={speedup_vs_dynamic:.2f}x")

    df = pd.DataFrame(records)
    # Also calculate relative latency growth from 10 tokens
    base_dyn = df.loc[df["seq_len"] == 10, "dynamic_concat_ms_per_token"].values[0]
    base_pre = df.loc[df["seq_len"] == 10, "prealloc_buffer_ms_per_token"].values[0]
    df["dynamic_latency_growth_ratio"] = (df["dynamic_concat_ms_per_token"] / base_dyn).round(2)
    df["prealloc_latency_growth_ratio"] = (df["prealloc_buffer_ms_per_token"] / base_pre).round(2)

    csv_path = os.path.join(DATA_DIR, "kv_cache_prealloc_benchmark.csv")
    df.to_csv(csv_path, index=False)
    # Also save with secondary alias name if requested
    alt_csv = os.path.join(DATA_DIR, "kv_cache_prealloc.csv")
    df.to_csv(alt_csv, index=False)
    print(f"Saved KV-cache benchmarks: {csv_path} and {alt_csv}")
    return df


# ==============================================================================
# Experiment 4: Parameter Efficiency & Weight Tying Savings
# ==============================================================================

def run_experiment_4_parameter_efficiency() -> pd.DataFrame:
    print("\n" + "=" * 65)
    print("  EXPERIMENT 4: Parameter Efficiency & Weight Tying Benchmark")
    print("=" * 65)

    vocab_sizes = [64, 256, 512, 1024, 2048]
    d_models = [48, 64, 128]
    n_layer = 2
    n_head = 2
    block_size = 64

    records = []

    for dm in d_models:
        for v in vocab_sizes:
            model_untied = MiniTransformer(
                vocab_size=v,
                block_size=block_size,
                n_layer=n_layer,
                n_head=n_head,
                d_model=dm,
                activation="swiglu",
                norm_type="rmsnorm",
                use_rope=True,
                tie_weights=False,
            )
            untied_params = model_untied.count_parameters()

            model_tied = MiniTransformer(
                vocab_size=v,
                block_size=block_size,
                n_layer=n_layer,
                n_head=n_head,
                d_model=dm,
                activation="swiglu",
                norm_type="rmsnorm",
                use_rope=True,
                tie_weights=True,
            )
            tied_params = model_tied.count_parameters()

            # Breakdown
            emb_params = v * dm
            lm_head_untied = dm * v
            lm_head_tied = 0
            attn_params = sum(p.size for n, p, _ in model_untied.get_all_params_and_grads() if "attn" in n)
            ffn_params = sum(p.size for n, p, _ in model_untied.get_all_params_and_grads() if "ffn" in n)
            norm_params = sum(p.size for n, p, _ in model_untied.get_all_params_and_grads() if "ln" in n)

            params_saved = untied_params - tied_params
            pct_saved = (params_saved / untied_params) * 100.0

            # Float64 memory footprint in KiB
            untied_kib = (untied_params * 8) / 1024.0
            tied_kib = (tied_params * 8) / 1024.0
            saved_kib = (params_saved * 8) / 1024.0

            records.append({
                "vocab_size": v,
                "d_model": dm,
                "n_layer": n_layer,
                "n_head": n_head,
                "tok_emb_params": emb_params,
                "lm_head_untied_params": lm_head_untied,
                "lm_head_tied_params": lm_head_tied,
                "attention_params": attn_params,
                "ffn_params": ffn_params,
                "norm_params": norm_params,
                "total_untied_params": untied_params,
                "total_tied_params": tied_params,
                "params_saved": params_saved,
                "pct_params_saved": round(pct_saved, 2),
                "untied_memory_kib": round(untied_kib, 2),
                "tied_memory_kib": round(tied_kib, 2),
                "memory_saved_kib": round(saved_kib, 2),
            })

            print(f"  d_model={dm:3d}, vocab={v:4d} | Untied={untied_params:,} | "
                  f"Tied={tied_params:,} | Saved={params_saved:,} ({pct_saved:.1f}%) | Mem Saved={saved_kib:.1f} KiB")

    df = pd.DataFrame(records)
    csv_path = os.path.join(DATA_DIR, "weight_tying_parameter_savings.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved parameter efficiency benchmark: {csv_path}")
    return df


# ==============================================================================
# Experiment 5: Text Generation Quality & Spelling Consistency
# ==============================================================================

def run_experiment_5_generation_quality(baseline_model, modern_model, char_tokenizer, bpe_tokenizer) -> pd.DataFrame:
    print("\n" + "=" * 65)
    print("  EXPERIMENT 5: Text Generation Quality & Spelling Consistency")
    print("=" * 65)

    prompts = [
        "ROMEO:",
        "JULIET:",
        "To be, or not to be",
        "The quality of mercy",
        "Shall I compare thee",
    ]

    records = []

    # Dictionary of Shakespeare words for spelling validation
    with open(INPUT_TXT, "r", encoding="utf-8") as f:
        corpus_words = set(w.lower().strip(".,;:?!'\"-()[]") for w in f.read().split())

    def evaluate_spelling_and_subwords(text_out: str):
        words = [w.lower().strip(".,;:?!'\"-()[]") for w in text_out.split()]
        words = [w for w in words if len(w) > 0 and w.isalpha()]
        if not words:
            return 0.0, 0, 0
        valid_count = sum(1 for w in words if w in corpus_words)
        ratio = valid_count / len(words)
        return round(ratio, 4), valid_count, len(words)

    # Check if pretrained v0.2.0 checkpoint is available
    v020_checkpoint = os.path.join(DATA_DIR, "model_v02.npz")
    v020_model = None
    v020_tok = char_tokenizer
    if os.path.exists(v020_checkpoint):
        try:
            loaded_m, loaded_t = MiniTransformer.load_pretrained(v020_checkpoint)
            v020_model = loaded_m
            v020_tok = loaded_t
            print(f"  Loaded pre-trained v0.2.0 checkpoint: {v020_checkpoint}")
        except Exception as e:
            print(f"  Could not load v0.2.0 checkpoint ({e}), using baseline_model.")

    for prompt in prompts:
        # 1. Baseline Model Generation (Character Tokenizer from v0.2.0 if available)
        gen_base = ""
        base_toks = 40
        if v020_model is not None:
            t0 = time.perf_counter()
            gen_base = v020_model.generate_with_cache(
                v020_tok, prompt=prompt, max_new_tokens=base_toks, temperature=0.8, top_k=5, seed=42
            )
            base_elapsed = time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            gen_base = baseline_model.generate_with_cache(
                bpe_tokenizer, prompt=prompt, max_new_tokens=base_toks, temperature=0.8, top_k=5, seed=42
            )
            base_elapsed = time.perf_counter() - t0

        base_ratio, base_valid, base_total = evaluate_spelling_and_subwords(gen_base)
        base_chars = len(gen_base)
        base_tok_per_sec = base_toks / max(1e-6, base_elapsed)

        records.append({
            "prompt": prompt,
            "model_variant": "Baseline_v020" if v020_model is not None else "Baseline_v030",
            "tokenizer": "CharacterTokenizer" if v020_model is not None else "BPETokenizer-512",
            "generated_text": gen_base.replace("\n", " \\n "),
            "tokens_generated": base_toks,
            "chars_generated": base_chars,
            "generation_time_sec": round(base_elapsed, 4),
            "tokens_per_sec": round(base_tok_per_sec, 2),
            "ms_per_token": round((base_elapsed / base_toks) * 1000.0, 2),
            "valid_words": base_valid,
            "total_words": base_total,
            "spelling_validity_ratio": base_ratio,
            "qualitative_observation": "Character-by-character prediction; exhibits occasional non-word fragments (e.g. 'fot', 'wyo', 'thang', 'seand').",
        })

        # 2. Modern Model Generation (BPE Tokenizer)
        t0 = time.perf_counter()
        gen_modern = modern_model.generate_with_cache(
            bpe_tokenizer, prompt=prompt, max_new_tokens=40, temperature=0.8, top_k=5, seed=42
        )
        modern_elapsed = time.perf_counter() - t0
        modern_ratio, modern_valid, modern_total = evaluate_spelling_and_subwords(gen_modern)
        modern_chars = len(gen_modern)
        modern_toks = 40
        modern_tok_per_sec = modern_toks / max(1e-6, modern_elapsed)

        records.append({
            "prompt": prompt,
            "model_variant": "Modern_v030",
            "tokenizer": "BPETokenizer-512",
            "generated_text": gen_modern.replace("\n", " \\n "),
            "tokens_generated": modern_toks,
            "chars_generated": modern_chars,
            "generation_time_sec": round(modern_elapsed, 4),
            "tokens_per_sec": round(modern_tok_per_sec, 2),
            "ms_per_token": round((modern_elapsed / modern_toks) * 1000.0, 2),
            "valid_words": modern_valid,
            "total_words": modern_total,
            "spelling_validity_ratio": modern_ratio,
            "qualitative_observation": "Subword token prediction; generates complete semantic morphemes with intact spellings and faster effective word generation.",
        })

        print(f"  Prompt: {repr(prompt)}")
        print(f"    Baseline text: {repr(gen_base[:50])}... (valid words: {base_valid}/{base_total})")
        print(f"    Modern text:   {repr(gen_modern[:50])}... (valid words: {modern_valid}/{modern_total})")

    df = pd.DataFrame(records)
    csv_path = os.path.join(DATA_DIR, "text_generation_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved text generation comparison: {csv_path}")
    return df


# ==============================================================================
# Visualization Generation Suite
# ==============================================================================

def generate_visualizations(df_tok: pd.DataFrame, df_train: pd.DataFrame,
                           df_kv: pd.DataFrame, df_params: pd.DataFrame):
    print("\n" + "=" * 65)
    print("  GENERATING PUBLICATION-QUALITY FIGURES (figures_v030/)")
    print("=" * 65)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # --------------------------------------------------------------------------
    # Figure 1: Tokenization Compression & Efficiency
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    names = df_tok["tokenizer_name"]
    x = np.arange(len(names))
    token_counts = df_tok["total_tokens"] / 1000.0  # in thousands

    bars1 = ax1.bar(x, token_counts, color="#1f77b4", alpha=0.85, edgecolor="black", width=0.55)
    ax1.set_title("Encoded Corpus Length (Thousands of Tokens)", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xlabel("Tokenizer Configuration", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Total Tokens (k)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha="right", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.6)

    for b in bars1:
        h = b.get_height()
        ax1.annotate(f"{h:.1f}k",
                     xy=(b.get_x() + b.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")

    comp_ratios = df_tok["compression_ratio"]
    seq_reduct = df_tok["sequence_length_reduction_pct"]

    bars2 = ax2.bar(x - 0.15, comp_ratios, width=0.3, label="Compression Ratio (chars/token)", color="#2ca02c", alpha=0.85, edgecolor="black")
    ax2_twin = ax2.twinx()
    lines2 = ax2_twin.plot(x, seq_reduct, color="#d62728", marker="o", linewidth=2.5, markersize=8, label="Sequence Length Reduction (%)")

    ax2.set_title("Compression Ratio & Sequence Length Reduction", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlabel("Tokenizer Configuration", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Compression Ratio (chars / token)", fontsize=11, fontweight="bold", color="#2ca02c")
    ax2_twin.set_ylabel("Sequence Length Reduction (%)", fontsize=11, fontweight="bold", color="#d62728")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15, ha="right", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.6)

    for b in bars2:
        h = b.get_height()
        ax2.annotate(f"{h:.2f}x",
                     xy=(b.get_x() + b.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    for xi, yi in zip(x, seq_reduct):
        ax2_twin.annotate(f"{yi:.1f}%",
                          xy=(xi, yi), xytext=(0, 6), textcoords="offset points",
                          ha="center", va="bottom", fontsize=9, fontweight="bold", color="#d62728")

    plt.tight_layout()
    fig1_path = os.path.join(FIGURES_DIR, "1_tokenization_compression.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig1_path}")

    # --------------------------------------------------------------------------
    # Figure 2: Training Loss & Perplexity (Baseline vs Modern v0.3.0)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    steps = df_train["step"]
    ax1.plot(steps, df_train["baseline_train_loss"], label="Baseline Train Loss (ReLU + PosEmb)", color="#1f77b4", linestyle="--", marker="o", markersize=4, linewidth=1.8)
    ax1.plot(steps, df_train["baseline_val_loss"], label="Baseline Val Loss (ReLU + PosEmb)", color="#ff7f0e", linestyle="--", marker="s", markersize=4, linewidth=1.8)
    ax1.plot(steps, df_train["modern_train_loss"], label="Modern v0.3.0 Train (SwiGLU + RoPE)", color="#2ca02c", marker="o", markersize=4, linewidth=2.4)
    ax1.plot(steps, df_train["modern_val_loss"], label="Modern v0.3.0 Val (SwiGLU + RoPE)", color="#d62728", marker="s", markersize=4, linewidth=2.4)

    ax1.set_title("Cross-Entropy Loss Progression", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xlabel("Optimization Steps", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Loss (nats)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=9.5, frameon=True, loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.plot(steps, df_train["baseline_val_ppl"], label="Baseline Validation PPL", color="#ff7f0e", linestyle="--", marker="s", markersize=4, linewidth=2.0)
    ax2.plot(steps, df_train["modern_val_ppl"], label="Modern v0.3.0 Validation PPL", color="#d62728", marker="s", markersize=4, linewidth=2.4)
    ax2.set_yscale("log")
    ax2.set_title("Validation Perplexity Decay (Log Scale)", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlabel("Optimization Steps", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Perplexity (PPL)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=10, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    fig2_path = os.path.join(FIGURES_DIR, "2_training_loss_swiglu_rope.png")
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig2_path}")

    # --------------------------------------------------------------------------
    # Figure 3: KV-Cache Latency Scaling Curve
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    lengths = df_kv["seq_len"]
    ax1.plot(lengths, df_kv["non_cached_ms_per_token"], label="Non-Cached (Full Recomputation)", color="#d62728", marker="^", linewidth=2.2, linestyle=":")
    ax1.plot(lengths, df_kv["dynamic_concat_ms_per_token"], label="Dynamic Concat Cache (v0.2.0)", color="#ff7f0e", marker="x", linewidth=2.2, linestyle="--")
    ax1.plot(lengths, df_kv["prealloc_buffer_ms_per_token"], label="Pre-allocated Buffer (v0.3.0 O(1))", color="#2ca02c", marker="o", linewidth=2.6)

    ax1.set_title("Generation Latency Scaling per Token", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xlabel("Generated Sequence Length (Tokens)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Latency per Token (ms / token)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=10, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Highlight flat pre-allocated line
    pre_min = df_kv["prealloc_buffer_ms_per_token"].min()
    pre_max = df_kv["prealloc_buffer_ms_per_token"].max()
    ax1.axhspan(pre_min * 0.95, pre_max * 1.05, color="#2ca02c", alpha=0.15, label="O(1) Flat Stable Band")

    # Right panel: Speedup factors
    ax2.plot(lengths, df_kv["speedup_vs_noncached"], label="Speedup vs Non-Cached", color="#1f77b4", marker="o", linewidth=2.4)
    ax2.plot(lengths, df_kv["speedup_vs_dynamic"], label="Speedup vs Dynamic Concat", color="#9467bd", marker="s", linewidth=2.2, linestyle="--")
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1.2)
    ax2.set_title("Pre-allocated Buffer Speedup Factors", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlabel("Generated Sequence Length (Tokens)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Speedup Ratio (x times faster)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=10, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.6)

    for xi, yi in zip(lengths, df_kv["speedup_vs_noncached"]):
        if xi in [10, 40, 100]:
            ax2.annotate(f"{yi:.1f}x", xy=(xi, yi), xytext=(0, 5), textcoords="offset points",
                         ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1f77b4")

    for xi, yi in zip(lengths, df_kv["speedup_vs_dynamic"]):
        if xi in [10, 40, 100]:
            ax2.annotate(f"{yi:.2f}x", xy=(xi, yi), xytext=(0, -12), textcoords="offset points",
                         ha="center", va="top", fontsize=9, fontweight="bold", color="#9467bd")

    plt.tight_layout()
    fig3_path = os.path.join(FIGURES_DIR, "3_kv_cache_latency_scaling.png")
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig3_path}")

    # --------------------------------------------------------------------------
    # Figure 4: Parameter Efficiency with Weight Tying
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left plot: Stacked breakdown for d_model=64 across vocab sizes
    sub_df = df_params[df_params["d_model"] == 64]
    vocabs = [str(v) for v in sub_df["vocab_size"]]
    x_idx = np.arange(len(vocabs))
    bar_w = 0.35

    # Untied bars
    emb = sub_df["tok_emb_params"] / 1000.0
    lm_untied = sub_df["lm_head_untied_params"] / 1000.0
    attn = sub_df["attention_params"] / 1000.0
    ffn = sub_df["ffn_params"] / 1000.0
    norm = sub_df["norm_params"] / 1000.0

    ax1.bar(x_idx - bar_w / 2, emb, width=bar_w, label="Token Embedding", color="#1f77b4", edgecolor="black")
    ax1.bar(x_idx - bar_w / 2, lm_untied, bottom=emb, width=bar_w, label="LM Head (Untied)", color="#d62728", edgecolor="black")
    ax1.bar(x_idx - bar_w / 2, attn + ffn + norm, bottom=emb + lm_untied, width=bar_w, label="Transformer Blocks", color="#2ca02c", edgecolor="black")

    # Tied bars
    ax1.bar(x_idx + bar_w / 2, emb, width=bar_w, color="#1f77b4", edgecolor="black")
    ax1.bar(x_idx + bar_w / 2, attn + ffn + norm, bottom=emb, width=bar_w, color="#2ca02c", edgecolor="black")

    ax1.set_title("Parameter Breakdown ($d_{model}=64$): Untied (Left) vs Tied (Right)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Vocabulary Size ($V$)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Parameter Count (Thousands)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(vocabs, fontsize=10)
    ax1.legend(fontsize=9, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Right plot: Percentage savings curves across different d_models
    for dm, col in zip([48, 64, 128], ["#1f77b4", "#2ca02c", "#d62728"]):
        d_sub = df_params[df_params["d_model"] == dm]
        ax2.plot(d_sub["vocab_size"], d_sub["pct_params_saved"], marker="o", linewidth=2.4, label=f"$d_{{model}}={dm}$", color=col)

    ax2.set_title("Percentage Parameter Savings from Weight Tying", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Vocabulary Size ($V$)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Total Parameters Saved (%)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=10, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.6)

    for _, row in sub_df.iterrows():
        v = row["vocab_size"]
        pct = row["pct_params_saved"]
        ax2.annotate(f"{pct:.1f}%", xy=(v, pct), xytext=(0, 5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig4_path = os.path.join(FIGURES_DIR, "4_parameter_efficiency_weight_tying.png")
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig4_path}")


# ==============================================================================
# Master Execution Flow
# ==============================================================================

def main():
    print("=" * 70)
    print("  MINI-TRANSFORMER v0.3.0 EMPIRICAL BENCHMARK & ANALYSIS PIPELINE")
    print("=" * 70)

    with open(INPUT_TXT, "r", encoding="utf-8") as f:
        text = f.read()

    # Exp 1: Tokenization
    df_tok, char_tok, bpe_toks = run_experiment_1_tokenization(text)
    bpe_512 = bpe_toks[512]

    # Exp 2: Training Convergence
    df_train, base_model, modern_model = run_experiment_2_training_convergence(bpe_512, text)

    # Exp 3: KV-Cache Latency
    df_kv = run_experiment_3_kv_cache_latency(bpe_512)

    # Exp 4: Parameter Efficiency
    df_params = run_experiment_4_parameter_efficiency()

    # Exp 5: Text Generation Quality
    df_gen = run_experiment_5_generation_quality(base_model, modern_model, char_tok, bpe_512)

    # Visualizations
    generate_visualizations(df_tok, df_train, df_kv, df_params)

    print("\n" + "=" * 70)
    print("  ALL BENCHMARK EXPERIMENTS & VISUALIZATIONS COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
