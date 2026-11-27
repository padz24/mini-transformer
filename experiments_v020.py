"""
Data Analysis & Experimental Evaluation for Mini-Transformer v0.2.0.
Executes experiments and produces CSV datasets & publication figures:
1. Training comparison: Adam with CosineAnnealingLR vs Constant LR.
2. Gradient Clipping stability analysis.
3. KV-Cache CPU inference acceleration benchmark.
4. Smart sampling (Temperature & Top-K) entropy and diversity profiling.
5. RMSNorm vs LayerNorm efficiency benchmark.
"""

import os
import sys
import time
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, "/root/mini-transformer")

from mini_transformer.tokenizer import CharacterTokenizer, create_batches
from mini_transformer.model import MiniTransformer
from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.optimizer import Adam, CosineAnnealingLR, StepLR
from mini_transformer.sampler import sample_next_token, generate


def run_experiments():
    output_dir = "/root/mini-transformer/reports/figures_v020"
    data_dir = "/root/mini-transformer/data"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    print("=========================================================")
    print("  RUNNING EXPERIMENTS & DATA ANALYSIS FOR v0.2.0 UPGRADE ")
    print("=========================================================")

    # Load corpus
    corpus_path = os.path.join(data_dir, "input.txt")
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharacterTokenizer(text)
    data_encoded = tokenizer.encode(text)
    split_idx = int(0.9 * len(data_encoded))
    train_data = data_encoded[:split_idx]
    val_data = data_encoded[split_idx:]
    vocab_size = tokenizer.vocab_size

    # -------------------------------------------------------------
    # Experiment 1: Cosine Annealing vs Constant LR Training
    # -------------------------------------------------------------
    print("\n[Exp 1] Training with CosineAnnealingLR vs Constant LR...")
    rng = np.random.default_rng(42)
    block_size = 32
    d_model = 48
    n_head = 3
    n_layer = 2
    d_ff = 96
    batch_size = 12
    max_iters = 400
    eval_interval = 25
    base_lr = 3e-3
    warmup_steps = 25

    def train_model(use_scheduler=True, norm_type="layernorm"):
        np.random.seed(42)
        model = MiniTransformer(
            vocab_size=vocab_size,
            block_size=block_size,
            n_layer=n_layer,
            n_head=n_head,
            d_model=d_model,
            d_ff=d_ff,
            norm_type=norm_type,
        )
        loss_fn = CrossEntropyLoss()
        optimizer = Adam(model.get_all_params_and_grads(), lr=base_lr)
        scheduler = None
        if use_scheduler:
            scheduler = CosineAnnealingLR(optimizer, total_steps=max_iters, min_lr=1e-4, warmup_steps=warmup_steps)

        records = []
        t0 = time.time()

        for step in range(max_iters + 1):
            if step % eval_interval == 0 or step == max_iters:
                # Evaluation
                val_losses = []
                for _ in range(6):
                    x_val, y_val = create_batches(val_data, batch_size=batch_size, block_size=block_size, rng=rng)
                    vl = loss_fn.forward(model.forward(x_val), y_val)
                    val_losses.append(vl)
                val_loss = float(np.mean(val_losses))

                train_losses = []
                for _ in range(6):
                    x_tr, y_tr = create_batches(train_data, batch_size=batch_size, block_size=block_size, rng=rng)
                    tl = loss_fn.forward(model.forward(x_tr), y_tr)
                    train_losses.append(tl)
                train_loss = float(np.mean(train_losses))

                cur_lr = optimizer.lr
                records.append({
                    "Step": step,
                    "Train_Loss": round(train_loss, 4),
                    "Val_Loss": round(val_loss, 4),
                    "Train_PPL": round(float(np.exp(min(train_loss, 20))), 2),
                    "Val_PPL": round(float(np.exp(min(val_loss, 20))), 2),
                    "Learning_Rate": cur_lr,
                    "Elapsed_Sec": round(time.time() - t0, 2),
                })

            if step >= max_iters:
                break

            # Training step
            x_b, y_b = create_batches(train_data, batch_size=batch_size, block_size=block_size, rng=rng)
            logits = model.forward(x_b)
            loss = loss_fn.forward(logits, y_b)
            grad = loss_fn.backward()
            model.zero_grad()
            model.backward(grad)
            optimizer.clip_grad_norm(1.0)
            optimizer.step()

            if scheduler is not None:
                scheduler.step()

        return model, pd.DataFrame(records)

    model_cosine, df_cosine = train_model(use_scheduler=True, norm_type="layernorm")
    model_constant, df_constant = train_model(use_scheduler=False, norm_type="layernorm")

    # Save comparison dataframe
    df_compare = df_cosine.copy()
    df_compare.rename(columns={"Train_Loss": "Cosine_Train_Loss", "Val_Loss": "Cosine_Val_Loss", "Learning_Rate": "Cosine_LR"}, inplace=True)
    df_compare["Constant_Train_Loss"] = df_constant["Train_Loss"]
    df_compare["Constant_Val_Loss"] = df_constant["Val_Loss"]
    df_compare["Constant_LR"] = df_constant["Learning_Rate"]
    df_compare.to_csv(os.path.join(data_dir, "v020_training_metrics.csv"), index=False)
    print(f"  Final Cosine Val Loss: {df_cosine.iloc[-1]['Val_Loss']} (PPL: {df_cosine.iloc[-1]['Val_PPL']})")
    print(f"  Final Constant Val Loss: {df_constant.iloc[-1]['Val_Loss']} (PPL: {df_constant.iloc[-1]['Val_PPL']})")

    # Save self-contained pre-trained model bundle
    v020_model_path = os.path.join(data_dir, "model_v02.npz")
    model_cosine.save(v020_model_path, tokenizer=tokenizer)
    print(f"  Saved self-contained model bundle to {v020_model_path}")

    # -------------------------------------------------------------
    # Figure 1: Learning Rate Schedules (Cosine vs Step vs Constant)
    # -------------------------------------------------------------
    dummy_p = np.zeros(2)
    dummy_g = np.zeros(2)
    opt_c = Adam([("p", dummy_p, dummy_g)], lr=3e-3)
    cos_sched = CosineAnnealingLR(opt_c, total_steps=400, min_lr=1e-4, warmup_steps=25)
    cos_lrs = [cos_sched.step() for _ in range(400)]

    opt_s = Adam([("p", dummy_p, dummy_g)], lr=3e-3)
    step_sched = StepLR(opt_s, step_size=80, gamma=0.5, min_lr=1e-4)
    step_lrs = [step_sched.step() for _ in range(400)]

    const_lrs = [3e-3] * 400

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(400), cos_lrs, label="Cosine Annealing (Warmup=25, Min=1e-4)", color="#1f77b4", linewidth=2.4)
    ax.plot(range(400), step_lrs, label="Step Decay (StepSize=80, Gamma=0.5)", color="#ff7f0e", linewidth=2.0, linestyle="--")
    ax.plot(range(400), const_lrs, label="Constant LR (3e-3)", color="#7f7f7f", linewidth=1.5, linestyle=":")
    ax.set_title("Learning Rate Schedule Trajectories (v0.2.0 Upgrade)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Training Steps", fontsize=12, fontweight="bold")
    ax.set_ylabel("Learning Rate ($\eta$)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=11, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    fig1_path = os.path.join(output_dir, "1_lr_decay_schedule.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig1_path}")

    # -------------------------------------------------------------
    # Figure 2: Loss Comparison: Cosine Decay vs Constant LR
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    ax1.plot(df_cosine["Step"], df_cosine["Train_Loss"], label="Cosine Decay Train", color="#1f77b4", linewidth=2.2, marker="o", markersize=4)
    ax1.plot(df_constant["Step"], df_constant["Train_Loss"], label="Constant LR Train", color="#7f7f7f", linewidth=2.0, linestyle="--", marker="x", markersize=4)
    ax1.plot(df_cosine["Step"], df_cosine["Val_Loss"], label="Cosine Decay Val", color="#2ca02c", linewidth=2.2, marker="s", markersize=4)
    ax1.plot(df_constant["Step"], df_constant["Val_Loss"], label="Constant LR Val", color="#d62728", linewidth=2.0, linestyle="--", marker="^", markersize=4)
    ax1.set_title("Loss Convergence Comparison", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Steps", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Cross-Entropy Loss (nats)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=10, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.plot(df_cosine["Step"], df_cosine["Val_PPL"], label="Cosine Decay Val PPL", color="#2ca02c", linewidth=2.2, marker="s", markersize=4)
    ax2.plot(df_constant["Step"], df_constant["Val_PPL"], label="Constant LR Val PPL", color="#d62728", linewidth=2.0, linestyle="--", marker="^", markersize=4)
    ax2.set_yscale("log")
    ax2.set_title("Validation Perplexity Decay (Log Scale)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Steps", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Perplexity (PPL)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=10, frameon=True)
    ax2.grid(True, which="both", linestyle="--", alpha=0.6)

    plt.tight_layout()
    fig2_path = os.path.join(output_dir, "2_loss_cosine_vs_constant.png")
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig2_path}")

    # -------------------------------------------------------------
    # Experiment 2: KV-Cache CPU Inference Acceleration Benchmark
    # -------------------------------------------------------------
    print("\n[Exp 2] Benchmarking KV-Cache vs Standard Inference...")
    token_lengths = [10, 20, 30, 40, 50, 60]
    bench_records = []
    prompt = "ROMEO:"

    for length in token_lengths:
        # Standard generation (no cache)
        t_std_start = time.time()
        for _ in range(3):
            _ = generate(model_cosine, tokenizer, prompt=prompt, max_new_tokens=length, temperature=0.8, use_cache=False)
        t_std = (time.time() - t_std_start) / 3.0

        # KV-Cache generation
        t_kvc_start = time.time()
        for _ in range(3):
            _ = generate(model_cosine, tokenizer, prompt=prompt, max_new_tokens=length, temperature=0.8, use_cache=True)
        t_kvc = (time.time() - t_kvc_start) / 3.0

        ms_per_tok_std = (t_std / length) * 1000.0
        ms_per_tok_kvc = (t_kvc / length) * 1000.0
        speedup = t_std / max(1e-6, t_kvc)

        bench_records.append({
            "New_Tokens": length,
            "Std_Total_Sec": round(t_std, 4),
            "KVC_Total_Sec": round(t_kvc, 4),
            "Std_Ms_Per_Token": round(ms_per_tok_std, 2),
            "KVC_Ms_Per_Token": round(ms_per_tok_kvc, 2),
            "Speedup_Factor": round(speedup, 2),
        })

    df_bench = pd.DataFrame(bench_records)
    df_bench.to_csv(os.path.join(data_dir, "v020_kv_cache_benchmark.csv"), index=False)
    print("KV-Cache Benchmark Results:")
    print(df_bench.to_string(index=False))

    # Figure 3: KV-Cache Speedup
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(df_bench["New_Tokens"], df_bench["Std_Total_Sec"], label="Standard (Full Recomputation)", color="#d62728", marker="o", linewidth=2.2)
    ax1.plot(df_bench["New_Tokens"], df_bench["KVC_Total_Sec"], label="KV-Cache Accelerated", color="#2ca02c", marker="s", linewidth=2.2)
    ax1.set_title("Total Generation Latency on CPU", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Number of Generated Tokens", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Total Latency (seconds)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=11, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.6)

    bars = ax2.bar([str(x) for x in df_bench["New_Tokens"]], df_bench["Speedup_Factor"], color="#1f77b4", alpha=0.85, edgecolor="black")
    ax2.set_title("Inference Speedup Factor (Standard / KV-Cache)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Sequence Length (Tokens)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Speedup Ratio (x times)", fontsize=11, fontweight="bold")
    ax2.axhline(1.0, color="gray", linestyle="--")
    for b in bars:
        height = b.get_height()
        ax2.annotate(f"{height:.2f}x",
                    xy=(b.get_x() + b.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    fig3_path = os.path.join(output_dir, "3_kv_cache_speedup.png")
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig3_path}")

    # -------------------------------------------------------------
    # Experiment 3: Smart Sampling Diversity & Entropy Evaluation
    # -------------------------------------------------------------
    print("\n[Exp 3] Evaluating Smart Sampling (Temperature & Top-K)...")
    temps = [0.2, 0.5, 0.8, 1.2]
    top_ks = [1, 3, 5, 10, None]
    sampling_records = []

    for temp in temps:
        for k in top_ks:
            sample_texts = []
            for seed in [101, 102, 103]:
                txt = generate(model_cosine, tokenizer, prompt="ROMEO:", max_new_tokens=40, temperature=temp, top_k=k, seed=seed)
                sample_texts.append(txt)

            combined_text = "".join(sample_texts)
            # Compute character distribution entropy
            counts = {}
            for ch in combined_text:
                counts[ch] = counts.get(ch, 0) + 1
            total = len(combined_text)
            entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())

            # Lexical diversity: ratio of unique bigrams
            bigrams = [combined_text[i:i+2] for i in range(len(combined_text)-1)]
            unique_bigrams = len(set(bigrams))
            bigram_diversity = unique_bigrams / max(1, len(bigrams))

            sampling_records.append({
                "Temperature": temp,
                "Top_K": str(k) if k is not None else "None",
                "Entropy_Bits": round(entropy, 4),
                "Unique_Characters": len(counts),
                "Bigram_Diversity": round(bigram_diversity, 4),
                "Sample_Snippet": sample_texts[0][:35].replace("\n", " "),
            })

    df_sampling = pd.DataFrame(sampling_records)
    df_sampling.to_csv(os.path.join(data_dir, "v020_sampling_evaluation.csv"), index=False)
    print("Sampling Evaluation Results (Top 8):")
    print(df_sampling.head(8).to_string(index=False))

    # Figure 4: Sampling Entropy & Diversity Heatmap/Grouped Bar
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Heatmap of Entropy across Temperature vs Top-K
    pivot_entropy = df_sampling.pivot(index="Temperature", columns="Top_K", values="Entropy_Bits")
    pivot_entropy = pivot_entropy[["1", "3", "5", "10", "None"]]
    im1 = ax1.imshow(pivot_entropy.values, cmap="YlGnBu", aspect="auto")
    ax1.set_title("Generated Text Shannon Entropy (bits)", fontsize=13, fontweight="bold")
    ax1.set_xticks(range(len(pivot_entropy.columns)))
    ax1.set_yticks(range(len(pivot_entropy.index)))
    ax1.set_xticklabels(pivot_entropy.columns, fontsize=10)
    ax1.set_yticklabels(pivot_entropy.index, fontsize=10)
    ax1.set_xlabel("Top-K Truncation", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Temperature (T)", fontsize=11, fontweight="bold")
    for i in range(len(pivot_entropy.index)):
        for j in range(len(pivot_entropy.columns)):
            val = pivot_entropy.values[i, j]
            ax1.text(j, i, f"{val:.2f}", ha="center", va="center", color="black" if val < 4.2 else "white", fontweight="bold")
    fig.colorbar(im1, ax=ax1, label="Entropy (bits/char)")

    # Bigram Diversity
    pivot_div = df_sampling.pivot(index="Temperature", columns="Top_K", values="Bigram_Diversity")
    pivot_div = pivot_div[["1", "3", "5", "10", "None"]]
    im2 = ax2.imshow(pivot_div.values, cmap="Purples", aspect="auto")
    ax2.set_title("Lexical Bigram Diversity (Unique / Total)", fontsize=13, fontweight="bold")
    ax2.set_xticks(range(len(pivot_div.columns)))
    ax2.set_yticks(range(len(pivot_div.index)))
    ax2.set_xticklabels(pivot_div.columns, fontsize=10)
    ax2.set_yticklabels(pivot_div.index, fontsize=10)
    ax2.set_xlabel("Top-K Truncation", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Temperature (T)", fontsize=11, fontweight="bold")
    for i in range(len(pivot_div.index)):
        for j in range(len(pivot_div.columns)):
            val = pivot_div.values[i, j]
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", color="black" if val < 0.4 else "white", fontweight="bold")
    fig.colorbar(im2, ax=ax2, label="Bigram Diversity Ratio")

    plt.tight_layout()
    fig4_path = os.path.join(output_dir, "4_sampling_entropy_diversity.png")
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig4_path}")

    # -------------------------------------------------------------
    # Experiment 4: RMSNorm vs LayerNorm Benchmark
    # -------------------------------------------------------------
    print("\n[Exp 4] Benchmarking RMSNorm vs LayerNorm...")
    from mini_transformer.layers import LayerNorm, RMSNorm
    np.random.seed(42)
    B_test, T_test, d_test = 16, 64, 128
    X_test = np.random.randn(B_test, T_test, d_test)
    grad_test = np.random.randn(B_test, T_test, d_test)

    ln = LayerNorm(d_test)
    rms = RMSNorm(d_test)

    # Benchmark LayerNorm
    t_ln_start = time.time()
    for _ in range(500):
        out = ln.forward(X_test)
        g = ln.backward(grad_test)
    t_ln = (time.time() - t_ln_start) * 1000.0 / 500.0

    # Benchmark RMSNorm
    t_rms_start = time.time()
    for _ in range(500):
        out = rms.forward(X_test)
        g = rms.backward(grad_test)
    t_rms = (time.time() - t_rms_start) * 1000.0 / 500.0

    speedup_norm = t_ln / max(1e-6, t_rms)
    df_norm = pd.DataFrame([
        {"Normalization": "LayerNorm (Mean + Variance)", "Avg_Time_Ms": round(t_ln, 4), "Operations": "Mean, Var, Gamma, Beta"},
        {"Normalization": "RMSNorm (Root Mean Square)", "Avg_Time_Ms": round(t_rms, 4), "Operations": "RMS, Gamma"},
    ])
    df_norm.to_csv(os.path.join(data_dir, "v020_norm_comparison.csv"), index=False)
    print(f"  LayerNorm time per pass: {t_ln:.3f} ms")
    print(f"  RMSNorm time per pass:   {t_rms:.3f} ms ({speedup_norm:.2f}x faster on CPU)")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(["LayerNorm\n(Standard Transformer)", "RMSNorm\n(Modern LLaMA Style)"], [t_ln, t_rms], color=["#7f7f7f", "#2ca02c"], width=0.5, edgecolor="black")
    ax.set_title("Normalization Execution Latency (Forward + Backward Pass)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Execution Time per Pass (milliseconds)", fontsize=11, fontweight="bold")
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.3f} ms", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.annotate(f"{speedup_norm:.2f}x Faster on CPU", xy=(1, t_rms), xytext=(0.5, (t_ln + t_rms) / 2),
                arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
                fontsize=11, fontweight="bold", color="#2ca02c", ha="center")
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    fig5_path = os.path.join(output_dir, "5_rmsnorm_vs_layernorm.png")
    plt.savefig(fig5_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig5_path}")

    print("\n=========================================================")
    print("  ALL EXPERIMENTS & FIGURE GENERATIONS COMPLETED!")
    print("=========================================================")
    return df_compare, df_bench, df_sampling, df_norm


if __name__ == "__main__":
    run_experiments()
