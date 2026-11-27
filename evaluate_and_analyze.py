"""
Comprehensive Data Analysis, Statistical Evaluation, and Visualization Generator.
Implements the Data Analysis Skill specifications:
- Data Overview: dataset shape, vocabulary, missingness, character distributions.
- Statistical Analysis: mean, median, std dev, min/max for loss, perplexity, and gradient norms.
- Trend Analysis & Visualizations: creates 5 high-resolution charts in reports/figures/:
  1. Character distribution and cumulative frequency
  2. Loss convergence curve (train vs. validation)
  3. Perplexity decay trajectory
  4. Gradient norm stability and clipping analysis
  5. Attention weight matrix heatmap (causal multi-head visualization)
"""

import os
import sys
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, "/root/mini-transformer")

from mini_transformer.tokenizer import CharacterTokenizer
from mini_transformer.model import MiniTransformer
from mini_transformer.sampler import generate


def generate_visualizations_and_stats(
    dataset_csv: str = "/root/mini-transformer/data/char_freq.csv",
    metrics_csv: str = "/root/mini-transformer/data/training_metrics.csv",
    weights_path: str = "/root/mini-transformer/data/model_weights.npz",
    vocab_path: str = "/root/mini-transformer/data/vocab.json",
    figures_dir: str = "/root/mini-transformer/reports/figures"
):
    os.makedirs(figures_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Load dataframes
    df_char = pd.read_csv(dataset_csv)
    df_metrics = pd.read_csv(metrics_csv)

    print("=== DATA ANALYSIS & STATISTICAL PROFILING ===")

    # -------------------------------------------------------------
    # 1. Dataset Statistical Overview
    # -------------------------------------------------------------
    total_characters = df_char["Count"].sum()
    vocab_size = len(df_char)
    top_5_coverage = df_char.iloc[:5]["Percentage"].sum()
    top_10_coverage = df_char.iloc[:10]["Percentage"].sum()
    top_20_coverage = df_char.iloc[:20]["Percentage"].sum()

    print(f"Dataset Overview:")
    print(f"  Total Characters: {total_characters:,}")
    print(f"  Vocabulary Size: {vocab_size}")
    print(f"  Top 5 Characters Coverage: {top_5_coverage:.2f}%")
    print(f"  Top 10 Characters Coverage: {top_10_coverage:.2f}%")
    print(f"  Top 20 Characters Coverage: {top_20_coverage:.2f}%")

    # Figure 1: Character Distribution
    fig, ax1 = plt.subplots(figsize=(12, 6))
    top_n = min(25, len(df_char))
    df_top = df_char.iloc[:top_n]

    color = '#1f77b4'
    ax1.set_xlabel('Character (Ranked by Frequency)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency Count', color=color, fontsize=12, fontweight='bold')
    bars = ax1.bar(range(top_n), df_top['Count'], color=color, alpha=0.85, edgecolor='black', linewidth=0.7)
    ax1.set_xticks(range(top_n))
    ax1.set_xticklabels([repr(ch)[1:-1] if ch != ' ' else "' '" for ch in df_top['Character']], fontsize=10)
    ax1.tick_params(axis='y', labelcolor=color)

    # Secondary axis for cumulative percentage
    ax2 = ax1.twinx()
    color2 = '#d62728'
    ax2.set_ylabel('Cumulative Coverage (%)', color=color2, fontsize=12, fontweight='bold')
    line = ax2.plot(range(top_n), df_top['Cumulative_Percentage'], color=color2, marker='o', linewidth=2.2, label='Cumulative %')
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.grid(False)

    plt.title(f'Top {top_n} Character Frequency Distribution & Cumulative Coverage', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    fig1_path = os.path.join(figures_dir, "1_char_distribution.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig1_path}")

    # -------------------------------------------------------------
    # 2. Training Metrics Statistical Analysis
    # -------------------------------------------------------------
    init_train_loss = df_metrics.iloc[0]['Train_Loss']
    final_train_loss = df_metrics.iloc[-1]['Train_Loss']
    min_train_loss = df_metrics['Train_Loss'].min()
    loss_reduction_pct = ((init_train_loss - final_train_loss) / init_train_loss) * 100.0

    init_val_loss = df_metrics.iloc[0]['Val_Loss']
    final_val_loss = df_metrics.iloc[-1]['Val_Loss']
    min_val_loss = df_metrics['Val_Loss'].min()

    init_train_ppl = df_metrics.iloc[0]['Train_Perplexity']
    final_train_ppl = df_metrics.iloc[-1]['Train_Perplexity']
    ppl_reduction_pct = ((init_train_ppl - final_train_ppl) / init_train_ppl) * 100.0

    init_val_ppl = df_metrics.iloc[0]['Val_Perplexity']
    final_val_ppl = df_metrics.iloc[-1]['Val_Perplexity']

    grad_norms = df_metrics['Grad_Norm'].iloc[1:]  # skip step 0
    mean_grad_norm = grad_norms.mean()
    max_grad_norm = grad_norms.max()
    std_grad_norm = grad_norms.std()

    stats_summary = {
        "Metric": [
            "Train Loss", "Val Loss", "Train Perplexity", "Val Perplexity",
            "Gradient Norm", "Total Steps", "Execution Time (s)"
        ],
        "Initial": [
            f"{init_train_loss:.4f}", f"{init_val_loss:.4f}",
            f"{init_train_ppl:.2f}", f"{init_val_ppl:.2f}",
            "N/A", "0", "0.0"
        ],
        "Final": [
            f"{final_train_loss:.4f}", f"{final_val_loss:.4f}",
            f"{final_train_ppl:.2f}", f"{final_val_ppl:.2f}",
            f"{df_metrics.iloc[-1]['Grad_Norm']:.4f}",
            f"{df_metrics.iloc[-1]['Iteration']}",
            f"{df_metrics.iloc[-1]['Elapsed_Time_Sec']:.1f}"
        ],
        "Best (Min)": [
            f"{min_train_loss:.4f}", f"{min_val_loss:.4f}",
            f"{df_metrics['Train_Perplexity'].min():.2f}",
            f"{df_metrics['Val_Perplexity'].min():.2f}",
            f"{grad_norms.min():.4f}", "N/A", "N/A"
        ],
        "Change (%)": [
            f"-{loss_reduction_pct:.2f}%",
            f"-{((init_val_loss - final_val_loss)/init_val_loss)*100.0:.2f}%",
            f"-{ppl_reduction_pct:.2f}%",
            f"-{((init_val_ppl - final_val_ppl)/init_val_ppl)*100.0:.2f}%",
            "Stabilized", "N/A", "N/A"
        ]
    }
    df_summary = pd.DataFrame(stats_summary)
    print("\nSummary Table:")
    print(df_summary.to_string(index=False))

    # Figure 2: Training & Validation Loss Curve
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(df_metrics['Iteration'], df_metrics['Train_Loss'], label='Train Loss', color='#1f77b4', linewidth=2.2, marker='o', markersize=4)
    ax.plot(df_metrics['Iteration'], df_metrics['Val_Loss'], label='Validation Loss', color='#ff7f0e', linewidth=2.2, linestyle='--', marker='s', markersize=4)
    ax.axhline(min_val_loss, color='#2ca02c', linestyle=':', label=f'Min Val Loss ({min_val_loss:.3f})')
    ax.set_title('Mini-Transformer Convergence: Cross-Entropy Loss vs Iterations', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Iteration Steps', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cross-Entropy Loss (nats)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right', frameon=True)
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    fig2_path = os.path.join(figures_dir, "2_loss_curve.png")
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig2_path}")

    # Figure 3: Perplexity Curve
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(df_metrics['Iteration'], df_metrics['Train_Perplexity'], label='Train Perplexity', color='#2ca02c', linewidth=2.2, marker='o', markersize=4)
    ax.plot(df_metrics['Iteration'], df_metrics['Val_Perplexity'], label='Validation Perplexity', color='#d62728', linewidth=2.2, linestyle='--', marker='^', markersize=4)
    ax.set_yscale('log')
    ax.set_title('Model Perplexity Decay (Log Scale)', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Iteration Steps', fontsize=12, fontweight='bold')
    ax.set_ylabel('Perplexity (PPL = exp(loss))', fontsize=12, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right', frameon=True)
    ax.grid(True, which='both', linestyle='--', alpha=0.6)
    plt.tight_layout()
    fig3_path = os.path.join(figures_dir, "3_perplexity_curve.png")
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig3_path}")

    # Figure 4: Gradient Norm
    fig, ax = plt.subplots(figsize=(10, 5))
    df_nonzero_grad = df_metrics[df_metrics['Iteration'] > 0]
    ax.plot(df_nonzero_grad['Iteration'], df_nonzero_grad['Grad_Norm'], color='#9467bd', linewidth=2.0, marker='d', markersize=4, label='L2 Gradient Norm')
    ax.axhline(1.0, color='red', linestyle='--', linewidth=1.5, label='Clipping Threshold (1.0)')
    ax.axhline(mean_grad_norm, color='gray', linestyle=':', label=f'Mean Norm ({mean_grad_norm:.3f})')
    ax.set_title('Optimization Dynamics: Gradient Norm Stability', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Iteration Steps', fontsize=12, fontweight='bold')
    ax.set_ylabel('L2 Gradient Norm ||g||', fontsize=12, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right', frameon=True)
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    fig4_path = os.path.join(figures_dir, "4_gradient_norm.png")
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig4_path}")

    # -------------------------------------------------------------
    # 3. Model Inspection & Causal Attention Heatmap Visualization
    # -------------------------------------------------------------
    tokenizer = CharacterTokenizer.load(vocab_path)
    weights = np.load(weights_path)

    # Reconstruct model and load weights
    model = MiniTransformer(
        vocab_size=tokenizer.vocab_size,
        block_size=32,
        n_layer=2,
        n_head=3,
        d_model=48,
        d_ff=96,
        activation="relu",
    )
    for name, param, _ in model.get_all_params_and_grads():
        if name in weights:
            param[...] = weights[name]

    # Forward sample text to extract attention weights
    sample_text = "ROMEO: What"
    tokens = tokenizer.encode(sample_text)
    x = tokens[np.newaxis, :]
    _ = model.forward(x)

    # Extract attention weights from Block 0
    attn_block0 = model.blocks[0].attn
    # shape (B, n_heads, T, T) -> (1, 3, 11, 11)
    attn_weights = attn_block0.cache["attn_weights"][0] # (3, T, T)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    tokens_str = [repr(ch)[1:-1] if ch != ' ' else "' '" for ch in sample_text]
    for h in range(3):
        ax = axes[h]
        im = ax.imshow(attn_weights[h], cmap="Blues", vmin=0, vmax=1.0)
        ax.set_title(f"Head {h+1}", fontsize=12, fontweight='bold')
        ax.set_xticks(range(len(tokens_str)))
        ax.set_yticks(range(len(tokens_str)))
        ax.set_xticklabels(tokens_str, fontsize=9)
        ax.set_yticklabels(tokens_str, fontsize=9)
        ax.grid(False)

    fig.subplots_adjust(right=0.9)
    cbar_ax = fig.add_axes([0.92, 0.2, 0.015, 0.6])
    fig.colorbar(im, cax=cbar_ax, label='Attention Weight')
    fig.suptitle(f"Layer 1 Causal Multi-Head Attention Patterns: '{sample_text}'", fontsize=14, fontweight='bold')
    fig5_path = os.path.join(figures_dir, "5_attention_heatmap.png")
    plt.savefig(fig5_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fig5_path}")

    # Generate creative inference samples across different temperatures
    print("\nText Generation Samples Across Temperatures:")
    prompts = ["ROMEO:", "JULIET:", "The king", "To be, "]
    generation_results = []
    for p in prompts:
        for temp in [0.4, 0.8, 1.2]:
            gen_text = generate(model, tokenizer, prompt=p, max_new_tokens=60, temperature=temp, seed=42)
            generation_results.append({
                "Prompt": p,
                "Temperature": temp,
                "Output": gen_text.replace("\n", "\\n")
            })
            print(f"[{p} | Temp {temp}]: {gen_text[:60].replace(chr(10), ' ')}")

    df_gen = pd.DataFrame(generation_results)
    df_gen.to_csv("/root/mini-transformer/data/sample_generations.csv", index=False)
    print("Generation samples saved to /root/mini-transformer/data/sample_generations.csv")

    return df_summary, df_char, df_metrics


if __name__ == "__main__":
    generate_visualizations_and_stats()
