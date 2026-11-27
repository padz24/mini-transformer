"""
Benchmark and Data Analysis Script for Mini-Transformer v0.4.0.
Generates:
1. data/v040_bpe_speed_cache.csv (BPE encode latency scaling across character lengths)
2. data/v040_training_dynamics.csv (Warmup + Cosine decay, Dropout, Gradient accumulation)
3. Visual figures in reports/figures_v040/
"""

import os
import time
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mini_transformer.tokenizer import BPETokenizer, create_batches
from mini_transformer.model import MiniTransformer
from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.optimizer import Adam, CosineAnnealingWarmupLR

os.makedirs("data", exist_ok=True)
os.makedirs("reports/figures_v040", exist_ok=True)

# ==============================================================================
# Experiment 1: BPETokenizer Caching Speed Scaling
# ==============================================================================
print("[Exp 1] Benchmarking BPETokenizer Caching Speed...")
tok = BPETokenizer.load("data/vocab_bpe.json")
with open("data/input.txt", "r", encoding="utf-8") as f:
    full_text = f.read()

char_lengths = [1000, 5000, 10000, 20000, 40000, 80000]
bpe_records = []

for length in char_lengths:
    sub_text = full_text[:length]
    tok.cache.clear()

    # Cold cache run
    t0 = time.perf_counter()
    encoded_cold = tok.encode(sub_text)
    t_cold = time.perf_counter() - t0

    # Warm cache run
    t0 = time.perf_counter()
    encoded_warm = tok.encode(sub_text)
    t_warm = time.perf_counter() - t0

    compression = len(sub_text) / len(encoded_cold)
    bpe_records.append({
        "char_length": length,
        "token_count": len(encoded_cold),
        "compression_ratio": round(compression, 2),
        "cold_cache_sec": round(t_cold, 4),
        "warm_cache_sec": round(t_warm, 4),
        "tokens_per_sec": round(len(encoded_cold) / max(t_warm, 1e-6), 1),
    })
    print(f"  Length: {length:5d} chars | Cold: {t_cold:.4f}s | Warm: {t_warm:.4f}s | Comp: {compression:.2f}x")

df_bpe = pd.DataFrame(bpe_records)
df_bpe.to_csv("data/v040_bpe_speed_cache.csv", index=False)
print("Saved data/v040_bpe_speed_cache.csv")

# Plot Exp 1 Figure
fig, ax1 = plt.subplots(figsize=(8, 5))
color = "tab:blue"
ax1.set_xlabel("Character Sequence Length", fontsize=11, fontweight="bold")
ax1.set_ylabel("Encoding Time (seconds)", color=color, fontsize=11, fontweight="bold")
l1 = ax1.plot(df_bpe["char_length"], df_bpe["cold_cache_sec"], marker="o", color="tab:red", label="Cold Cache (First Pass)")
l2 = ax1.plot(df_bpe["char_length"], df_bpe["warm_cache_sec"], marker="s", color="tab:blue", label="Warm Cache (Cached Words)")
ax1.axhline(0.20, color="gray", linestyle="--", alpha=0.7, label="Target SLA Threshold (0.20s)")
ax1.tick_params(axis="y", labelcolor=color)
ax1.grid(True, linestyle=":", alpha=0.6)

plt.title("BPETokenizer Encoding Latency vs Text Length (v0.4.0)", fontsize=13, fontweight="bold")
lines = l1 + l2
labels = [l.get_label() for l in lines] + ["Target SLA Threshold (0.20s)"]
ax1.legend(lines + [plt.Line2D([0], [0], color="gray", linestyle="--")], labels, loc="upper left")
plt.tight_layout()
fig_bpe_path = "reports/figures_v040/1_bpe_encoding_latency_cached.png"
plt.savefig(fig_bpe_path, dpi=200)
plt.close()
print(f"Saved {fig_bpe_path}")


# ==============================================================================
# Experiment 2: Training Dynamics Convergence (Warmup + Cosine, Dropout, Acc)
# ==============================================================================
print("\n[Exp 2] Benchmarking Training Dynamics Convergence...")
corpus_dialogue = """
ROMEO:
He jests at scars that never felt a wound.
But, soft! what light through yonder window breaks?
It is the east, and Juliet is the sun.
Arise, fair sun, and kill the envious moon,
Who is already sick and pale with grief,
That thou her maid art far more fair than she:
Be not her maid, since she is envious;
Her vestal livery is but sick and green
And none but fools do wear it; cast it off.
It is my lady, O, it is my love!
O, that she knew she were!
She speaks yet she says nothing: what of that?
Her eye discourses; I will answer it.
I am too bold, 'tis not to me she speaks:
Two of the fairest stars in all the heaven,
Having some business, do entreat her eyes
To twinkle in their spheres till they return.
What if her eyes were there, they in her head?
The brightness of her cheek would shame those stars,
As daylight doth a lamp; her eyes in heaven
Would through the airy region stream so bright
That birds would sing and think it were not night.
See, how she leans her cheek upon her hand!
O, that I were a glove upon that hand,
That I might touch that cheek!
JULIET:
Ay me!
ROMEO:
She speaks:
O, speak again, bright angel! for thou art
As glorious to this night, being o'er my head
As is a winged messenger of heaven
Unto the white-upturned wondering eyes
Of mortals that fall back to gaze on him
When he bestrides the lazy-pacing clouds
And sails upon the bosom of the air.
""" * 6

tok_diag = BPETokenizer(vocab_size=128)
tok_diag.train(corpus_dialogue)
enc_diag = tok_diag.encode(corpus_dialogue)
split = int(0.85 * len(enc_diag))
train_diag, val_diag = enc_diag[:split], enc_diag[split:]

model = MiniTransformer(
    vocab_size=tok_diag.vocab_size,
    block_size=16,
    n_layer=2,
    n_head=2,
    d_model=32,
    d_ff=64,
    activation="swiglu",
    norm_type="rmsnorm",
    use_rope=True,
    tie_weights=True,
    dropout=0.05,
)
loss_fn = CrossEntropyLoss()
opt = Adam(model.get_all_params_and_grads(), lr=8e-3)
total_steps = 140
sched = CosineAnnealingWarmupLR(opt, total_steps=total_steps, min_lr=5e-4, warmup_ratio=0.08)

train_records = []
accum_steps = 2
t0 = time.time()

for step in range(1, total_steps + 1):
    model.train()
    xb, yb = create_batches(train_diag, batch_size=8, block_size=16)
    loss = loss_fn.forward(model.forward(xb), yb)
    model.backward(loss_fn.backward() / accum_steps)

    if step % accum_steps == 0:
        opt.step()
        model.zero_grad()
        sched.step()

    if step % 10 == 0 or step == total_steps:
        model.eval()
        xb_v, yb_v = create_batches(val_diag, batch_size=8, block_size=16)
        val_l = loss_fn.forward(model.forward(xb_v), yb_v)
        train_records.append({
            "step": step,
            "train_loss": round(float(loss), 4),
            "val_loss": round(float(val_l), 4),
            "learning_rate": round(float(opt.lr), 6),
            "val_perplexity": round(float(np.exp(min(val_l, 20.0))), 2),
            "elapsed_sec": round(time.time() - t0, 2),
        })
        print(f"  Step {step:3d}/{total_steps} | Train Loss: {loss:.4f} | Val Loss: {val_l:.4f} | LR: {opt.lr:.6f}")

df_train = pd.DataFrame(train_records)
df_train.to_csv("data/v040_training_dynamics.csv", index=False)
print("Saved data/v040_training_dynamics.csv")

# Plot Exp 2 Figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Loss curves
ax1.plot(df_train["step"], df_train["train_loss"], marker="o", color="navy", label="Train Loss (SwiGLU + RoPE + Dropout)")
ax1.plot(df_train["step"], df_train["val_loss"], marker="s", color="crimson", label="Validation Loss")
ax1.axhline(3.0, color="green", linestyle="--", label="Target Milestone Threshold (Loss < 3.0)")
ax1.set_xlabel("Training Steps", fontsize=11, fontweight="bold")
ax1.set_ylabel("Cross-Entropy Loss (nats)", fontsize=11, fontweight="bold")
ax1.set_title("Training & Validation Loss Trajectory (Sub-3.0 Milestone)", fontsize=12, fontweight="bold")
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="upper right")

# LR Schedule curve
ax2.plot(df_train["step"], df_train["learning_rate"], color="darkorange", linewidth=2.5, label="CosineAnnealingWarmupLR")
ax2.set_xlabel("Training Steps", fontsize=11, fontweight="bold")
ax2.set_ylabel("Learning Rate", fontsize=11, fontweight="bold")
ax2.set_title("Linear Warmup (8%) + Cosine Annealing Decay Schedule", fontsize=12, fontweight="bold")
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend(loc="upper right")

plt.tight_layout()
fig_train_path = "reports/figures_v040/2_training_loss_warmup_cosine.png"
plt.savefig(fig_train_path, dpi=200)
plt.close()
print(f"Saved {fig_train_path}")

print("\nBenchmark and Figure Generation Completed Successfully!")
