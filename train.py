"""
Training Script for MiniTransformer in pure NumPy.
Fulfills Tahap 5 and Tahap 6 of AGENT.md:
- Prepares CharacterTokenizer and splits data into train/val.
- Runs training loop with CrossEntropyLoss and Adam Optimizer.
- Periodically computes validation loss, perplexity, and gradient norm.
- Logs step-by-step training metrics to data/training_metrics.csv.
- Samples text generation at milestones to demonstrate learning dynamics.
- Saves model checkpoints.
"""

import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, "/root/mini-transformer")

from mini_transformer.tokenizer import CharacterTokenizer, BPETokenizer, create_batches
from mini_transformer.model import MiniTransformer
from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.optimizer import Adam
from mini_transformer.sampler import generate


def estimate_loss(model, loss_fn, data, batch_size, block_size, eval_iters=8, rng=None):
    """Averages loss over multiple random batches."""
    losses = []
    for _ in range(eval_iters):
        x, y = create_batches(data, batch_size=batch_size, block_size=block_size, rng=rng)
        logits = model.forward(x)
        l = loss_fn.forward(logits, y)
        losses.append(l)
    return float(np.mean(losses))


def train(
    use_bpe: bool = True,
    vocab_size: int = 512,
    max_iters: int = 600,
    data_path: str = "/root/mini-transformer/data/input.txt",
    bpe_vocab_path: str = "/root/mini-transformer/data/vocab_bpe.json",
):
    np.random.seed(42)
    rng = np.random.default_rng(42)

    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()

    # 1. Initialize Tokenizer & save/load vocabulary
    if use_bpe:
        if os.path.exists(bpe_vocab_path):
            print(f"[Tahap 1] Loading cached BPE tokenizer from {bpe_vocab_path}...")
            tokenizer = BPETokenizer.load(bpe_vocab_path)
        else:
            print(f"[Tahap 1] Training pure Python/NumPy BPETokenizer (target vocab={vocab_size})...")
            tokenizer = BPETokenizer(vocab_size=vocab_size)
            tokenizer.train(text, verbose=True)
            tokenizer.save(bpe_vocab_path)
        print(f"[Tahap 1] Dataset Loaded: {len(text):,} chars, BPE Vocabulary: {tokenizer.vocab_size} tokens.")
    else:
        tokenizer = CharacterTokenizer(text)
        tokenizer.save("/root/mini-transformer/data/vocab.json")
        print(f"[Tahap 1] Dataset Loaded: {len(text):,} chars, Character Vocabulary: {tokenizer.vocab_size} unique characters.")

    # 2. Train / Val split (90% train, 10% val)
    data_encoded = tokenizer.encode(text)
    split_idx = int(0.9 * len(data_encoded))
    train_data = data_encoded[:split_idx]
    val_data = data_encoded[split_idx:]
    print(f"  Train set: {len(train_data):,} tokens | Val set: {len(val_data):,} tokens")

    # 3. Model Hyperparameters tuned for efficient pure NumPy execution
    model_vocab_size = tokenizer.vocab_size
    block_size = 32     # context window
    d_model = 48        # embedding dimension
    n_head = 3          # attention heads (d_k = 16)
    n_layer = 2         # transformer blocks
    d_ff = 96           # feed-forward hidden dim
    batch_size = 12     # batch size
    learning_rate = 3e-3
    eval_interval = 40  # evaluate every 40 steps
    grad_clip = 1.0     # gradient norm clipping

    # 4. Initialize Model, Loss, Optimizer
    model = MiniTransformer(
        vocab_size=model_vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        d_model=d_model,
        d_ff=d_ff,
        activation="relu",
    )
    param_count = model.count_parameters()
    print(f"[Tahap 2-3] MiniTransformer initialized with {param_count:,} parameters.")

    loss_fn = CrossEntropyLoss()
    params_and_grads = model.get_all_params_and_grads()
    optimizer = Adam(params_and_grads, lr=learning_rate, beta1=0.9, beta2=0.999)

    # 5. Metrics tracking container for Data Analysis skill
    metrics_records = []
    generation_milestones = {}

    print(f"\n[Tahap 5] Starting Training Loop ({max_iters} iterations)...")
    start_time = time.time()

    # Initial evaluation at Step 0
    val_loss_0 = estimate_loss(model, loss_fn, val_data, batch_size, block_size, rng=rng)
    train_loss_0 = estimate_loss(model, loss_fn, train_data, batch_size, block_size, rng=rng)
    ppl_train_0 = float(np.exp(min(train_loss_0, 20.0)))
    ppl_val_0 = float(np.exp(min(val_loss_0, 20.0)))
    sample_0 = generate(model, tokenizer, prompt="ROMEO:", max_new_tokens=40, temperature=0.8, seed=42)
    generation_milestones[0] = sample_0

    metrics_records.append({
        "Iteration": 0,
        "Train_Loss": round(train_loss_0, 4),
        "Val_Loss": round(val_loss_0, 4),
        "Train_Perplexity": round(ppl_train_0, 2),
        "Val_Perplexity": round(ppl_val_0, 2),
        "Grad_Norm": 0.0,
        "Learning_Rate": learning_rate,
        "Elapsed_Time_Sec": 0.0,
        "Sample_Snippet": sample_0[:35].replace("\n", " ")
    })
    print(f"Step    0/{max_iters} | Train Loss: {train_loss_0:.4f} (PPL: {ppl_train_0:6.2f}) | Val Loss: {val_loss_0:.4f} (PPL: {ppl_val_0:6.2f})")

    # Training iterations
    for it in range(1, max_iters + 1):
        iter_start = time.time()

        # Step 1: Sample batch
        X_batch, Y_batch = create_batches(train_data, batch_size=batch_size, block_size=block_size, rng=rng)

        # Step 2: Forward pass
        logits = model.forward(X_batch)

        # Step 3: Compute Loss
        loss = loss_fn.forward(logits, Y_batch)

        # Step 4: Backward pass
        grad_logits = loss_fn.backward()
        model.zero_grad()
        model.backward(grad_logits)

        # Step 5: Gradient clipping & optimizer update
        grad_norm = optimizer.clip_grad_norm(max_norm=grad_clip)
        optimizer.step()

        # Evaluation milestone
        if it % eval_interval == 0 or it == max_iters:
            total_elapsed = time.time() - start_time
            val_loss = estimate_loss(model, loss_fn, val_data, batch_size, block_size, rng=rng)
            train_loss = estimate_loss(model, loss_fn, train_data, batch_size, block_size, rng=rng)
            ppl_train = float(np.exp(min(train_loss, 20.0)))
            ppl_val = float(np.exp(min(val_loss, 20.0)))

            sample = generate(model, tokenizer, prompt="ROMEO:", max_new_tokens=40, temperature=0.8, seed=42)
            generation_milestones[it] = sample

            metrics_records.append({
                "Iteration": it,
                "Train_Loss": round(train_loss, 4),
                "Val_Loss": round(val_loss, 4),
                "Train_Perplexity": round(ppl_train, 2),
                "Val_Perplexity": round(ppl_val, 2),
                "Grad_Norm": round(grad_norm, 4),
                "Learning_Rate": learning_rate,
                "Elapsed_Time_Sec": round(total_elapsed, 2),
                "Sample_Snippet": sample[:35].replace("\n", " ")
            })

            print(
                f"Step {it:4d}/{max_iters} | "
                f"Train Loss: {train_loss:.4f} (PPL: {ppl_train:6.2f}) | "
                f"Val Loss: {val_loss:.4f} (PPL: {ppl_val:6.2f}) | "
                f"GradNorm: {grad_norm:.3f} | "
                f"Time: {total_elapsed:.1f}s"
            )

    # 6. Save metrics CSV for data analysis
    df_metrics = pd.DataFrame(metrics_records)
    metrics_csv_path = "/root/mini-transformer/data/training_metrics.csv"
    df_metrics.to_csv(metrics_csv_path, index=False)
    print(f"\nTraining completed in {time.time() - start_time:.1f}s!")
    print(f"Metrics saved to {metrics_csv_path}")

    # 7. Save model checkpoint weights and self-contained model bundle
    weights_dict = {}
    for name, p, _ in model.get_all_params_and_grads():
        weights_dict[name] = p
    np.savez("/root/mini-transformer/data/model_weights.npz", **weights_dict)
    print("Model weights saved to /root/mini-transformer/data/model_weights.npz")
    model.save("/root/mini-transformer/data/model_v03.npz", tokenizer=tokenizer)
    print("Self-contained model bundle saved to /root/mini-transformer/data/model_v03.npz")

    # 8. Generation samples at milestones
    print("\n[Tahap 6] Text Generation Progress across Milestones:")
    for step, text_gen in generation_milestones.items():
        print(f"\n--- [Iteration {step}] ---")
        print(text_gen)

    return model, tokenizer, df_metrics


if __name__ == "__main__":
    train()
