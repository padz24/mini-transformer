"""
Dataset Analysis and Character Frequency Profiling.
Uses pandas and standard statistical tools to profile the text corpus.
Produces data/char_freq.csv and statistical summaries for DATA_ANALYSIS_REPORT.md.
"""

import os
import math
import pandas as pd
import numpy as np


def analyze_dataset(input_path: str, output_csv: str):
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    total_chars = len(text)
    unique_chars = sorted(list(set(text)))
    vocab_size = len(unique_chars)

    # Character frequency counts
    char_counts = {}
    for ch in text:
        char_counts[ch] = char_counts.get(ch, 0) + 1

    # Shannon Entropy calculation: H = - sum(p * log2(p))
    entropy = 0.0
    for count in char_counts.values():
        p = count / total_chars
        entropy -= p * math.log2(p)

    # Sort characters by frequency descending
    sorted_chars = sorted(char_counts.items(), key=lambda x: x[1], reverse=True)

    rows = []
    cum_count = 0
    for rank, (ch, count) in enumerate(sorted_chars, start=1):
        cum_count += count
        pct = (count / total_chars) * 100.0
        cum_pct = (cum_count / total_chars) * 100.0
        # Human-readable representation
        if ch == "\n":
            ch_repr = "\\n (newline)"
        elif ch == " ":
            ch_repr = "' ' (space)"
        elif ch == "\t":
            ch_repr = "\\t (tab)"
        else:
            ch_repr = ch

        rows.append({
            "Rank": rank,
            "Character": ch,
            "Representation": ch_repr,
            "Count": count,
            "Percentage": round(pct, 4),
            "Cumulative_Percentage": round(cum_pct, 4),
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Dataset Analysis completed:")
    print(f"  - Total Characters: {total_chars:,}")
    print(f"  - Vocabulary Size: {vocab_size}")
    print(f"  - Shannon Entropy: {entropy:.4f} bits/character")
    print(f"  - Saved frequency table to {output_csv}")
    return df, total_chars, vocab_size, entropy


if __name__ == "__main__":
    input_txt = "/root/mini-transformer/data/input.txt"
    output_csv = "/root/mini-transformer/data/char_freq.csv"
    analyze_dataset(input_txt, output_csv)
