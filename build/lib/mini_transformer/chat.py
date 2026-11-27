"""
Interactive CLI Chat Interface for Mini-Transformer models.
Usage:
    python -m mini_transformer.chat --checkpoint data/model_v03.npz
    python -m mini_transformer.chat --checkpoint data/model_v03.npz --prompt "ROMEO:"
"""

import argparse
import collections.abc
import os
import sys
import types
import numpy as np

if not hasattr(types, "IteratorType"):
    types.IteratorType = collections.abc.Iterator

from mini_transformer.model import MiniTransformer
from mini_transformer.tokenizer import CharacterTokenizer, BPETokenizer
from mini_transformer.sampler import generate


def parse_args():
    parser = argparse.ArgumentParser(description="Mini-Transformer Interactive Chat CLI")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="data/model_v03.npz",
        help="Path to trained model checkpoint (.npz)",
    )
    parser.add_argument(
        "--vocab",
        type=str,
        default=None,
        help="Path to vocabulary file (JSON). If not specified, inferred from checkpoint or defaults.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Initial prompt or single text query for non-interactive generation.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=50,
        help="Maximum number of new tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (0.0 for greedy).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Top-k sampling cutoff.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Top-p (nucleus) sampling cutoff.",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Repetition penalty factor (1.0 = no penalty).",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        default=True,
        help="Enable token streaming (default: True).",
    )
    parser.add_argument(
        "--no-stream",
        action="store_false",
        dest="stream",
        help="Disable token streaming.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable KV-cache optimization during autoregressive generation.",
    )
    return parser.parse_args()


def load_model_and_tokenizer(checkpoint_path: str, vocab_path: str = None):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    # Try loading as self-contained bundle
    try:
        model, tokenizer = MiniTransformer.load_pretrained(checkpoint_path)
        if tokenizer is not None:
            model.eval()
            return model, tokenizer
    except Exception:
        pass

    # Fallback: load weights dict
    data = np.load(checkpoint_path, allow_pickle=True)
    # Determine tokenizer
    tokenizer = None
    if vocab_path and os.path.exists(vocab_path):
        try:
            tokenizer = BPETokenizer.load(vocab_path)
        except Exception:
            tokenizer = CharacterTokenizer.load(vocab_path)
    elif os.path.exists("data/vocab_bpe.json"):
        tokenizer = BPETokenizer.load("data/vocab_bpe.json")
    elif os.path.exists("data/vocab.json"):
        tokenizer = CharacterTokenizer.load("data/vocab.json")
    else:
        # Default fallback character tokenizer
        tokenizer = CharacterTokenizer(text="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789\n.,:;!?-")

    vocab_size = tokenizer.vocab_size
    model = MiniTransformer(
        vocab_size=vocab_size,
        block_size=data.get("block_size", 32),
        n_layer=data.get("n_layer", 2),
        n_head=data.get("n_head", 3),
        d_model=data.get("d_model", 48),
        d_ff=data.get("d_ff", 96),
        activation=str(data.get("activation", "relu")),
        norm_type=str(data.get("norm_type", "layernorm")),
        use_rope=bool(data.get("use_rope", False)),
        tie_weights=bool(data.get("tie_weights", False)),
    )
    model.eval()
    return model, tokenizer


def main():
    args = parse_args()
    try:
        model, tokenizer = load_model_and_tokenizer(args.checkpoint, args.vocab)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)

    use_cache = not args.no_cache

    # Non-interactive single query if --prompt provided
    if args.prompt is not None:
        prompt_text = args.prompt
        if args.stream:
            sys.stdout.write(prompt_text)
            sys.stdout.flush()
            gen = generate(
                model,
                tokenizer,
                prompt=prompt_text,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                use_cache=use_cache,
                stream=True,
            )
            for chunk in gen:
                sys.stdout.write(chunk)
                sys.stdout.flush()
            sys.stdout.write("\n")
            sys.stdout.flush()
        else:
            response = generate(
                model,
                tokenizer,
                prompt=prompt_text,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                use_cache=use_cache,
                stream=False,
            )
            print(response)
        return

    # Interactive chat loop or piped stdin
    print("=== Mini-Transformer Interactive Chat (v0.5.0) ===")
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Vocabulary size: {tokenizer.vocab_size} | KV-Cache: {use_cache}")
    print("Type your prompt and press Enter. Enter 'exit' or 'quit' to end session.\n")

    while True:
        try:
            if sys.stdin.isatty():
                sys.stdout.write("User: ")
                sys.stdout.flush()
            line = sys.stdin.readline()
            if not line:
                break
            prompt = line.strip()
            if not prompt:
                continue
            if prompt.lower() in ("exit", "quit", "q"):
                print("Exiting chat session.")
                break

            if args.stream:
                sys.stdout.write("Mini-Transformer: ")
                sys.stdout.flush()
                try:
                    gen = generate(
                        model,
                        tokenizer,
                        prompt=prompt,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        top_p=args.top_p,
                        repetition_penalty=args.repetition_penalty,
                        use_cache=use_cache,
                        stream=True,
                    )
                    for chunk in gen:
                        sys.stdout.write(chunk)
                        sys.stdout.flush()
                except KeyboardInterrupt:
                    sys.stdout.write("\n[Generation interrupted]")
                    sys.stdout.flush()
                sys.stdout.write("\n\n")
                sys.stdout.flush()
            else:
                response = generate(
                    model,
                    tokenizer,
                    prompt=prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    repetition_penalty=args.repetition_penalty,
                    use_cache=use_cache,
                    stream=False,
                )
                print(f"Mini-Transformer: {response}\n")

        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break


if __name__ == "__main__":
    main()
