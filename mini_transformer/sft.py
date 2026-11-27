"""
Supervised Fine-Tuning (SFT) & ChatML formatting utilities for mini-transformer.
Part of Milestone 1 (Tokenizer & SFT) for v0.5.0.

Provides:
- DEFAULT_CHATML_SPECIAL_TOKENS: Canonical ChatML special token markers.
- format_chatml: Multi-turn ChatML prompt formatter with role validation.
- create_sft_dataset: Tokenizes dialogues and produces inputs, shifted targets, and assistant loss masks.
- prepare_sft_example: Formats a single conversation dialogue into an SFT example dict.
- train_sft: SFT instruction-tuning demonstration loop with loss decrease verification.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.model import MiniTransformer
from mini_transformer.optimizer import Adam

DEFAULT_CHATML_SPECIAL_TOKENS = [
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|endoftext|>",
]


def format_chatml(
    messages: List[Dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    """
    Formats a multi-turn conversation into canonical ChatML prompt string.

    Args:
        messages: List of dicts with 'role' ('system', 'user', 'assistant') and 'content'.
        add_generation_prompt: If True, appends '<|assistant|>\\n' for generation.

    Returns:
        Formatted ChatML string.
    """
    valid_roles = {"system", "user", "assistant"}
    if not isinstance(messages, (list, tuple)):
        raise TypeError(f"messages must be a list of dicts, got {type(messages).__name__}")

    pieces = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise TypeError(f"Message {i} must be a dict, got {type(msg).__name__}")
        if "role" not in msg or "content" not in msg:
            raise KeyError(f"Message {i} must contain 'role' and 'content' keys")
        role = msg["role"]
        if role not in valid_roles:
            raise ValueError(f"Invalid role '{role}' in message {i}. Expected one of: {sorted(valid_roles)}")
        content = msg["content"]
        pieces.append(f"<|{role}|>\n{content}<|endoftext|>\n")

    text = "".join(pieces)
    if add_generation_prompt:
        text += "<|assistant|>\n"
    return text


def _to_token_list(toks: Any) -> List[int]:
    """Helper to ensure token sequence is a flat Python list of integers."""
    if isinstance(toks, np.ndarray):
        return toks.flatten().tolist()
    return [int(t) for t in toks]


def create_sft_dataset(
    conversations: Union[List[Dict[str, str]], List[List[Dict[str, str]]]],
    tokenizer: Any,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs autoregressive inputs, targets (shifted by 1), and loss mask.
    Loss mask is 1.0 strictly for assistant response tokens (<content> + <|endoftext|>),
    and 0.0 for system/user prompts, role formatting tags, and padding tokens.

    Args:
        conversations: A single conversation (List[Dict]) or multiple conversations (List[List[Dict]]).
        tokenizer: Trained BPETokenizer with special tokens registered.
        max_length: Optional maximum context length.
        pad_token_id: Padding token ID (defaults to <|endoftext|> ID or unk_token_id or 0).

    Returns:
        Tuple of (inputs, targets, mask) as np.ndarray arrays of shape (B, T).
    """
    if not conversations:
        raise ValueError("conversations cannot be empty")

    if isinstance(conversations[0], dict):
        conv_list: List[List[Dict[str, str]]] = [conversations]  # type: ignore
    else:
        conv_list = conversations  # type: ignore

    if pad_token_id is None:
        if hasattr(tokenizer, "endoftext_token_id") and tokenizer.endoftext_token_id is not None:
            pad_token_id = int(tokenizer.endoftext_token_id)
        elif hasattr(tokenizer, "inverse_vocab") and "<|endoftext|>" in tokenizer.inverse_vocab:
            pad_token_id = int(tokenizer.inverse_vocab["<|endoftext|>"])
        else:
            pad_token_id = getattr(tokenizer, "unk_token_id", 0) or 0

    processed_samples = []

    for conv in conv_list:
        tokens_all: List[int] = []
        masks_all: List[float] = []

        for msg in conv:
            role = msg["role"]
            content = msg["content"]

            if role == "assistant":
                # Prefix <|assistant|>\n (mask = 0)
                p_toks = _to_token_list(tokenizer.encode(f"<|{role}|>\n", allowed_special="all"))
                tokens_all.extend(p_toks)
                masks_all.extend([0.0] * len(p_toks))

                # Assistant content tokens (mask = 1)
                c_toks = _to_token_list(tokenizer.encode(content, allowed_special="all"))
                tokens_all.extend(c_toks)
                masks_all.extend([1.0] * len(c_toks))

                # Closing <|endoftext|> token (mask = 1)
                e_toks = _to_token_list(tokenizer.encode("<|endoftext|>", allowed_special="all"))
                tokens_all.extend(e_toks)
                masks_all.extend([1.0] * len(e_toks))

                # Suffix \n (mask = 0)
                s_toks = _to_token_list(tokenizer.encode("\n", allowed_special="all"))
                tokens_all.extend(s_toks)
                masks_all.extend([0.0] * len(s_toks))
            else:
                # System or User turns (mask = 0)
                m_toks = _to_token_list(tokenizer.encode(f"<|{role}|>\n{content}<|endoftext|>\n", allowed_special="all"))
                tokens_all.extend(m_toks)
                masks_all.extend([0.0] * len(m_toks))

        if len(tokens_all) < 2:
            continue

        # Shift by 1 for next-token prediction
        inp_ids = tokens_all[:-1]
        tgt_ids = tokens_all[1:]
        loss_m = masks_all[1:]

        if max_length is not None:
            inp_ids = inp_ids[:max_length]
            tgt_ids = tgt_ids[:max_length]
            loss_m = loss_m[:max_length]

        processed_samples.append((inp_ids, tgt_ids, loss_m))

    if not processed_samples:
        raise ValueError("No valid sequences produced from conversations")

    B = len(processed_samples)
    T = max(len(s[0]) for s in processed_samples)
    if max_length is not None:
        T = min(T, max_length)

    batch_inputs = np.full((B, T), fill_value=pad_token_id, dtype=np.int64)
    batch_targets = np.full((B, T), fill_value=pad_token_id, dtype=np.int64)
    batch_mask = np.zeros((B, T), dtype=np.float32)

    for b, (inp, tgt, m) in enumerate(processed_samples):
        L = min(len(inp), T)
        batch_inputs[b, :L] = inp[:L]
        batch_targets[b, :L] = tgt[:L]
        batch_mask[b, :L] = m[:L]

    return batch_inputs, batch_targets, batch_mask


def prepare_sft_example(
    messages: List[Dict[str, str]],
    tokenizer: Any,
    max_seq_len: Optional[int] = None,
    pad_token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Constructs an SFT training example dictionary with input_ids, target_ids, and mask.
    Mask is 1.0 for assistant response tokens, 0.0 for prompt and scaffolding.

    Args:
        messages: List of message dictionaries representing conversation turns.
        tokenizer: Trained BPETokenizer with special tokens registered.
        max_seq_len: Optional maximum sequence length.
        pad_token_id: Optional padding token ID.

    Returns:
        Dictionary containing 'input_ids', 'target_ids', and 'mask' (1D numpy arrays).
    """
    inputs, targets, mask = create_sft_dataset(
        conversations=[messages],
        tokenizer=tokenizer,
        max_length=max_seq_len,
        pad_token_id=pad_token_id,
    )
    return {
        "input_ids": inputs[0],
        "target_ids": targets[0],
        "mask": mask[0],
    }


def train_sft(
    model: MiniTransformer,
    tokenizer: Any,
    conversations: Union[List[Dict[str, str]], List[List[Dict[str, str]]]],
    optimizer: Optional[Any] = None,
    num_steps: int = 25,
    lr: float = 1e-3,
    max_length: Optional[int] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Fine-tunes a MiniTransformer model on multi-turn ChatML dialogues using masked cross-entropy.
    Verifies that loss decreases over the training trajectory.

    Returns:
        Dictionary with initial_loss, final_loss, losses history, and loss_decreased flag.
    """
    effective_max_len = getattr(model, "block_size", 64)
    if max_length is not None:
        effective_max_len = min(effective_max_len, max_length)

    inputs, targets, mask = create_sft_dataset(
        conversations=conversations,
        tokenizer=tokenizer,
        max_length=effective_max_len,
    )

    if optimizer is None:
        optimizer = Adam(model.get_all_params_and_grads(), lr=lr)

    loss_fn = CrossEntropyLoss()
    losses: List[float] = []

    model.train()
    for step in range(num_steps):
        logits = model.forward(inputs)
        loss = loss_fn.forward(logits, targets, mask=mask)
        losses.append(float(loss))

        grad_logits = loss_fn.backward()
        model.zero_grad()
        model.backward(grad_logits)
        optimizer.step()

        if verbose:
            print(f"SFT Step {step + 1}/{num_steps} - Masked Loss: {loss:.4f}")

    initial_loss = losses[0]
    final_loss = losses[-1]
    reduction = (initial_loss - final_loss) / max(1e-12, initial_loss) * 100.0

    return {
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "losses": losses,
        "loss_decreased": bool(final_loss < initial_loss),
        "loss_reduction_pct": float(reduction),
        "num_steps": num_steps,
    }
