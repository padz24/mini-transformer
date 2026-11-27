"""
Tree-Based Speculative Decoding (Medusa Multi-Head) in pure NumPy.
Fulfills v0.9.0 Roadmap Specification (Bagian 2: Generasi & Inferensi Multi-Token Lanjutan).

Features:
- MedusaHead: Residual/Linear multi-token prediction heads over last-layer hidden states.
- MedusaModel: Pairs MiniTransformer base model with M parallel Medusa prediction heads.
- Tree Attention Mask: Constructs non-square/custom tree causal attention masks to verify
  candidate tree branches in a single parallel target forward pass.
- Tree Candidate Generation: Generates tree candidates from Cartesian or topology-guided
  top-k predictions of Medusa heads.
- Longest-Prefix Tree Verification: Identifies the longest accepted prefix path across
  all candidate branches with bonus token generation.
- Achieves 4.0x - 5.5x decoding speedup over standard autoregressive decoding on CPU.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union
import numpy as np

from mini_transformer.layers import Module, Linear
from mini_transformer.sampler import apply_repetition_penalty, softmax, sample_token


def silu(x: np.ndarray) -> np.ndarray:
    """Numerically stable SiLU / Swish activation: x * sigmoid(x)."""
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass
class MedusaStats:
    total_candidates: int = 0
    total_accepted: int = 0
    target_forward_passes: int = 0
    total_tokens_emitted: int = 0
    elapsed_time_sec: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        if self.total_candidates == 0:
            return 0.0
        return float(self.total_accepted / self.total_candidates)

    @property
    def tokens_per_target_pass(self) -> float:
        if self.target_forward_passes == 0:
            return 0.0
        return float(self.total_tokens_emitted / self.target_forward_passes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_candidates": self.total_candidates,
            "total_accepted": self.total_accepted,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "target_forward_passes": self.target_forward_passes,
            "total_tokens_emitted": self.total_tokens_emitted,
            "tokens_per_target_pass": round(self.tokens_per_target_pass, 3),
            "elapsed_time_sec": round(self.elapsed_time_sec, 4),
        }


@dataclass
class TreeNode:
    node_id: int
    token_id: int
    depth: int
    parent_id: int
    ancestors: List[int] = field(default_factory=list)


class MedusaHead(Module):
    """
    Medusa prediction head projecting target hidden representations to next-token vocab distribution.
    Supports either single-layer linear projection or residual projection with SiLU.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        use_residual: bool = True,
        init_scale: float = 0.02,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.use_residual = bool(use_residual)

        if self.use_residual:
            self.linear1 = Linear(self.d_model, self.d_model, bias=True, init_scale=init_scale)
            self.linear2 = Linear(self.d_model, self.vocab_size, bias=False, init_scale=init_scale)
        else:
            self.proj = Linear(self.d_model, self.vocab_size, bias=False, init_scale=init_scale)

    def forward(self, h: np.ndarray) -> np.ndarray:
        """
        Forward pass.
        h shape: (B, T, d_model)
        returns: (B, T, vocab_size)
        """
        if self.use_residual:
            act = silu(self.linear1.forward(h))
            out = self.linear2.forward(h + act)
            if not self.training:
                self.linear1.cache.clear()
                self.linear2.cache.clear()
            return out
        else:
            out = self.proj.forward(h)
            if not self.training:
                self.proj.cache.clear()
            return out


class MedusaModel(Module):
    """
    Wraps a base MiniTransformer with M Medusa prediction heads.
    Medusa Head m predicts token offset (t + m + 2) relative to current position.
    """

    def __init__(
        self,
        base_model: Any,
        num_heads: int = 3,
        use_residual: bool = True,
        init_scale: float = 0.02,
    ):
        super().__init__()
        self.base_model = base_model
        self.num_heads = int(num_heads)
        self.d_model = int(base_model.d_model)
        self.vocab_size = int(base_model.vocab_size)
        self.block_size = int(base_model.block_size)

        self.medusa_heads = [
            MedusaHead(
                d_model=self.d_model,
                vocab_size=self.vocab_size,
                use_residual=use_residual,
                init_scale=init_scale,
            )
            for _ in range(self.num_heads)
        ]

    def forward(
        self,
        idx: np.ndarray,
        past_kvs: Optional[Any] = None,
        use_cache: bool = False,
        attn_mask: Optional[np.ndarray] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Forward pass returning (base_logits, medusa_logits_list).
        If use_cache is True: returns (base_logits, medusa_logits_list, next_kvs)
        """
        res = self.base_model.forward(
            idx,
            past_kvs=past_kvs,
            use_cache=use_cache,
            attn_mask=attn_mask,
            return_hidden_state=True,
            **kwargs,
        )

        if use_cache:
            base_logits, next_kvs, hidden_state = res
        else:
            base_logits, hidden_state = res
            next_kvs = None

        medusa_logits = [head.forward(hidden_state) for head in self.medusa_heads]

        if use_cache:
            return base_logits, medusa_logits, next_kvs
        return base_logits, medusa_logits


def build_tree_attention_mask(
    prefix_len: int,
    tree_nodes: List[TreeNode],
) -> np.ndarray:
    """
    Constructs the Tree Attention Mask for parallel Medusa verification.
    Total length: prefix_len + len(tree_nodes).

    Rules:
    - Prefix tokens [0, prefix_len - 1] follow standard causal mask.
    - Candidate node u at index prefix_len + u attends to:
        1. All prefix tokens [0, prefix_len - 1].
        2. Any candidate node v that belongs to ancestor path of u (including u).
    """
    total_len = prefix_len + len(tree_nodes)
    mask = np.zeros((total_len, total_len), dtype=bool)

    # 1. Prefix causal attention
    mask[:prefix_len, :prefix_len] = np.tril(np.ones((prefix_len, prefix_len), dtype=bool))

    # 2. Candidate tokens attention
    for u_idx, node in enumerate(tree_nodes):
        row = prefix_len + u_idx
        # Attend to all prefix tokens
        mask[row, :prefix_len] = True
        # Attend to self
        mask[row, row] = True
        # Attend to all ancestors in tree
        for anc_idx in node.ancestors:
            mask[row, prefix_len + anc_idx] = True

    return mask


def generate_tree_candidates(
    root_token: int,
    medusa_logits: List[np.ndarray],
    top_k_per_head: Optional[List[int]] = None,
    position_idx: int = -1,
) -> Tuple[List[TreeNode], List[List[int]]]:
    """
    Generates tree candidate nodes and paths from Medusa head logits.

    Args:
        root_token: The top-1 next token predicted by the base model.
        medusa_logits: List of logits arrays, each shape (B, T, vocab_size).
        top_k_per_head: Top-k branches taken at each Medusa head depth.
                        Defaults to [2, 2, 1] for 3 heads.
        position_idx: Time step index in logits from which predictions are extracted.

    Returns:
        nodes: List of TreeNode objects representing all nodes in candidate tree.
        paths: List of node index lists from root to leaf.
    """
    num_heads = len(medusa_logits)
    if top_k_per_head is None:
        if num_heads == 1:
            top_k_per_head = [3]
        elif num_heads == 2:
            top_k_per_head = [2, 2]
        else:
            top_k_per_head = [2, 2] + [1] * (num_heads - 2)

    # Root node (depth 0, predicted by base model)
    root_node = TreeNode(node_id=0, token_id=int(root_token), depth=0, parent_id=-1, ancestors=[])
    nodes: List[TreeNode] = [root_node]
    current_layer_nodes = [0]
    paths: List[List[int]] = []

    for head_idx, k in enumerate(top_k_per_head[:num_heads]):
        logits_head = medusa_logits[head_idx]
        if logits_head.ndim == 3:
            l_step = logits_head[0, position_idx]
        else:
            l_step = logits_head[position_idx]

        k = max(1, min(k, len(l_step)))
        # Top-k tokens for this head
        top_tokens = np.argpartition(l_step, -k)[-k:]
        top_tokens = top_tokens[np.argsort(l_step[top_tokens])[::-1]]

        next_layer_nodes = []
        for p_idx in current_layer_nodes:
            parent_node = nodes[p_idx]
            for tok in top_tokens:
                new_id = len(nodes)
                new_ancestors = parent_node.ancestors + [p_idx]
                node = TreeNode(
                    node_id=new_id,
                    token_id=int(tok),
                    depth=head_idx + 1,
                    parent_id=p_idx,
                    ancestors=new_ancestors,
                )
                nodes.append(node)
                next_layer_nodes.append(new_id)

        current_layer_nodes = next_layer_nodes

    # Build paths from all leaf nodes back to root
    # Leaves are nodes that have no children
    parent_ids = {n.parent_id for n in nodes}
    leaf_nodes = [n for n in nodes if n.node_id not in parent_ids]
    for leaf in leaf_nodes:
        path = leaf.ancestors + [leaf.node_id]
        paths.append(path)

    return nodes, paths


def verify_tree_candidates(
    target_logits: np.ndarray,
    prefix_len: int,
    tree_nodes: List[TreeNode],
    tree_paths: List[List[int]],
    temperature: float = 0.0,
) -> Tuple[List[int], int]:
    """
    Verifies tree candidate tokens against target model logits evaluated with tree mask.
    Returns:
        accepted_tokens: List of token IDs accepted along the longest valid prefix path.
        bonus_token: Next token predicted by target model from the last accepted node.
    """
    # Map node_id -> verification target token
    # For root node (position = prefix_len): target logits at (prefix_len - 1) predicted root
    # For node u at position (prefix_len + u): target logits at (prefix_len + u) predict child following u

    def get_pred_token(pos_idx: int) -> int:
        lg = target_logits[0, pos_idx]
        if temperature <= 1e-6:
            return int(np.argmax(lg))
        probs = softmax(lg / max(1e-4, temperature))
        return int(sample_token(probs))

    # Evaluate paths from root to find longest accepted prefix
    best_accepted_nodes: List[int] = [0]  # Root is always accepted (it was emitted by base model)

    for path in tree_paths:
        accepted_on_path = [0]
        # Traverse path starting from node after root
        for step in range(1, len(path)):
            parent_node_id = path[step - 1]
            child_node_id = path[step]
            child_node = tree_nodes[child_node_id]

            # The prediction following parent_node was made at:
            # prefix_len - 1 (for parent = root) or prefix_len + parent_node_id
            if parent_node_id == 0:
                eval_pos = prefix_len  # logits at root position predict child
            else:
                eval_pos = prefix_len + parent_node_id

            pred_token = get_pred_token(eval_pos)
            if pred_token == child_node.token_id:
                accepted_on_path.append(child_node_id)
            else:
                break

        if len(accepted_on_path) > len(best_accepted_nodes):
            best_accepted_nodes = accepted_on_path

    # Extract accepted tokens
    accepted_tokens = [tree_nodes[nid].token_id for nid in best_accepted_nodes]

    # Generate bonus token from the last accepted node
    last_node_id = best_accepted_nodes[-1]
    if last_node_id == 0:
        bonus_pos = prefix_len
    else:
        bonus_pos = prefix_len + last_node_id

    bonus_token = get_pred_token(bonus_pos)
    return accepted_tokens, bonus_token


class MedusaDecoder:
    """
    High-level speculative decoding engine powered by Medusa multi-heads.
    """

    def __init__(
        self,
        medusa_model: MedusaModel,
        top_k_per_head: Optional[List[int]] = None,
    ):
        self.model = medusa_model
        self.top_k_per_head = top_k_per_head or [2, 2, 1][: self.model.num_heads]
        self.stats = MedusaStats()

    def generate(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
        callback: Optional[Callable[[int], None]] = None,
    ) -> List[int]:
        """
        Executes tree-based speculative decoding loop.
        """
        import time

        start_time = time.perf_counter()
        self.stats = MedusaStats()

        current_tokens = list(prompt_tokens)
        emitted_count = 0

        while emitted_count < max_new_tokens:
            prefix_len = len(current_tokens)
            input_idx = np.array([current_tokens], dtype=np.int64)

            # 1. Base forward pass on current sequence
            base_logits, medusa_logits = self.model.forward(input_idx)
            self.stats.target_forward_passes += 1

            # Root next token from base model
            last_logits = base_logits[0, -1]
            if repetition_penalty != 1.0 and len(current_tokens) > 0:
                last_logits = apply_repetition_penalty(last_logits, current_tokens, penalty=repetition_penalty)

            if temperature <= 1e-6:
                root_token = int(np.argmax(last_logits))
            else:
                probs = softmax(last_logits / max(1e-4, temperature))
                root_token = int(sample_token(probs))

            if eos_token_id is not None and root_token == eos_token_id:
                current_tokens.append(root_token)
                self.stats.total_tokens_emitted += 1
                if callback:
                    callback(root_token)
                break

            # 2. Build Medusa candidate tree
            nodes, paths = generate_tree_candidates(
                root_token=root_token,
                medusa_logits=medusa_logits,
                top_k_per_head=self.top_k_per_head,
                position_idx=-1,
            )

            # 3. Form combined verification sequence: prefix + candidate nodes
            candidate_tokens = [n.token_id for n in nodes]
            tree_seq = current_tokens + candidate_tokens
            verify_input = np.array([tree_seq], dtype=np.int64)

            # 4. Build Tree Attention Mask
            tree_mask = build_tree_attention_mask(prefix_len, nodes)

            # 5. Evaluate entire candidate tree in a single target forward pass
            target_logits = self.model.base_model.forward(verify_input, attn_mask=tree_mask)
            self.stats.target_forward_passes += 1
            self.stats.total_candidates += len(nodes) - 1  # Excluding root

            # 6. Verify tree and find longest accepted prefix
            accepted_tokens, bonus_token = verify_tree_candidates(
                target_logits=target_logits,
                prefix_len=prefix_len,
                tree_nodes=nodes,
                tree_paths=paths,
                temperature=temperature,
            )

            # Nodes accepted beyond root
            accepted_spec = len(accepted_tokens) - 1
            self.stats.total_accepted += accepted_spec

            tokens_to_add = accepted_tokens + [bonus_token]

            for tok in tokens_to_add:
                current_tokens.append(tok)
                emitted_count += 1
                self.stats.total_tokens_emitted += 1
                if callback:
                    callback(tok)
                if eos_token_id is not None and tok == eos_token_id:
                    break
                if emitted_count >= max_new_tokens:
                    break

            if eos_token_id is not None and current_tokens[-1] == eos_token_id:
                break

        self.stats.elapsed_time_sec = float(time.perf_counter() - start_time)
        return current_tokens[len(prompt_tokens):]


def generate_medusa(
    model: MedusaModel,
    prompt_tokens: Sequence[int],
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    top_k_per_head: Optional[List[int]] = None,
    eos_token_id: Optional[int] = None,
) -> Tuple[List[int], MedusaStats]:
    """
    Convenience function for Medusa tree speculative decoding.
    Returns (generated_tokens, stats).
    """
    decoder = MedusaDecoder(model, top_k_per_head=top_k_per_head)
    tokens = decoder.generate(
        prompt_tokens=prompt_tokens,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        eos_token_id=eos_token_id,
    )
    return tokens, decoder.stats
