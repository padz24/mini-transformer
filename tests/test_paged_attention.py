"""
Unit and integration tests for PagedAttention and BlockManager (v0.8.0).
Pure NumPy verification of memory fragmentation, prefix caching, and non-contiguous attention.
"""

import numpy as np
import pytest

from mini_transformer.paged_attention import BlockManager, PagedKVCache


def test_block_manager_allocation_and_free():
    bm = BlockManager(num_blocks=16, block_size=16, enable_prefix_caching=True)
    assert bm.free_block_count == 16
    assert bm.allocated_block_count == 0

    # Allocate sequence
    seq1_blocks = bm.allocate_sequence("req-1", prompt_tokens=list(range(20)))
    # 20 tokens with block_size=16 requires 2 blocks
    assert len(seq1_blocks) == 2
    assert bm.get_seq_length("req-1") == 20
    assert bm.free_block_count == 14
    assert bm.allocated_block_count == 2

    # Free sequence
    bm.free_sequence("req-1")
    assert bm.free_block_count == 16
    assert bm.allocated_block_count == 0


def test_prefix_caching_deduplication():
    bm = BlockManager(num_blocks=16, block_size=16, enable_prefix_caching=True)

    # Common system prompt: 32 tokens (exactly 2 blocks)
    sys_prompt = [42] * 32

    # Client 1 allocates with system prompt
    tbl1 = bm.allocate_sequence("client-1", prompt_tokens=sys_prompt)
    assert len(tbl1) == 2
    assert bm.allocated_block_count == 2

    # Client 2 allocates identical system prompt
    tbl2 = bm.allocate_sequence("client-2", prompt_tokens=sys_prompt)
    assert len(tbl2) == 2

    # Because of prefix caching, the physical block IDs should match!
    assert tbl1 == tbl2
    assert bm.ref_counts[tbl1[0]] == 2
    assert bm.ref_counts[tbl1[1]] == 2
    # Allocated physical blocks remain 2 instead of 4!
    assert bm.allocated_block_count == 2

    # Free client 1: blocks still retained by client 2
    bm.free_sequence("client-1")
    assert bm.ref_counts[tbl2[0]] == 1
    assert bm.allocated_block_count == 2

    # Free client 2: physical blocks now fully returned to free list
    bm.free_sequence("client-2")
    assert bm.free_block_count == 16


def test_internal_fragmentation_reduction():
    bm = BlockManager(num_blocks=64, block_size=16, enable_prefix_caching=False)

    # 4 concurrent short sequences: lengths 25, 30, 18, 40 (total 113 tokens)
    seqs = {"s1": 25, "s2": 30, "s3": 18, "s4": 40}
    for sid, l in seqs.items():
        bm.allocate_sequence(sid, prompt_tokens=list(range(l)))

    frag_stats = bm.compute_fragmentation()
    # In a static 2048-token buffer per sequence, 4 * 2048 = 8192 tokens allocated for 113 tokens (98.6% fragmentation!)
    # In PagedAttention with block_size=16:
    # s1(25)->2 blocks(32), s2(30)->2 blocks(32), s3(18)->2 blocks(32), s4(40)->3 blocks(48)
    # Total allocated capacity = (2+2+2+3)*16 = 144 slots. Wasted = 144 - 113 = 31 slots.
    # Fragmentation = 31/144 = 21.5%, saving >75-85% compared to static allocation!
    assert frag_stats["internal_fragmentation_pct"] < 30.0
    assert frag_stats["memory_utilization_pct"] > 70.0


def test_paged_kv_cache_read_write_and_attention():
    np.random.seed(42)
    cache = PagedKVCache(num_blocks=32, block_size=16, n_kv_heads=2, d_k=8, dtype=np.float32)

    cache.manager.allocate_sequence("seq-A")

    # Generate 24 tokens of K and V
    k_data = np.random.randn(2, 24, 8).astype(np.float32)
    v_data = np.random.randn(2, 24, 8).astype(np.float32)

    cache.write_kv("seq-A", k_data, v_data)
    assert cache.manager.get_seq_length("seq-A") == 24

    # Gather back and check numerical exactness
    k_gathered, v_gathered = cache.get_sequence_kv("seq-A")
    np.testing.assert_allclose(k_gathered, k_data, atol=1e-6)
    np.testing.assert_allclose(v_gathered, v_data, atol=1e-6)

    # Run PagedAttention step
    query = np.random.randn(4, 8).astype(np.float32)  # 4 query heads (GQA 2:1)
    attn_out = cache.attention("seq-A", query, n_heads=4)
    assert attn_out.shape == (4, 8)
    assert np.all(np.isfinite(attn_out))
