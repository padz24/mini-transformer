"""
Unit tests for Continuous In-Flight Batching and Dynamic Request Preemption.
Fulfills v0.9.0 Bagian 3 specification.
"""

import numpy as np
import pytest

from mini_transformer.continuous_batching import (
    SequenceGroup,
    SequenceStatus,
    DynamicPreemptionManager,
    ContinuousBatchScheduler,
)
from mini_transformer.paged_attention import PagedKVCache
from mini_transformer.model import MiniTransformer


def test_sequence_group_lifecycle():
    """Verify SequenceGroup tracks state transitions and token accumulation."""
    seq = SequenceGroup(
        seq_id="test_seq_1",
        prompt_tokens=[1, 2, 3],
        max_new_tokens=5,
        priority=10,
    )

    assert seq.status == SequenceStatus.WAITING
    assert seq.current_tokens == [1, 2, 3]
    assert seq.ttft_sec is None

    seq.status = SequenceStatus.RUNNING
    seq.output_tokens.append(10)
    assert seq.current_tokens == [1, 2, 3, 10]


def test_continuous_batch_scheduler_step_and_early_exit():
    """Verify newly arriving requests are dynamically scheduled and finished requests immediately free blocks."""
    model = MiniTransformer(
        vocab_size=50,
        block_size=32,
        n_layer=2,
        n_head=2,
        d_model=32,
        d_ff=64,
    )
    model.eval()

    paged_cache = PagedKVCache(num_blocks=20, block_size=4, n_kv_heads=2, d_k=16)
    scheduler = ContinuousBatchScheduler(model, paged_cache, max_batch_size=4)

    # Add 2 requests: req1 has short max_tokens=2, req2 has max_tokens=6
    req1 = scheduler.add_request(prompt_tokens=[1, 2], max_new_tokens=2, seq_id="req1")
    req2 = scheduler.add_request(prompt_tokens=[3, 4], max_new_tokens=6, seq_id="req2")

    # Step 1: both requests admitted and generate first token
    res1 = scheduler.step()
    assert res1["running_count"] == 2
    assert "req1" in res1["emitted_tokens"]
    assert "req2" in res1["emitted_tokens"]
    assert req1.status == SequenceStatus.RUNNING
    assert req2.status == SequenceStatus.RUNNING

    # Step 2: req1 reaches max_new_tokens=2 and finishes immediately freeing its blocks
    res2 = scheduler.step()
    assert req1.status == SequenceStatus.FINISHED
    assert req1 in scheduler.finished_sequences
    assert req2.status == SequenceStatus.RUNNING
    assert res2["running_count"] == 1  # Only req2 running now!

    # Step 3: dynamically add req3 while req2 is still running!
    req3 = scheduler.add_request(prompt_tokens=[5, 6], max_new_tokens=3, seq_id="req3")
    res3 = scheduler.step()
    assert res3["running_count"] == 2  # req2 and newly admitted req3!
    assert "req3" in res3["emitted_tokens"]


def test_dynamic_preemption_and_restoration():
    """Verify lower-priority sequence is preempted to cold buffer and restored without OOM."""
    model = MiniTransformer(
        vocab_size=50,
        block_size=32,
        n_layer=2,
        n_head=2,
        d_model=32,
        d_ff=64,
    )
    model.eval()

    # Very small physical memory pool: 4 blocks total, block_size=4
    paged_cache = PagedKVCache(num_blocks=4, block_size=4, n_kv_heads=2, d_k=16)
    preemption_mgr = DynamicPreemptionManager(watermark_free_blocks=0)
    scheduler = ContinuousBatchScheduler(
        model, paged_cache, max_batch_size=4, preemption_manager=preemption_mgr, default_eos_token_id=-1
    )

    # req_low has priority 1, req_high has priority 10
    # Both need 2 blocks for 5 tokens (4 prompt + 1 output)
    req_low = scheduler.add_request(prompt_tokens=[1, 2, 3], max_new_tokens=4, priority=1, seq_id="low")
    
    # Step 1: low priority runs
    scheduler.step()
    assert req_low.status == SequenceStatus.RUNNING

    # Add 2 more low priority requests to exhaust all 4 blocks!
    scheduler.add_request(prompt_tokens=[4, 5, 6], max_new_tokens=4, priority=1, seq_id="low2")
    scheduler.add_request(prompt_tokens=[7, 8, 9], max_new_tokens=4, priority=1, seq_id="low3")
    scheduler.step()

    # Now high priority arrives needing blocks when free blocks are 0!
    req_high = scheduler.add_request(prompt_tokens=[10, 11, 12], max_new_tokens=4, priority=10, seq_id="high")

    # Step: high priority should preempt a low priority sequence!
    scheduler.step()
    assert req_high.status == SequenceStatus.RUNNING
    assert any(s.status == SequenceStatus.PREEMPTED for s in [req_low] + scheduler.preempted_queue)
    assert preemption_mgr.total_preemptions >= 1

    # Run until complete: req_high finishes, freeing blocks, then preempted sequences are restored!
    scheduler.run_until_complete(max_steps=50)
    assert req_high.status == SequenceStatus.FINISHED
    assert preemption_mgr.total_restorations >= 1
    assert scheduler.oom_count == 0


def test_metrics_computation():
    """Verify scheduler computes aggregate TTFT, latency, and throughput metrics."""
    model = MiniTransformer(vocab_size=30, block_size=16, n_layer=1, n_head=1, d_model=16, d_ff=32)
    model.eval()
    paged_cache = PagedKVCache(num_blocks=10, block_size=4, n_kv_heads=1, d_k=16)
    scheduler = ContinuousBatchScheduler(model, paged_cache, max_batch_size=2, default_eos_token_id=-1)

    scheduler.add_request([1, 2], max_new_tokens=3)
    scheduler.add_request([3, 4], max_new_tokens=3)
    scheduler.run_until_complete()

    metrics = scheduler.get_metrics()
    assert metrics["total_requests"] == 2
    assert metrics["total_tokens_generated"] == 6
    assert metrics["avg_ttft_ms"] >= 0.0
    assert metrics["oom_count"] == 0
