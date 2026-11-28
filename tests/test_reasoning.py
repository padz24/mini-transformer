"""
Unit tests for DeepSeek-R1 CoT Reasoning Engine, ProcessRewardModel (PRM),
and Tree-of-Thoughts / Best-of-N search in pure NumPy.
"""

import pytest
import numpy as np
from mini_transformer.reasoning import (
    ThinkingBudgetConfig,
    ProcessRewardModel,
    TreeOfThoughtsSearch,
    BestOfNReasoning,
    CoTReasoningEngine,
)


def test_thinking_budget_config():
    cfg = ThinkingBudgetConfig(min_thinking_tokens=32, max_thinking_tokens=256)
    assert cfg.min_thinking_tokens == 32
    assert cfg.max_thinking_tokens == 256
    assert cfg.think_start_token == "<think>"
    assert cfg.think_end_token == "</think>"


def test_process_reward_model_scoring():
    prm = ProcessRewardModel()

    # Step with strong deduction and self-reflection
    good_step = "Step 2: Calculate intermediate derivative. Wait, let's verify if boundary condition holds. Therefore, result is consistent."
    score_good = prm.score_step(good_step)

    # Degenerate / unverified step
    bad_step = "obviously"
    score_bad = prm.score_step(bad_step)

    # Empty / too short step
    short_step = "ok"
    score_short = prm.score_step(short_step)

    assert score_good > score_bad, f"Expected good step ({score_good}) > bad step ({score_bad})"
    assert score_good > score_short
    assert score_good >= 0.70, f"Expected score_good >= 0.70, got {score_good}"


def test_trajectory_scoring():
    prm = ProcessRewardModel()
    trajectory = [
        "Step 1: Understand problem requirements and establish hypotheses.",
        "Step 2: Compute initial state. Wait, let me check for signs of error. Correction verified.",
        "Step 3: Consequently, we reach the final verified conclusion.",
    ]
    step_scores, overall = prm.score_trajectory(trajectory)
    assert len(step_scores) == 3
    assert all(s > 0.0 for s in step_scores)
    assert overall > 0.60


def test_best_of_n_selection():
    prm = ProcessRewardModel()
    bon = BestOfNReasoning(prm=prm)

    trajectories = [
        ["obviously", "done"],
        [
            "Step 1: Parse question carefully.",
            "Step 2: Wait, let's verify the edge cases. Everything checked.",
            "Step 3: Therefore, deduction is confirmed sound.",
        ],
        ["random thoughts without direction", "end"],
    ]

    best_traj, scores, overall, idx = bon.select_best(trajectories)
    assert idx == 1, f"Expected trajectory 1 to be best, got {idx}"
    assert overall > 0.65


def test_tree_of_thoughts_pruning():
    prm = ProcessRewardModel()
    tot = TreeOfThoughtsSearch(prm=prm, branch_factor=2, max_depth=3, pruning_threshold=0.35)

    def step_generator(prompt, current_path, branch_k):
        return [
            f"Step {len(current_path)+1}: Deduce property; wait, let's verify boundary terms.",
            "invalid",  # this should be pruned
        ]

    res = tot.search("Solve algebraic equation", step_generator)
    assert "best_path" in res
    assert "best_score" in res
    assert res["total_nodes_pruned"] > 0
    assert len(res["best_path"]) > 0


def test_cot_reasoning_engine_e2e():
    cfg = ThinkingBudgetConfig(min_thinking_tokens=10, max_thinking_tokens=100)
    engine = CoTReasoningEngine(config=cfg)

    # CoT mode
    out_cot = engine.generate("Analisis kestabilan gradien Transformer", mode="cot")
    assert "<think>" in out_cot["full_output"]
    assert "</think>" in out_cot["full_output"]
    assert out_cot["thinking_token_count"] >= 10
    assert out_cot["avg_prm_score"] > 0.5

    # ToT mode
    out_tot = engine.generate("Optimasi alokasi KV-Cache", mode="tot")
    assert out_tot["mode"] == "tot"
    assert len(out_tot["thinking_steps"]) > 0

    # Best-of-N mode
    out_bon = engine.generate("Strategi kompresi BitNet b1.58", mode="best_of_n", num_candidates=3)
    assert out_bon["mode"] == "best_of_n"
    assert out_bon["avg_prm_score"] > 0.5
