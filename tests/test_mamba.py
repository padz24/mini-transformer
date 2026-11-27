"""
Unit tests for Selective State Space Model (Mamba) in pure NumPy.
Verifies Causal Convolution, Selective SSM Recurrence, O(1) Memory Step Inference, and Hybrid Topology.
"""

import pytest
import numpy as np

from mini_transformer.mamba import (
    MambaConfig,
    CausalConv1D,
    SelectiveSSM,
    MambaBlock,
    HybridMambaTransformer,
)


def test_mamba_config_defaults():
    cfg = MambaConfig(d_model=128)
    assert cfg.d_model == 128
    assert cfg.d_state == 16
    assert cfg.d_conv == 4
    assert cfg.expand == 2
    assert cfg.d_inner == 256
    assert cfg.dt_rank == 8


def test_causal_conv1d_forward_and_step_equivalence():
    conv = CausalConv1D(channels=32, kernel_size=4, bias=True, seed=42)
    B, L, D = 2, 8, 32
    X = np.random.randn(B, L, D).astype(np.float32)

    # Full sequence forward
    Y_seq = conv.forward(X)
    assert Y_seq.shape == (B, L, D)

    # Step-by-step equivalence
    Y_step_list = []
    state = None
    for t in range(L):
        x_t = X[:, t, :]
        y_t, state = conv.step(x_t, state)
        Y_step_list.append(y_t)
    Y_step = np.stack(Y_step_list, axis=1)

    np.testing.assert_allclose(Y_seq, Y_step, atol=1e-5)


def test_selective_ssm_forward_and_step_equivalence():
    d_inner = 32
    d_state = 8
    dt_rank = 4
    ssm = SelectiveSSM(d_inner=d_inner, d_state=d_state, dt_rank=dt_rank, seed=42)

    B, L = 2, 6
    U = np.random.randn(B, L, d_inner).astype(np.float32)

    # Sequence forward
    Y_seq = ssm.forward(U)
    assert Y_seq.shape == (B, L, d_inner)

    # Step-by-step
    Y_step_list = []
    ssm_state = None
    for t in range(L):
        u_t = U[:, t, :]
        y_t, ssm_state = ssm.step(u_t, ssm_state)
        Y_step_list.append(y_t)
    Y_step = np.stack(Y_step_list, axis=1)

    np.testing.assert_allclose(Y_seq, Y_step, atol=1e-5)


def test_mamba_block_forward_and_step_equivalence():
    cfg = MambaConfig(d_model=32, d_state=8, d_conv=3, expand=2)
    mamba = MambaBlock(cfg, seed=42)

    B, L = 2, 5
    X = np.random.randn(B, L, 32).astype(np.float32)

    # Full forward
    Out_seq = mamba.forward(X)
    assert Out_seq.shape == (B, L, 32)

    # Step-by-step
    Out_step_list = []
    cache = None
    for t in range(L):
        x_t = X[:, t, :]
        out_t, cache = mamba.step(x_t, cache)
        Out_step_list.append(out_t)
    Out_step = np.stack(Out_step_list, axis=1)

    np.testing.assert_allclose(Out_seq, Out_step, atol=1e-4)


def test_mamba_block_o1_constant_memory():
    cfg = MambaConfig(d_model=32, d_state=8, d_conv=4, expand=2)
    mamba = MambaBlock(cfg, seed=42)

    # Simulate 50 sequential generation steps
    B = 1
    cache = None
    state_sizes = []

    for t in range(50):
        x_t = np.random.randn(B, 32).astype(np.float32)
        out_t, cache = mamba.step(x_t, cache)
        # Measure total memory in bytes of the cache
        mem_bytes = cache["conv_state"].nbytes + cache["ssm_state"].nbytes
        state_sizes.append(mem_bytes)

    # Memory state MUST be strictly constant across all 50 generation steps (O(1))
    assert len(set(state_sizes)) == 1
    assert state_sizes[0] == (B * 64 * 3 * 4 + B * 64 * 8 * 4)  # 64 channels * 3 conv float32 + 64 * 8 ssm float32


def test_hybrid_mamba_transformer():
    hybrid = HybridMambaTransformer(d_model=32, num_layers=4, mamba_ratio=3, d_state=8, seed=42)
    assert hybrid.layer_types == ["mamba", "mamba", "mamba", "attention"]

    X = np.random.randn(2, 8, 32).astype(np.float32)
    out0 = hybrid.forward_mamba_layer(0, X)
    assert out0.shape == X.shape

    # Step on Mamba layer
    x_t = X[:, 0, :]
    step_out, cache = hybrid.step_mamba_layer(0, x_t)
    assert step_out.shape == (2, 32)
    assert "conv_state" in cache and "ssm_state" in cache
