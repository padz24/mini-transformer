"""
Unit tests for Native SIMD C-Kernel Generator and Fallback in pure NumPy.
Verifies C-source code generation, dynamic compilation/fallback, bit-exact parity, and server metrics endpoint.
"""

import pytest
import numpy as np
import http.client
import json

from mini_transformer.codegen import (
    CCodeGenerator,
    SIMDKernelManager,
    fast_bitnet_gemm,
    fast_paged_gather,
    get_simd_status,
)
from mini_transformer.server import ChatCompletionServer


def test_c_source_code_generation():
    src = CCodeGenerator.get_source_code()
    assert "bitnet_gemm_addition" in src
    assert "paged_gather_blocks" in src
    assert "#pragma GCC unroll" in src
    assert len(src) > 500


def test_simd_status_structure():
    status = get_simd_status()
    assert "backend" in status
    assert "compiler" in status
    assert "simd_avx2_capable" in status
    assert status["bit_exact_parity"] is True


def test_fast_bitnet_gemm_bit_exact_parity():
    # Test on multiple matrix shapes
    shapes = [
        (4, 32, 16),
        (8, 64, 32),
        (16, 128, 64),
    ]
    rng = np.random.RandomState(42)

    for M, K, N in shapes:
        X_int8 = rng.randint(-128, 127, size=(M, K), dtype=np.int8)
        W_ternary = rng.choice([-1, 0, 1], size=(K, N)).astype(np.int8)

        # Output from fast_bitnet_gemm
        Y_fast = fast_bitnet_gemm(X_int8, W_ternary)

        # Reference addition-only accumulation
        Y_ref = np.matmul(X_int8.astype(np.int32), W_ternary.astype(np.int32))

        assert Y_fast.dtype == np.int32
        assert Y_fast.shape == (M, N)
        np.testing.assert_array_equal(Y_fast, Y_ref)


def test_fast_paged_gather_bit_exact_parity():
    num_blocks = 8
    block_size = 4
    num_heads = 2
    head_dim = 8
    batch_size = 2
    max_blocks = 4

    rng = np.random.RandomState(42)
    k_cache = rng.randn(num_blocks, block_size, num_heads, head_dim).astype(np.float32)
    block_table = np.array([
        [0, 2, 4, -1],
        [1, 3, -1, -1],
    ], dtype=np.int32)
    seq_lens = np.array([10, 6], dtype=np.int32)

    gathered = fast_paged_gather(k_cache, block_table, seq_lens)
    assert gathered.shape == (batch_size, 10, num_heads, head_dim)

    # Validate manual extraction for sequence 0, token 5 (should be block 2, index 1)
    # Token 5: block_idx = 5 // 4 = 1 (block_table[0, 1] == 2), offset = 5 % 4 = 1
    expected_token = k_cache[2, 1]
    np.testing.assert_allclose(gathered[0, 5], expected_token)


def test_server_metrics_endpoint():
    server = ChatCompletionServer(host="127.0.0.1", port=0)
    server.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        conn.request("GET", "/v1/system/metrics")
        resp = conn.getresponse()
        assert resp.status == 200

        data = json.loads(resp.read().decode("utf-8"))
        assert data["version"] == "1.0.0"
        assert data["status"] == "operational"
        assert "moe_telemetry" in data
        assert data["moe_telemetry"]["active_compute_ratio"] == 0.25
        assert "mamba_ssm" in data
        assert "simd_acceleration" in data
        conn.close()
    finally:
        server.stop()
