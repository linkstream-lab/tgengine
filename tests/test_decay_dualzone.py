"""Unit tests for streaming temporal-decay quantization and dual-zone Triton cache."""

import numpy as np
import pytest
import torch

from tgengine.core.storage.decay_quantization import (
    decode_packed_torch,
    encode_rowwise_streaming,
    optimal_temporal_bit_allocation,
)
from tgengine.core.storage.dual_zone_cache import DualZoneLookaheadCache


@pytest.mark.parametrize("bits,max_rel_err", [(8, 0.02), (4, 0.16), (2, 0.42)])
def test_streaming_quantization_roundtrip(bits, max_rel_err):
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=(256, 128)).astype(np.float32)
    tbl = encode_rowwise_streaming(x, bits=bits)
    assert tbl.bits == bits
    assert tbl.dim == 128
    rec = decode_packed_torch(tbl.codes, tbl.scales, bits=bits).numpy()
    assert rec.shape == x.shape
    rmse = float(np.sqrt(np.mean((rec - x) ** 2)))
    assert rmse < max_rel_err
    expected_min_ratio = (32 / bits) * 0.90
    assert tbl.compression_ratio > expected_min_ratio


def test_optimal_temporal_bit_allocation_monotonic():
    dt = np.linspace(0.0, 6.0, 32)
    weights = np.exp(-0.8 * dt)
    bits = optimal_temporal_bit_allocation(weights, avg_bits=4.5, allowed_bits=(2, 4, 8))
    assert bits.mean() <= 4.5 + 1e-6
    # Recent slots must receive >= bits than oldest slots
    assert bits[:4].mean() > bits[-8:].mean()


@pytest.mark.parametrize("cold_bits", [4, 2])
def test_dual_zone_cache_exact_parity(cold_bits):
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(2000, 64)).astype(np.float32)
    hot_tbl = encode_rowwise_streaming(x, bits=8)
    cold_tbl = encode_rowwise_streaming(x, bits=cold_bits)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = DualZoneLookaheadCache(hot_tbl, cold_tbl, rec_capacity=400, hot_capacity=50, device=device)
    cache.recenter_recency(1800)  # covers [1500, 1900) approximately
    # Populate hotset with old edges [100..150)
    upcoming = np.repeat(np.arange(100, 150, dtype=np.int64), 10)
    k_loaded = cache.update_lookahead_hotset(upcoming)
    assert k_loaded == 50

    # Mixed query: padding(-1), recency hit, hot-set hit, cold miss
    query = torch.tensor([
        [-1, cache.rec_start + 5, 110, 12],
        [cache.rec_stop - 1, 149, 25, -1],
    ], dtype=torch.int64)
    out = cache.lookup(query).cpu()

    # Verify exact numerical parity against reference dequantization
    hot_ref = decode_packed_torch(hot_tbl.codes, hot_tbl.scales, 8)
    cold_ref = decode_packed_torch(cold_tbl.codes, cold_tbl.scales, cold_bits)
    assert torch.allclose(out[0, 0], torch.zeros(64))
    assert torch.allclose(out[1, 3], torch.zeros(64))
    assert torch.allclose(out[0, 1], hot_ref[cache.rec_start + 5], atol=1e-4)
    assert torch.allclose(out[1, 0], hot_ref[cache.rec_stop - 1], atol=1e-4)
    assert torch.allclose(out[0, 2], hot_ref[110], atol=1e-4)
    assert torch.allclose(out[1, 1], hot_ref[149], atol=1e-4)
    assert torch.allclose(out[0, 3], cold_ref[12], atol=1e-4)
    assert torch.allclose(out[1, 2], cold_ref[25], atol=1e-4)

    assert cache.stats.recency_hits == 2
    assert cache.stats.hot_hits == 2
    assert cache.stats.cold_misses == 2
    assert cache.stats.hit_rate == pytest.approx(4 / 6)
