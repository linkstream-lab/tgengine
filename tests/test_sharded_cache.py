"""Unit tests for ShardedDualZoneCache (multi-GPU sharded VRAM & P2P transfer)."""

import torch

from tgengine.core.storage.decay_quantization import decode_packed_torch, encode_rowwise_streaming
from tgengine.core.storage.sharded_cache import ShardedDualZoneCache


def test_sharded_cache_exact_parity_and_vram_reduction():
    torch.manual_seed(0)
    N, D = 2000, 64
    feats = torch.randn(N, D)
    hot = encode_rowwise_streaming(feats, bits=8)
    cold = encode_rowwise_streaming(feats, bits=4)

    world_size = 4
    global_cap = 800
    shards = [
        ShardedDualZoneCache(
            hot, cold, global_rec_capacity=global_cap,
            rank=r, world_size=world_size, device="cpu",
        )
        for r in range(world_size)
    ]
    for s in shards:
        s.recenter(1500)

    # Each rank stores only 1/world_size of global capacity
    full_bytes = global_cap * (D + 2)
    assert shards[0].local_vram_bytes == full_bytes // world_size

    # Query mix: padding (-1), cold misses (<701), local hits, remote hits
    query = torch.tensor([[-1, 10, 750, 751, 752, 753, 1499, 1500]], dtype=torch.long)
    out = shards[0].lookup(query, peer_shards=shards)

    hot_ref = decode_packed_torch(hot.codes, hot.scales, hot.bits)
    cold_ref = decode_packed_torch(cold.codes, cold.scales, cold.bits)

    # Padding -> 0
    assert torch.all(out[0, 0] == 0)
    # Cold miss (id=10 < rec_start=701) -> INT4 decoded
    assert torch.allclose(out[0, 1], cold_ref[10], atol=1e-6)
    # In-window IDs (both local and remote peers) -> exact INT8 decoded
    for col, rid in enumerate([750, 751, 752, 753, 1499, 1500], start=2):
        assert torch.allclose(out[0, col], hot_ref[rid], atol=1e-6)

    st = shards[0].stats
    assert st.local_hits > 0
    assert st.remote_hits > 0
    assert st.host_misses == 1
    assert st.combined_hit_rate == 6 / 7
