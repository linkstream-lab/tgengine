import torch

from . import kernels
from .batch import NeighborData


if kernels.HAS_TRITON:
    from .kernels import _recent_slots, tl, triton

    @triton.jit
    def _stream_candidates(offsets, csr_ids, csr_times, ring_ids, ring_times, cursors,
                           nodes, cutoffs, keys, csr_bases, NUM_NODES: tl.constexpr,
                           K: tl.constexpr, CAPACITY: tl.constexpr,
                           CSR_BLOCK: tl.constexpr, RING_BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        node = tl.load(nodes + row)
        cutoff = tl.load(cutoffs + row)
        slot, csr_idx, csr_valid = _recent_slots(
            offsets, csr_times, csr_ids, None, node, cutoff, NUM_NODES, K, CSR_BLOCK, False,
        )
        csr_key = tl.load(csr_times + csr_idx, csr_valid, other=float("inf"))
        tl.store(keys + row * (K + CAPACITY) + slot, csr_key, slot < K)
        tl.store(csr_bases + row, tl.min(csr_idx, 0))

        ring_slot = tl.arange(0, RING_BLOCK)
        valid_node = (node >= 0) & (node < NUM_NODES)
        cursor = tl.load(cursors + node, valid_node, other=0)
        ring_idx = node.to(tl.int64) * CAPACITY + (cursor + ring_slot) % CAPACITY
        valid_slot = valid_node & (ring_slot < CAPACITY)
        ring_id = tl.load(ring_ids + ring_idx, valid_slot, other=-1)
        ring_time = tl.load(ring_times + ring_idx, valid_slot, other=0)
        ring_key = tl.where((ring_id != -1) & (ring_time < cutoff), ring_time, float("inf"))
        tl.store(keys + row * (K + CAPACITY) + K + ring_slot, ring_key, ring_slot < CAPACITY)

    @triton.jit
    def _stream_selection(csr_ids, ring_ids, cursors, nodes, csr_bases, sorted_keys, order,
                          ids, times, mask, feature_rows,
                          NUM_NODES: tl.constexpr, K: tl.constexpr, CAPACITY: tl.constexpr,
                          BLOCK: tl.constexpr, WITH_FEATURES: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        node = tl.load(nodes + row)
        slot = tl.arange(0, BLOCK)
        csr_base = tl.load(csr_bases + row)
        hi = tl.full((), K + CAPACITY, tl.int32)
        start = tl.full((), 0, tl.int32)
        while start < hi:
            mid = start + (hi - start) // 2
            finite_key = tl.load(sorted_keys + row * (K + CAPACITY) + mid) < float("inf")
            start = tl.where(finite_key, mid + 1, start)
            hi = tl.where(finite_key, hi, mid)
        position = start - K + slot
        valid = (slot < K) & (position >= 0)
        sorted_idx = row * (K + CAPACITY) + position
        choice = tl.load(order + sorted_idx, valid, other=0)
        is_csr = choice < K
        csr = csr_base + choice
        cursor = tl.load(cursors + node, (node >= 0) & (node < NUM_NODES), other=0)
        ring = node.to(tl.int64) * CAPACITY + (cursor + choice - K) % CAPACITY
        csr_id = tl.load(csr_ids + csr, valid & is_csr, other=-1)
        ring_id = tl.load(ring_ids + ring, valid & ~is_csr, other=-1)
        out = row * K + slot
        tl.store(ids + out, tl.where(is_csr, csr_id, ring_id), slot < K)
        tl.store(times + out, tl.load(sorted_keys + sorted_idx, valid, other=0), slot < K)
        tl.store(mask + out, valid, slot < K)
        if WITH_FEATURES:
            tl.store(feature_rows + out, tl.where(valid, tl.where(is_csr, csr + 1, -ring - 1), 0), slot < K)

    @triton.jit
    def _stream_features(rows, csr, ring, output, size, WIDTH: tl.constexpr,
                         ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr,
                         SLOTS: tl.constexpr, COLS: tl.constexpr):
        slot = tl.program_id(0) * SLOTS + tl.arange(0, SLOTS)
        col = tl.program_id(1) * COLS + tl.arange(0, COLS)
        row = tl.load(rows + slot, slot < size, other=0)
        valid = col[None, :] < WIDTH
        a = tl.load(csr + (row[:, None] - 1) * ROW_STRIDE + col[None, :] * COL_STRIDE,
                    (row[:, None] > 0) & valid, other=0)
        b = tl.load(ring + (-row[:, None] - 1) * WIDTH + col[None, :],
                    (row[:, None] < 0) & valid, other=0)
        tl.store(output + slot[:, None].to(tl.int64) * WIDTH + col[None, :],
                 tl.where(row[:, None] > 0, a, b), (slot[:, None] < size) & valid)

    @triton.jit
    def _stream_append(ordered_nodes, permutation, src, dst, times, features, ring_ids, ring_times,
                       ring_feats, cursors, counts, BATCH: tl.constexpr, CAPACITY: tl.constexpr,
                       NUM_NODES: tl.constexpr, WIDTH: tl.constexpr, SRC_STRIDE: tl.constexpr,
                       DST_STRIDE: tl.constexpr, TIME_STRIDE: tl.constexpr, ROW_STRIDE: tl.constexpr,
                       COL_STRIDE: tl.constexpr, BLOCK: tl.constexpr, FEATURE_BLOCK: tl.constexpr,
                       HAS_FEATURES: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        node = tl.load(ordered_nodes + i, i < 2 * BATCH, other=-1)
        next_retained = tl.load(ordered_nodes + i + CAPACITY, i + CAPACITY < 2 * BATCH, other=-1)
        keep = (i < 2 * BATCH) & (node >= 0) & (node < NUM_NODES) & (node != next_retained)

        lo = i + 1
        hi = tl.where(keep, tl.minimum(i + CAPACITY, 2 * BATCH), lo)
        while tl.sum((lo < hi).to(tl.int32), 0) > 0:
            mid = lo + (hi - lo) // 2
            same = tl.load(ordered_nodes + mid, lo < hi, other=-1) == node
            active = lo < hi
            lo = tl.where(active & same, mid + 1, lo)
            hi = tl.where(active & ~same, mid, hi)
        end = lo

        lo = tl.where(keep, tl.maximum(end - CAPACITY, 0), i)
        hi = i
        while tl.sum((lo < hi).to(tl.int32), 0) > 0:
            mid = lo + (hi - lo) // 2
            same = tl.load(ordered_nodes + mid, lo < hi, other=-1) == node
            active = lo < hi
            hi = tl.where(active & same, mid, hi)
            lo = tl.where(active & ~same, mid + 1, lo)

        original = tl.load(permutation + i, keep, other=0)
        event = original % BATCH
        forward = original < BATCH
        neighbor = tl.load(dst + event * DST_STRIDE, keep & forward, other=-1)
        reverse = tl.load(src + event * SRC_STRIDE, keep & ~forward, other=-1)
        time = tl.load(times + event * TIME_STRIDE, keep, other=0)
        cursor = tl.load(cursors + node, keep, other=0)
        slot = node.to(tl.int64) * CAPACITY + (cursor + i - lo) % CAPACITY
        tl.store(ring_ids + slot, tl.where(forward, neighbor, reverse), keep)
        tl.store(ring_times + slot, time, keep)
        tl.store(counts + i, tl.where(keep & (i == end - 1), end - lo, 0), i < 2 * BATCH)
        if WIDTH:
            col = tl.arange(0, FEATURE_BLOCK)
            if HAS_FEATURES:
                values = tl.load(features + event[:, None] * ROW_STRIDE + col[None, :] * COL_STRIDE,
                                 keep[:, None] & (col[None, :] < WIDTH), other=0)
            else:
                values = tl.full((BLOCK, FEATURE_BLOCK), 0, tl.float32)
            tl.store(ring_feats + slot[:, None] * WIDTH + col[None, :], values,
                     keep[:, None] & (col[None, :] < WIDTH))

    @triton.jit
    def _commit_cursors(ordered_nodes, counts, cursors, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        count = tl.load(counts + i, i < n, other=0)
        node = tl.load(ordered_nodes + i, count > 0, other=0)
        cursor = tl.load(cursors + node, count > 0, other=0)
        tl.store(cursors + node, cursor + count, count > 0)


def append_ring(src, dst, times, features, ring_ids, ring_times, ring_feats, cursors):
    size = src.numel()
    capacity, width = ring_ids.size(1), ring_feats.size(2)
    with torch.cuda.device(ring_ids.device):
        nodes = torch.cat((src, dst))
        order = nodes.argsort(stable=True)
        nodes = nodes[order]
        counts = torch.empty(2 * size, device=src.device, dtype=torch.int32)
        block = 32
        _stream_append[(triton.cdiv(2 * size, block),)](
            nodes, order, src, dst, times, features if features is not None else ring_feats,
            ring_ids, ring_times, ring_feats, cursors, counts, size, capacity, cursors.numel(), width,
            src.stride(0), dst.stride(0), times.stride(0),
            features.stride(0) if features is not None else 0,
            features.stride(1) if features is not None else 0,
            block, triton.next_power_of_2(max(1, width)), features is not None,
        )
        # All writers read the old cursor before a separate launch commits the new one.
        _commit_cursors[(triton.cdiv(2 * size, 128),)](nodes, counts, cursors, 2 * size, 128)


def stream_recent(offsets, csr_ids, csr_times, csr_feats, ring_ids, ring_times, ring_feats,
                  cursors, nodes, cutoffs, k):
    size, width = nodes.numel(), csr_feats.size(1)
    capacity = ring_ids.size(1)
    keys = csr_times.new_empty((size, k + capacity))
    csr_bases = offsets.new_empty((size,))
    ids = csr_ids.new_empty((size, k))
    times = csr_times.new_empty((size, k))
    mask = torch.empty((size, k), device=nodes.device, dtype=torch.bool)
    rows = cursors.new_empty((size, k)) if width else cursors
    with torch.cuda.device(nodes.device):
        nodes, cutoffs = nodes.contiguous(), cutoffs.double().contiguous()
        block = triton.next_power_of_2(k)
        _stream_candidates[(size,)](
            offsets, csr_ids, csr_times, ring_ids, ring_times, cursors, nodes, cutoffs,
            keys, csr_bases, cursors.numel(), k, capacity, block, triton.next_power_of_2(capacity),
        )
        # CSR candidates precede the ring's insertion-ordered entries at equal timestamps.
        sorted_keys, order = keys.sort(dim=1, stable=True)
        _stream_selection[(size,)](
            csr_ids, ring_ids, cursors, nodes, csr_bases, sorted_keys, order, ids, times,
            mask, rows, cursors.numel(), k, capacity, block, bool(width),
        )
        if width and (csr_feats.requires_grad or ring_feats.requires_grad):
            features = _gather_features(rows, csr_feats, ring_feats)
        else:
            dtype = torch.promote_types(csr_feats.dtype, ring_feats.dtype)
            features = csr_feats.new_empty((size, k, width), dtype=dtype)
            if width:
                _stream_features[(triton.cdiv(size * k, 8), triton.cdiv(width, 32))](
                    rows, csr_feats, ring_feats, features, size * k, width,
                    csr_feats.stride(0), csr_feats.stride(1), 8, 32,
                )
    return NeighborData(ids, times, features, mask)


def _gather_features(rows, csr, ring):
    ring_rows = (-rows - 1).clamp_min(0)
    from_ring = ring.flatten(0, 1)[ring_rows].to(torch.promote_types(csr.dtype, ring.dtype))
    if csr.size(0):
        from_csr = csr[(rows - 1).clamp_min(0)]
        selected = torch.where(rows.unsqueeze(-1) > 0, from_csr, from_ring)
    else:
        selected = from_ring
    return selected.masked_fill(rows.unsqueeze(-1) == 0, 0)
