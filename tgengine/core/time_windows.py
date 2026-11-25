"""Time-window queries over the indexed history's timestamp-sorted incidences."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from random import Random

import torch
from torch import Tensor

from . import kernels


@dataclass(frozen=True)
class WindowAggregates:
    counts: Tensor
    latest_age: Tensor
    partner_counts: Tensor | None = None


def _width(value):
    if isinstance(value, bool) or not isinstance(value, Real) or value < 0 or not isfinite(value):
        raise ValueError("window widths must be finite nonnegative numbers")
    return float(value)


def _queries(graph, nodes, times, partners=None):
    device = graph.table[0].device
    if nodes.ndim != 1 or times.shape != nodes.shape:
        raise ValueError("nodes and times must be equally shaped 1-D tensors")
    if nodes.dtype not in (torch.int32, torch.int64):
        raise ValueError("nodes must contain int32 or int64 node IDs")
    if times.is_complex() or times.dtype == torch.bool:
        raise ValueError("times must contain real timestamps")
    if partners is not None:
        if partners.shape != nodes.shape or partners.dtype not in (torch.int32, torch.int64):
            raise ValueError("partners must match nodes in shape and contain int32 or int64 node IDs")
        if partners.device != device:
            raise ValueError("queries must be on the indexed history device")
        partners = partners.contiguous()
    if nodes.device != device or times.device != device:
        raise ValueError("queries must be on the indexed history device")
    return nodes.contiguous(), times.to(torch.float64).contiguous(), partners


def aggregate(graph, nodes, times, widths, partners):
    widths = tuple(_width(width) for width in widths)
    nodes, times, partners = _queries(graph, nodes, times, partners)
    shape = (nodes.numel(), len(widths))
    if not nodes.numel() or not widths or not graph.rows.numel():
        counts = nodes.new_zeros(shape, dtype=torch.int64)
        return WindowAggregates(counts, times.new_zeros(shape),
                                torch.zeros_like(counts) if partners is not None else None)
    if nodes.is_cuda and not (times.requires_grad or graph.table[2].requires_grad):
        native = kernels.indexed_window_aggregates(graph, nodes, times, widths, partners)
        if native is not None:
            return WindowAggregates(*native)
        if kernels.HAS_TRITON:
            return _aggregate_triton(graph, nodes, times, widths, partners)
    return _aggregate_reference(graph, nodes, times, widths, partners)


def sample(graph, nodes, times, width, k, strategy, generator):
    width = _width(width)
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if strategy not in ("recent", "uniform"):
        raise ValueError("strategy must be 'recent' or 'uniform'")
    nodes, times, _ = _queries(graph, nodes, times)
    if not nodes.numel() or not k or not graph.rows.numel() or not width:
        return nodes.new_full((nodes.numel(), k), -1, dtype=torch.int64)
    if nodes.is_cuda and kernels.HAS_TRITON and (strategy == "recent" or k <= 1024):
        return _sample_triton(graph, nodes, times, width, k, strategy, generator)
    return _sample_reference(graph, nodes, times, width, k, strategy, generator)


def _lower_bound_reference(rows, timestamps, lo, hi, cutoffs):
    for _ in range(rows.numel().bit_length()):
        active = lo < hi
        mid = lo + (hi - lo) // 2
        before = timestamps[rows[mid.clamp_max(rows.numel() - 1)].long()] < cutoffs
        lo = torch.where(active & before, mid + 1, lo)
        hi = torch.where(active & ~before, mid, hi)
    return lo


def _bounds_reference(graph, nodes, times, widths):
    if graph.uses_host_topology:
        return graph._window_bounds_host(nodes, times, widths)
    if not graph.rows.numel():
        upper = nodes.new_zeros(nodes.shape, dtype=torch.int64)
        return upper.new_zeros((nodes.numel(), len(widths))), upper
    valid = (nodes >= 0) & (nodes < graph.num_nodes)
    safe = nodes.long().clamp(0, graph.num_nodes - 1)
    start = graph._offsets[safe].long()
    end = graph._offsets[safe + 1] if graph.counts is None else start + graph.counts[safe]
    end = torch.where(valid, end, start)
    timestamps = graph.table[2]
    upper = _lower_bound_reference(graph.rows, timestamps, start, end, times)
    lower = _lower_bound_reference(graph.rows, timestamps, start[:, None], upper[:, None],
                                   times[:, None] - times.new_tensor(widths))
    return lower, upper


def _partner_reference(graph, nodes, partners, lower, upper, counts):
    partner_counts = torch.zeros_like(counts)
    if not counts.numel():
        return partner_counts
    src, dst = graph.table[:2]
    pages = getattr(graph, "_adjacency_pages", None)
    first = lower.amin(dim=1)
    ranges = torch.stack((first, upper), dim=1).tolist()
    for row, (start, end) in enumerate(ranges):
        if end == start:
            continue
        if pages is not None:
            other = torch.from_numpy(pages.records["neighbor"][start:end])
        else:
            event_rows = graph.rows[start:end].long()
            other = torch.where(src[event_rows] == nodes[row], dst[event_rows], src[event_rows])
        matches = (other == partners[row]).long()
        prefix = torch.cat((matches.new_zeros(1), matches.cumsum(dim=0)))
        partner_counts[row] = prefix[-1] - prefix[lower[row] - start]
    return partner_counts


def _aggregate_reference(graph, nodes, times, widths, partners):
    times = times.to(torch.float64)
    lower, upper = _bounds_reference(graph, nodes, times, widths)
    counts = upper[:, None] - lower
    if graph.rows.numel():
        positions = (upper - 1).clamp_min(0)
        pages = getattr(graph, "_adjacency_pages", None)
        latest = (torch.from_numpy(pages.records["time"][positions.numpy()]) if pages is not None
                  else graph.table[2][graph.rows[positions].long()])
        latest_age = (times - latest)[:, None].expand_as(counts).masked_fill(counts == 0, 0)
    else:
        latest_age = times.new_zeros(counts.shape)
    partner_counts = None if partners is None else _partner_reference(
        graph, nodes, partners, lower, upper, counts,
    )
    return WindowAggregates(counts, latest_age, partner_counts)


def _sample_reference(graph, nodes, times, width, k, strategy, generator):
    lower, upper = _bounds_reference(graph, nodes, times.to(torch.float64), (width,))
    lower = lower[:, 0]
    result = nodes.new_full((nodes.numel(), k), -1, dtype=torch.int64)
    if not result.numel() or not graph.rows.numel():
        return result
    if strategy == "recent":
        positions = upper[:, None] + torch.arange(-k, 0, device=nodes.device)
        events = graph.rows[positions.clamp_min(0)].long()
        return events.masked_fill(positions < lower[:, None], -1)

    seed = torch.randint(2**63 - 1, (), device=nodes.device, generator=generator).item()
    rng = Random(seed)
    for row, (start, end) in enumerate(torch.stack((lower, upper), dim=1).tolist()):
        length = end - start
        if length > k:
            selected = sorted(rng.sample(range(start, end), k))
            result[row] = graph.rows[selected]
        elif length:
            result[row, -length:] = graph.rows[start:end]
    return result


if kernels.HAS_TRITON:
    from triton import jit, next_power_of_2, cdiv
    from triton import language as tl

    @jit
    def _row_bounds(offsets, counts, node, num_nodes):
        valid = (node >= 0) & (node < num_nodes)
        start = tl.load(offsets + node, valid, other=0).to(tl.int64)
        if counts is None:
            end = tl.load(offsets + node + 1, valid, other=0).to(tl.int64)
        else:
            end = start + tl.load(counts + node, valid, other=0)
        return start, end

    @jit
    def _lower_bound(rows, timestamps, lo, hi, cutoff):
        hi = hi + tl.full(lo.shape, 0, tl.int64)
        while tl.sum((lo < hi).to(tl.int32), 0) > 0:
            active = lo < hi
            mid = lo + (hi - lo) // 2
            event = tl.load(rows + mid, active, other=0)
            before = tl.load(timestamps + event, active, other=0).to(tl.float64) < cutoff
            lo = tl.where(active & before, mid + 1, lo)
            hi = tl.where(active & ~before, mid, hi)
        return lo

    @jit
    def _window_aggregates(
        offsets, rows, src, dst, timestamps, counts, nodes, cutoffs, partners,
        out_counts, out_age, out_partners, num_nodes, stride, width_offset,
        WIDTHS: tl.constexpr, W: tl.constexpr, B: tl.constexpr,
    ):
        query = tl.program_id(0).to(tl.int64)
        node = tl.load(nodes + query)
        cutoff = tl.load(cutoffs + query)
        start, end = _row_bounds(offsets, counts, node, num_nodes)
        upper = _lower_bound(rows, timestamps, tl.full((1,), 0, tl.int64) + start, end, cutoff)
        upper = tl.sum(upper, 0)
        lanes = tl.arange(0, W)
        limits = tl.full((W,), 0, tl.float64) + cutoff
        for i in tl.static_range(len(WIDTHS)):
            width = tl.full((), WIDTHS[i], tl.float64)
            limits = tl.where(lanes == i, cutoff - width, limits)
        lower = _lower_bound(rows, timestamps, tl.full((W,), 0, tl.int64) + start, upper, limits)

        length = upper - lower
        latest_row = tl.load(rows + upper - 1, upper > start, other=0)
        latest_time = tl.load(timestamps + latest_row, upper > start, other=0).to(tl.float64)
        output = query * stride + width_offset + lanes
        tl.store(out_counts + output, length, lanes < len(WIDTHS))
        tl.store(out_age + output, tl.where(length > 0, cutoff - latest_time, 0), lanes < len(WIDTHS))

        if partners is not None:
            partner = tl.load(partners + query)
            partner_hits = tl.full((W,), 0, tl.int64)
            first = tl.min(lower, 0)
            if (partner >= 0) & (partner < num_nodes):
                while first < upper:
                    slots = first + tl.arange(0, B)
                    valid = slots < upper
                    event = tl.load(rows + slots, valid, other=0)
                    left = tl.load(src + event, valid, other=0)
                    right = tl.load(dst + event, valid, other=0)
                    hits = valid & (tl.where(left == node, right, left) == partner)
                    in_window = (slots[None, :] >= lower[:, None]) & hits[None, :]
                    partner_hits += tl.sum(in_window.to(tl.int32), 1)
                    first += B
            tl.store(out_partners + output, partner_hits, lanes < len(WIDTHS))

    @jit
    def _uniform_offset(seed, offset, bound):
        # Rejection leaves the same number of 64-bit draws for every residue.
        bound = bound.to(tl.uint64)
        minimum = (tl.full((), 0, tl.uint64) - bound) % bound
        draw = tl.full((), 0, tl.uint64)
        retry = tl.full((), True, tl.int1)
        while retry:
            lo, hi, _, _ = tl.randint4x(seed, offset)
            draw = lo.to(tl.uint32).to(tl.uint64) | (hi.to(tl.uint64) << 32)
            offset += 1
            retry = draw < minimum
        return (draw % bound).to(tl.int64), offset

    @jit
    def _sample_window(
        offsets, rows, timestamps, counts, nodes, cutoffs, output, seeds, num_nodes,
        WIDTH: tl.constexpr, K: tl.constexpr, B: tl.constexpr,
    ):
        query = tl.program_id(0).to(tl.int64)
        block = tl.program_id(1).to(tl.int64)
        node = tl.load(nodes + query)
        cutoff = tl.load(cutoffs + query)
        start, end = _row_bounds(offsets, counts, node, num_nodes)
        bounds = tl.full((1,), 0, tl.int64) + start
        upper = tl.sum(_lower_bound(rows, timestamps, bounds, end, cutoff), 0)
        width = tl.full((), WIDTH, tl.float64)
        lower = tl.sum(_lower_bound(rows, timestamps, bounds, upper, cutoff - width), 0)

        lanes = tl.arange(0, B)
        slots = upper - K + block * B + lanes
        if seeds is not None:
            length = upper - lower
            if length > K:
                seed = tl.load(seeds + query)
                offset = tl.full((), 0, tl.uint32)
                chosen = tl.full((B,), 0x7FFFFFFFFFFFFFFF, tl.int64)
                # Floyd draws exactly K distinct slots without scanning the interval.
                for i in range(K):
                    last = length - K + i
                    draw, offset = _uniform_offset(seed, offset, last + 1)
                    already_chosen = tl.sum((chosen == draw).to(tl.int32), 0) != 0
                    chosen = tl.where(lanes == i, tl.where(already_chosen, last, draw), chosen)
                slots = lower + tl.sort(chosen, descending=False)
        out_idx = block * B + lanes
        event = tl.load(rows + slots, (out_idx < K) & (slots >= lower), other=-1).to(tl.int64)
        tl.store(output + query * K + out_idx, event, out_idx < K)


def _aggregate_triton(graph, nodes, times, widths, partners):
    shape = (nodes.numel(), len(widths))
    counts = nodes.new_empty(shape, dtype=torch.int64)
    age = times.new_empty(shape)
    partner_counts = torch.empty_like(counts) if partners is not None else None
    src, dst, timestamps = graph.table[:3]
    with torch.cuda.device(nodes.device):
        for first in range(0, len(widths), 64):
            chunk = widths[first:first + 64]
            _window_aggregates[(nodes.numel(),)](
                graph._offsets, graph.rows, src, dst, timestamps, graph.counts, nodes, times, partners,
                counts, age, partner_counts, int(graph.num_nodes), len(widths), first,
                chunk, next_power_of_2(len(chunk)), 32, num_warps=4,
            )
    return WindowAggregates(counts, age, partner_counts)


def _sample_triton(graph, nodes, times, width, k, strategy, generator):
    result = nodes.new_empty((nodes.numel(), k), dtype=torch.int64)
    seeds = None
    if strategy == "uniform":
        seeds = torch.randint(2**63 - 1, nodes.shape, device=nodes.device, generator=generator)
    block = next_power_of_2(k) if seeds is not None else min(next_power_of_2(k), 256)
    with torch.cuda.device(nodes.device):
        _sample_window[(nodes.numel(), cdiv(k, block))](
            graph._offsets, graph.rows, graph.table[2], graph.counts, nodes, times, result,
            seeds, int(graph.num_nodes), width, k, block, num_warps=4,
        )
    return result
