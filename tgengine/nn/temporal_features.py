"""Structural features of a pair at a continuous-time query."""

from __future__ import annotations

import torch
from torch import Tensor

from tgengine.core.batch import NeighborData
from tgengine.core.kernels import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl


def recent_pair_features(
    src: Tensor, dst: Tensor, time: Tensor, left: NeighborData, right: NeighborData,
) -> Tensor:
    """For each endpoint, count valid recent events, age of its latest event, and events with its partner.

    Inputs are right-aligned histories strictly before the query time. An empty
    history has age zero. Counts are limited to the sampled window.
    """
    if src.ndim != 1 or dst.shape != src.shape or time.shape != src.shape:
        raise ValueError("src, dst and time must be vectors of equal length")
    for history in (left, right):
        if (history.mask.ndim != 2 or history.mask.size(0) != len(src) or history.mask.size(1) == 0
                or history.timestamps.shape != history.mask.shape or history.neighbor_ids.shape != history.mask.shape):
            raise ValueError("Expected one nonempty neighbor window per event")
    k = left.mask.size(1)
    inputs = (src, dst, time, left.neighbor_ids, left.timestamps, left.mask,
              right.neighbor_ids, right.timestamps, right.mask)
    if (HAS_TRITON and src.is_cuda and src.numel() and 0 < k <= 1024
            and right.mask.size(1) == k and all(x.device == src.device and x.is_contiguous() for x in inputs)
            and not any(x.requires_grad for x in inputs)):
        out = torch.empty((len(src), 6), device=src.device, dtype=torch.float32)
        with torch.cuda.device(src.device):
            _pair_features_kernel[(len(src),)](*inputs, out, k, triton.next_power_of_2(k))
        return out

    def endpoint(history: NeighborData, partner: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        count = history.mask.sum(1)
        age = torch.where(history.mask[:, -1], time - history.timestamps[:, -1], 0.0)
        interactions = ((history.neighbor_ids == partner[:, None]) & history.mask).sum(1)
        return count, age, interactions

    return torch.stack((*endpoint(left, dst), *endpoint(right, src)), dim=1).float()


if HAS_TRITON:
    @triton.jit
    def _pair_features_kernel(src, dst, times, a_ids, a_times, a_mask, b_ids, b_times,
                              b_mask, output, K: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        slots = tl.arange(0, BLOCK)
        indices = row * K + slots
        valid_a = tl.load(a_mask + indices, slots < K, other=0).to(tl.int1)
        valid_b = tl.load(b_mask + indices, slots < K, other=0).to(tl.int1)
        a = tl.load(a_ids + indices, slots < K, other=-1)
        b = tl.load(b_ids + indices, slots < K, other=-1)
        t = tl.load(times + row)
        last = row * K + K - 1
        out = output + row * 6
        tl.store(out, tl.sum(valid_a.to(tl.int32), 0))
        tl.store(out + 1, tl.where(tl.load(a_mask + last), t - tl.load(a_times + last), 0.0))
        tl.store(out + 2, tl.sum((valid_a & (a == tl.load(dst + row))).to(tl.int32), 0))
        tl.store(out + 3, tl.sum(valid_b.to(tl.int32), 0))
        tl.store(out + 4, tl.where(tl.load(b_mask + last), t - tl.load(b_times + last), 0.0))
        tl.store(out + 5, tl.sum((valid_b & (b == tl.load(src + row))).to(tl.int32), 0))
