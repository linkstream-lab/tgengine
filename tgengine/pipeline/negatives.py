from __future__ import annotations

from abc import ABC, abstractmethod
from copy import copy
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from tgengine.core.batch import NeighborData
from tgengine.core.storage.temporal_graph import TemporalGraph
from tgengine.pipeline.negative_kernels import sample_historical_multi, try_update_historical


def _check_num_negatives(num_negatives: int) -> None:
    if type(num_negatives) is not int or num_negatives < 1:
        raise ValueError("num_negatives must be a positive integer")


class HistoricalNegPool:
    """Per-source reservoir over ingested interactions, including repeated edges.

    Each event has the same marginal probability of selection for its source.
    Storage is O(num_nodes * pool_size). Sampling reads one slot per draw.

    Usage:
        pool = HistoricalNegPool(num_nodes, pool_size=512, device="cuda")
        # Call alongside graph.advance() for every training batch:
        pool.update(src, dst)
        # Sample negatives:
        neg = pool.sample(src)
    """

    PADDING: int = -1

    def __init__(self, num_nodes: int, pool_size: int = 512, device: str = "cuda"):
        if type(pool_size) is not int or pool_size < 1:
            raise ValueError("pool_size must be a positive integer")
        self.num_nodes = num_nodes
        self.pool_size = pool_size
        self.device = torch.device(device)

        # Pool: (num_nodes, pool_size) — PADDING means empty slot
        self._pool = torch.full(
            (num_nodes, pool_size), self.PADDING, dtype=torch.int32, device=self.device
        )
        # Total edges seen per node (for reservoir sampling probability)
        self._count = torch.zeros(num_nodes, dtype=torch.int64, device=self.device)

    def update(self, src: Tensor, dst: Tensor):
        """Add (src_i → dst_i) edges to the pool via reservoir sampling.

        For each edge that is the n-th edge seen for its src node:
          - n <= pool_size: write to slot n-1 (fill phase)
          - n > pool_size: with probability pool_size/n, replace a random slot
        This guarantees uniform coverage across ALL historical edges.
        """
        if src.shape[0] == 0:
            return
        if not try_update_historical(src, dst, self._pool, self._count, self.device):
            self._update_torch(src, dst)

    def _update_torch(self, src: Tensor, dst: Tensor):
        n = src.shape[0]
        if n == 0:
            return
        device = self.device

        # Sort by src for intra-batch grouping (stable to preserve time order)
        perm = src.long().argsort(stable=True)
        s_src = src[perm].long()
        s_dst = dst[perm].long()

        positions = torch.arange(n, device=device)
        change = torch.ones(n, dtype=torch.bool, device=device)
        change[1:] = s_src[1:] != s_src[:-1]
        starts = torch.where(change, positions, 0).cummax(0).values
        intra_pos = positions - starts

        # Global 1-indexed count for each edge after it is processed
        counts_before = self._count[s_src]
        edge_n = counts_before + intra_pos + 1

        # Reservoir sampling: decide whether to write
        fill = edge_n <= self.pool_size
        rand_p = torch.rand(n, device=device)
        replace = (~fill) & (rand_p < (self.pool_size / edge_n.float()))
        accept = fill | replace

        write_slot = torch.where(
            fill,
            (edge_n - 1).clamp(max=self.pool_size - 1),          # sequential fill
            torch.randint(0, self.pool_size, (n,), device=device), # random replace
        )

        # A slot can be accepted several times in one batch. Commit its last event.
        keys = torch.where(accept, s_src * self.pool_size + write_slot, -1)
        sorted_keys, order = keys.sort(stable=True)
        last = sorted_keys >= 0
        last[:-1] &= sorted_keys[:-1] != sorted_keys[1:]
        winners = order[last]
        self._pool.view(-1)[keys[winners]] = s_dst[winners].to(torch.int32)

        ones = torch.ones(n, dtype=torch.int64, device=device)
        self._count.scatter_add_(0, s_src, ones)

    def sample(self, src: Tensor, num_negatives: int = 1) -> Tensor:
        """Sample historical destinations with replacement for each source.

        Returns (B,) for one negative or (B, num_negatives) otherwise.
        Falls back to uniform random nodes when no historical sample is available.
        """
        _check_num_negatives(num_negatives)
        if num_negatives > 1:
            return sample_historical_multi(src, self._pool, self._count, num_negatives)
        device = src.device
        sources = src.long()
        valid_counts = self._count[sources].clamp(max=self.pool_size)
        rand_idx = (torch.rand(src.shape[0], device=device) * valid_counts.float()).long()
        rand_idx = rand_idx.clamp(max=self.pool_size - 1)
        neg = self._pool[sources, rand_idx].long()

        missing = (valid_counts == 0).nonzero(as_tuple=True)[0]
        if missing.numel():
            neg[missing] = torch.randint(0, self.num_nodes, (missing.numel(),), device=device)
        return neg


class NegativeStrategy(ABC):
    """Base class for negative sampling strategies."""

    @abstractmethod
    def sample(self, src: Tensor, dst: Tensor, time: Tensor, graph: TemporalGraph,
               edge_indices: Optional[Tensor] = None) -> Tensor:
        """Sample negative destination nodes.

        Args:
            src: (B,) source nodes.
            dst: (B,) positive destination nodes.
            time: (B,) timestamps.
            graph: the temporal graph (for historical neg).
            edge_indices: (B,) global edge indices (for TGB fixed neg lookup).

        Returns:
            Tensor of shape (B,) or (B, N_neg) negative node IDs.
        """
        ...

    def update(self, src: Tensor, dst: Tensor) -> None:
        """Ingest new edges (called alongside graph.advance()). No-op by default."""


class RandomNegative(NegativeStrategy):
    """Uniform random negative sampling. O(1), GPU-native.

    Args:
        num_nodes: total node count (used as fallback when valid_dst_nodes is None).
        valid_dst_nodes: optional 1-D LongTensor of valid dst node IDs.
            When provided, negatives are sampled from this set instead of [0, num_nodes),
            matching DyGLib's behavior of sampling only from dataset-occurring dst nodes.
    """

    def __init__(self, num_nodes: int, valid_dst_nodes: Optional[Tensor] = None):
        self.num_nodes = num_nodes
        self.valid_dst_nodes = valid_dst_nodes

    def sample(self, src: Tensor, dst: Tensor, time: Tensor, graph: TemporalGraph,
               edge_indices: Optional[Tensor] = None) -> Tensor:
        if self.valid_dst_nodes is not None:
            nodes = self.valid_dst_nodes.to(src.device)
            idx = torch.randint(0, len(nodes), (src.shape[0],), device=src.device)
            return nodes[idx]
        return torch.randint(0, self.num_nodes, (src.shape[0],), device=src.device)


class HistoricalNegative(NegativeStrategy):
    """Per-src GPU-resident historical negative sampling.

    Uses reservoir sampling so every historical (src, dst) edge has equal
    probability of being in the pool. Sampling returns one or more destinations
    per source without updating the reservoir.
    Call update(src, dst) alongside graph.advance() for every training batch.
    """

    def __init__(self, num_nodes: int, pool_size: int = 512, device: str = "cuda",
                 *, num_negatives: int = 1):
        _check_num_negatives(num_negatives)
        self._pool = HistoricalNegPool(num_nodes, pool_size=pool_size, device=device)
        self.num_nodes = num_nodes
        self.num_negatives = num_negatives

    def reset_epoch_state(self):
        """Restart the chronological pass with no previously ingested events."""
        self._pool._count.zero_()

    def with_num_negatives(self, num_negatives: int) -> HistoricalNegative:
        """Create a sampling strategy that shares this reservoir."""
        _check_num_negatives(num_negatives)
        strategy = copy(self)
        strategy.num_negatives = num_negatives
        return strategy

    def update(self, src: Tensor, dst: Tensor) -> None:
        self._pool.update(src, dst)

    def sample(self, src: Tensor, dst: Tensor, time: Tensor, graph: TemporalGraph,
               edge_indices: Optional[Tensor] = None) -> Tensor:
        return self._pool.sample(src, self.num_negatives)


class InductiveNegative(NegativeStrategy):
    """GPU-resident inductive negative sampling from unseen nodes.

    Samples from nodes that never appeared during training. O(B) GPU randint.
    """

    def __init__(self, inductive_nodes: Tensor):
        self.inductive_nodes = inductive_nodes

    def sample(self, src: Tensor, dst: Tensor, time: Tensor, graph: TemporalGraph,
               edge_indices: Optional[Tensor] = None) -> Tensor:
        n = src.shape[0]
        rand_idx = torch.randint(0, len(self.inductive_nodes), (n,), device=src.device)
        return self.inductive_nodes.to(src.device)[rand_idx]


class FixedNegative(NegativeStrategy):
    """Fixed negative lists (for TGB evaluation).

    neg_lists: (N_total, N_neg) pre-defined negative node IDs.
    Each row corresponds to a global edge index. Uses edge_indices
    from RawBatch to look up the correct negative candidates.
    """

    def __init__(self, neg_lists: Tensor):
        self.neg_lists = neg_lists

    def sample(self, src: Tensor, dst: Tensor, time: Tensor, graph: TemporalGraph,
               edge_indices: Optional[Tensor] = None) -> Tensor:
        if edge_indices is None:
            raise ValueError("FixedNegative requires edge_indices in RawBatch")
        neg = self.neg_lists[edge_indices.long()]  # (B, N_neg)
        return neg.to(src.device)


class CollisionFreeNegative(NegativeStrategy):
    """Random negative sampling that avoids edges observed so far.

    Matches DyGLib's random_sample_with_collision_check semantics:
    sampled (src, neg_dst) pairs must NOT appear in the set of observed edges.

    GPU-friendly implementation: sample, check collisions, resample collisions.
    Maintains a hash set of observed edges (on CPU for O(1) lookup).

    Args:
        num_nodes: total node count.
        valid_src_nodes: if provided, only sample from these src nodes.
        valid_dst_nodes: if provided, only sample from these dst nodes.
        max_retries: max resample rounds for collision resolution.
    """

    def __init__(
        self,
        num_nodes: int,
        valid_src_nodes: Optional[Tensor] = None,
        valid_dst_nodes: Optional[Tensor] = None,
        max_retries: int = 10,
    ):
        self.num_nodes = num_nodes
        self.valid_dst_nodes = valid_dst_nodes
        self.max_retries = max_retries
        self._observed: set[tuple[int, int]] = set()

    def update(self, src: Tensor, dst: Tensor) -> None:
        """Register observed edges (call alongside graph.advance)."""
        for s, d in zip(src.cpu().tolist(), dst.cpu().tolist()):
            self._observed.add((s, d))

    def sample(self, src: Tensor, dst: Tensor, time: Tensor, graph: TemporalGraph,
               edge_indices: Optional[Tensor] = None) -> Tensor:
        B = src.shape[0]
        device = src.device

        if self.valid_dst_nodes is not None:
            pool = self.valid_dst_nodes.to(device)
            neg = pool[torch.randint(0, len(pool), (B,), device=device)]
        else:
            neg = torch.randint(0, self.num_nodes, (B,), device=device)

        # Collision check + resample
        src_cpu = src.cpu().tolist()
        for _ in range(self.max_retries):
            neg_cpu = neg.cpu().tolist()
            collisions = []
            for i in range(B):
                if (src_cpu[i], neg_cpu[i]) in self._observed:
                    collisions.append(i)
            if not collisions:
                break
            # Resample collisions
            n_coll = len(collisions)
            coll_idx = torch.tensor(collisions, device=device)
            if self.valid_dst_nodes is not None:
                new = pool[torch.randint(0, len(pool), (n_coll,), device=device)]
            else:
                new = torch.randint(0, self.num_nodes, (n_coll,), device=device)
            neg[coll_idx] = new

        return neg


class InBatchNegative(NegativeStrategy):
    """In-batch negative sampling: use other positive dst in the same batch.

    For each (src_i, dst_i), picks a random dst_j (j != i) from the batch.
    Almost free (no external data access), provides moderate hardness because
    batch dst nodes are all recently active.

    Optionally mixes with random negatives: `mix_random` fraction is uniform
    random, rest is in-batch.
    """

    def __init__(self, num_nodes: int, mix_random: float = 0.0,
                 valid_dst_nodes: Optional[Tensor] = None):
        self.num_nodes = num_nodes
        self.mix_random = mix_random
        self.valid_dst_nodes = valid_dst_nodes

    def sample(self, src: Tensor, dst: Tensor, time: Tensor, graph: TemporalGraph,
               edge_indices: Optional[Tensor] = None) -> Tensor:
        B = src.shape[0]
        device = src.device

        if B <= 1:
            return torch.randint(0, self.num_nodes, (B,), device=device)

        # In-batch: random permutation that avoids identity
        perm = torch.randperm(B, device=device)
        # Fix fixed-points (where perm[i] == i)
        fixed = perm == torch.arange(B, device=device)
        if fixed.any():
            fixed_idx = fixed.nonzero(as_tuple=True)[0]
            shift = (fixed_idx + 1) % B
            perm[fixed_idx] = perm[shift]
            perm[shift] = fixed_idx

        neg = dst[perm]

        # Mix with random if requested
        if self.mix_random > 0:
            n_random = int(B * self.mix_random)
            if n_random > 0:
                mask = torch.zeros(B, dtype=torch.bool, device=device)
                mask[:n_random] = True
                mask = mask[torch.randperm(B, device=device)]
                if self.valid_dst_nodes is not None:
                    pool = self.valid_dst_nodes.to(device)
                    rand_neg = pool[torch.randint(0, len(pool), (mask.sum(),), device=device)]
                else:
                    rand_neg = torch.randint(0, self.num_nodes, (mask.sum(),), device=device)
                neg[mask] = rand_neg

        return neg


# Re-export compat classes for backwards compatibility
from tgengine.pipeline.negatives_compat import (  # noqa: E402
    DyGLibHistoricalNegative,
    DyGLibInductiveNegative,
    VectorizedHistoricalNegative,
)
