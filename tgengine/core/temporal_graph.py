from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from .batch import NeighborData, RawBatch
from . import kernels as _kernels
from .stream_kernels import append_ring, stream_recent
from .kernels import (
    cuda_temporal_recent_k, cuda_temporal_recent_2hop, cuda_co_neighbor_count,
    triton_temporal_recent_k, _ensure_cuda_ext,
)


@dataclass
class Snapshot:
    """Lightweight graph snapshot for eval restore.

    CSR is immutable after freeze — only overflow state needs saving.
    """

    overflow_ids: Optional[Tensor]
    overflow_times: Optional[Tensor]
    overflow_feats: Optional[Tensor]
    overflow_write_pos: Optional[Tensor]
    num_edges: int


class TemporalGraph:
    """GPU-resident temporal graph with CSR + overflow storage.

    Two-phase lifecycle:
      1. Build: advance() buffers edge tensors on CPU until freeze.
      2. Freeze: freeze_csr() sorts and compresses into GPU CSR tensors.
      3. Query: recent() uses searchsorted on CSR, merging overflow if present.

    Post-freeze advance() writes to a small overflow ring buffer (for eval-time
    edges). snapshot/restore only touch overflow state since CSR is immutable.

    Args:
        num_nodes: Total number of nodes in the graph.
        edge_feat_dim: Dimensionality of edge features.
        device: Device for all tensors.
        overflow_size: Ring buffer capacity per node for post-freeze edges.
    """

    PADDING_ID: int = -1

    def __init__(
        self,
        num_nodes: int,
        edge_feat_dim: int = 172,
        device: str | torch.device = "cuda",
        overflow_size: int = 64,
        buffer_size: int | None = None,
        use_triton: bool = True,
    ):
        if buffer_size is not None:
            overflow_size = buffer_size
        _ensure_cuda_ext()
        self._use_triton = use_triton and (_kernels.HAS_CUDA_EXT or _kernels.HAS_TRITON)
        self.num_nodes = num_nodes
        self.edge_feat_dim = edge_feat_dim
        self.device = torch.device(device)
        self.overflow_size = overflow_size
        self._num_edges = 0

        self._pending: list[RawBatch] = []
        self._frozen = False

        # CSR tensors (populated by freeze_csr)
        self._offsets: Optional[Tensor] = None
        self._nbr_ids: Optional[Tensor] = None
        self._nbr_times: Optional[Tensor] = None
        self._nbr_feats: Optional[Tensor] = None

        # Overflow ring buffer (allocated on first post-freeze advance)
        self._ov_ids: Optional[Tensor] = None
        self._ov_times: Optional[Tensor] = None
        self._ov_feats: Optional[Tensor] = None
        self._ov_write_pos: Optional[Tensor] = None

    @property
    def supports_topology_replay(self) -> bool:
        return self.device.type == "cuda" and self._use_triton and _kernels.HAS_TRITON and self._ov_ids is None

    def _native_stream_available(self) -> bool:
        # The native extension launches on stream zero, including previously built binaries.
        return _kernels.HAS_CUDA_EXT and torch.cuda.current_stream(self.device).cuda_stream == 0

    def _ensure_overflow(self):
        if self._ov_ids is not None:
            return
        B = self.overflow_size
        self._ov_ids = torch.full(
            (self.num_nodes, B), self.PADDING_ID, dtype=torch.int32, device=self.device
        )
        self._ov_times = torch.zeros(
            (self.num_nodes, B), dtype=torch.float64, device=self.device
        )
        self._ov_feats = torch.zeros(
            (self.num_nodes, B, self.edge_feat_dim), dtype=torch.float32, device=self.device
        )
        self._ov_write_pos = torch.zeros(self.num_nodes, dtype=torch.int64, device=self.device)

    def advance(self, src: Tensor, dst: Tensor, time: Tensor, edge_feat: Optional[Tensor] = None):
        """Append undirected edges. Pre-freeze: accumulate to lists. Post-freeze: overflow buffer."""
        B = src.shape[0]
        if not self._frozen:
            self._pending.append(RawBatch(
                src=src.to("cpu", copy=True), dst=dst.to("cpu", copy=True),
                time=time.to("cpu", copy=True), edge_feat=None if edge_feat is None else edge_feat.cpu(),
            ))
        else:
            self._ensure_overflow()
            if (B and self._use_triton and _kernels.HAS_TRITON and self._ov_ids.is_cuda
                    and 0 < self.overflow_size and self.edge_feat_dim <= 512
                    and src.device == dst.device == time.device == self._ov_ids.device
                    and src.dtype in (torch.int32, torch.int64) and dst.dtype == src.dtype
                    and src.ndim == dst.ndim == time.ndim == 1
                    and src.shape == dst.shape == time.shape
                    and not (time.requires_grad or self._ov_times.requires_grad or self._ov_feats.requires_grad)
                    and (edge_feat is None or (
                        edge_feat.device == self._ov_feats.device and edge_feat.dtype == self._ov_feats.dtype
                        and edge_feat.shape == (B, self.edge_feat_dim) and not edge_feat.requires_grad
                    ))):
                append_ring(src, dst, time, edge_feat, self._ov_ids, self._ov_times,
                            self._ov_feats, self._ov_write_pos)
            else:
                if edge_feat is None:
                    edge_feat = torch.zeros((B, self.edge_feat_dim), device=self.device)
                all_from = torch.cat([src, dst])
                all_to = torch.cat([dst, src])
                all_time = torch.cat([time, time])
                all_feat = torch.cat([edge_feat, edge_feat])
                self._append_overflow(all_from, all_to, all_time, all_feat)

        self._num_edges += B

    def preload(self, batches: list[RawBatch]):
        """Build immutable history from chronological batches, preserving tie order within each batch."""
        n = sum(batch.batch_size for batch in batches)
        if n and self.device.type == "cuda" and not self._pending and not self._frozen:
            device = torch.empty(0, device=self.device).device
            # Sorting needs temporary indices, one event-feature table and the final two-sided CSR.
            required = n * (256 + 12 * self.edge_feat_dim) + 24 * (self.num_nodes + 1)
            if required < torch.cuda.mem_get_info(device)[0] and all(
                b.src.device == device and b.dst.device == device and b.time.device == device
                and (b.edge_feat is None or b.edge_feat.device == device) for b in batches
            ):
                try:
                    self._build_csr(batches, device)
                except torch.cuda.OutOfMemoryError:
                    pass
                else:
                    self._num_edges = n
                    return
        for batch in batches:
            self.advance(batch.src, batch.dst, batch.time, batch.edge_feat)
        self.freeze_csr()

    def freeze_csr(self):
        """Freeze accumulated events into a time-sorted CSR on the graph device."""
        if not self._frozen:
            self._build_csr(self._pending, torch.device("cpu"))
            self._pending.clear()

    def _build_csr(self, batches: list[RawBatch], device: torch.device):
        sizes = [b.batch_size for b in batches]
        n = sum(sizes)
        if n:
            sources = torch.cat([x for b in batches for x in (b.src, b.dst)]).long()
            neighbors = torch.cat([x for b in batches for x in (b.dst, b.src)]).int()
            times = torch.cat([b.time for b in batches]).double()
            event_ids = torch.arange(n, device=device).split(sizes)
            event_ids = torch.cat([x for chunk in event_ids for x in (chunk, chunk)])
            perm = torch.argsort(times[event_ids], stable=True)
            perm = perm[torch.argsort(sources[perm], stable=True)]
            ordered_events = event_ids[perm]
            counts = torch.bincount(sources, minlength=self.num_nodes)
            if counts.numel() != self.num_nodes:
                raise ValueError("Event node ID exceeds the graph size")
            offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            ids = neighbors[perm]
            times = times[ordered_events]
            if self.edge_feat_dim:
                features = torch.cat([
                    b.edge_feat if b.edge_feat is not None else
                    torch.zeros((b.batch_size, self.edge_feat_dim), device=device)
                    for b in batches
                ])[ordered_events]
            else:
                features = torch.empty((2 * n, 0), device=device)
        else:
            offsets = torch.zeros(self.num_nodes + 1, dtype=torch.long, device=device)
            ids = torch.empty(0, dtype=torch.int32, device=device)
            times = torch.empty(0, dtype=torch.float64, device=device)
            features = torch.empty((0, self.edge_feat_dim), device=device)
        self._offsets, self._nbr_ids, self._nbr_times, self._nbr_feats = (
            offsets.to(self.device), ids.to(self.device), times.to(self.device), features.to(self.device)
        )
        self._frozen = True

    def recent(self, nodes: Tensor, times: Tensor, k: int, *, include_edge_feat: bool = True) -> NeighborData:
        """Get most recent k neighbors before query time using searchsorted on CSR."""
        if not self._frozen:
            self.freeze_csr()

        N = nodes.shape[0]
        device = self.device

        features = self._nbr_feats if include_edge_feat else self._nbr_feats[:, :0]
        if k == 0:
            return self._empty_neighbor_data(N, k, device, features.size(1))

        if (self._use_triton and _kernels.HAS_TRITON and self._ov_ids is not None
                and self._ov_ids.is_cuda and N > 0 and 0 < k <= 1024 and 0 < self.overflow_size <= 1024
                and nodes.device == times.device == self._ov_ids.device
                and nodes.dtype in (torch.int32, torch.int64)
                and nodes.shape == times.shape and nodes.ndim == 1
                and not (self._nbr_times.requires_grad or self._ov_times.requires_grad)):
            return stream_recent(
                self._offsets, self._nbr_ids, self._nbr_times, features,
                self._ov_ids, self._ov_times, self._ov_feats, self._ov_write_pos, nodes, times, k,
            )

        if (self._use_triton and N > 0 and device.type == "cuda"
                and (_kernels.HAS_TRITON or self._native_stream_available())):
            if (include_edge_feat or not _kernels.HAS_TRITON) and self._native_stream_available():
                # No timestamp precedes -inf, so padding queries produce an empty CSR window.
                out_ids, out_times, out_feats, out_mask = cuda_temporal_recent_k(
                    self._offsets, self._nbr_times, self._nbr_ids, features,
                    nodes.clamp_min(0), times.double().masked_fill(nodes < 0, -float("inf")), k,
                )
            else:
                out_ids, out_times, out_feats, out_mask = triton_temporal_recent_k(
                    self._offsets, self._nbr_times, self._nbr_ids, features, nodes, times, k,
                )
            if self._ov_ids is not None:
                out_ids, out_times, out_feats, out_mask = self._merge_overflow(
                    nodes, times, k, out_ids, out_times, out_feats, out_mask
                )
            return NeighborData(
                neighbor_ids=out_ids,
                timestamps=out_times,
                edge_feats=out_feats,
                mask=out_mask,
            )

        # Clamp padding node IDs to 0 for safe indexing (they'll get masked out)
        safe_nodes = nodes.clamp(min=0)

        # CSR lookup
        starts = self._offsets[safe_nodes]       # (N,)
        ends = self._offsets[safe_nodes + 1]     # (N,)
        # Nodes that were PADDING_ID get zero-length segments
        is_padding = nodes < 0
        starts = starts.masked_fill(is_padding, 0)
        ends = ends.masked_fill(is_padding, 0)
        max_deg = int((ends - starts).max().item()) if N > 0 else 0

        if max_deg == 0 and self._ov_ids is None:
            return self._empty_neighbor_data(N, k, device, features.size(1))

        # Build per-node time segments and searchsorted
        if max_deg > 0:
            col_idx = torch.arange(max_deg, device=device).unsqueeze(0)  # (1, max_deg)
            abs_idx = starts.unsqueeze(1) + col_idx                       # (N, max_deg)
            valid_mask = col_idx < (ends - starts).unsqueeze(1)           # (N, max_deg)
            safe_idx = abs_idx.clamp(max=len(self._nbr_times) - 1)

            seg_times = self._nbr_times[safe_idx]                         # (N, max_deg)
            seg_times = seg_times.masked_fill(~valid_mask, float('inf'))

            # searchsorted: find first index where seg_times >= query_time
            insert_pos = torch.searchsorted(seg_times, times.unsqueeze(1))  # (N, 1)
            insert_pos = insert_pos.squeeze(1)                              # (N,)

            # Take up to k neighbors before insert_pos
            csr_counts = insert_pos.clamp(max=max_deg)  # how many valid neighbors per node
            csr_take = csr_counts.clamp(max=k)           # take at most k

            # Gather the last `csr_take` entries before insert_pos
            out_ids, out_times, out_feats, out_mask = self._gather_csr_window(
                features, starts, csr_counts, csr_take, k, N
            )
        else:
            out_ids = torch.full((N, k), self.PADDING_ID, dtype=torch.int32, device=device)
            out_times = torch.zeros(N, k, dtype=torch.float64, device=device)
            out_feats = torch.zeros(N, k, features.size(1), dtype=torch.float32, device=device)
            out_mask = torch.zeros(N, k, dtype=torch.bool, device=device)

        # Merge overflow if present
        if self._ov_ids is not None:
            out_ids, out_times, out_feats, out_mask = self._merge_overflow(
                nodes, times, k, out_ids, out_times, out_feats, out_mask
            )

        return NeighborData(
            neighbor_ids=out_ids,
            timestamps=out_times,
            edge_feats=out_feats,
            mask=out_mask,
        )

    def _gather_csr_window(self, features, starts, csr_counts, csr_take, k, N):
        """Gather the most recent `csr_take` neighbors from CSR, right-aligned in k slots."""
        device = self.device

        # Right-aligned: valid entries at positions [k-csr_take, k), padding at [0, k-csr_take)
        col = torch.arange(k, device=device).unsqueeze(0)  # (1, k)
        # Position within the valid window (0-based from oldest valid)
        pos_in_window = col - (k - csr_take.unsqueeze(1))  # (N, k)
        valid = (pos_in_window >= 0) & (pos_in_window < csr_take.unsqueeze(1))

        # Map to CSR segment: start of valid window = csr_counts - csr_take
        seg_offset = (csr_counts - csr_take).unsqueeze(1) + pos_in_window.clamp(min=0)  # (N, k)
        abs_idx = starts.unsqueeze(1) + seg_offset.clamp(min=0)
        abs_idx = abs_idx.clamp(max=max(len(self._nbr_ids) - 1, 0))

        out_ids = self._nbr_ids[abs_idx]
        out_times = self._nbr_times[abs_idx]
        out_feats = features[abs_idx]

        out_ids = out_ids.masked_fill(~valid, self.PADDING_ID)
        out_times = out_times.masked_fill(~valid, 0.0)
        out_feats = out_feats.masked_fill(~valid.unsqueeze(-1), 0.0)

        return out_ids, out_times, out_feats, valid

    def _merge_overflow(self, nodes, times, k, csr_ids, csr_times, csr_feats, csr_mask):
        """Merge CSR results with overflow ring buffer entries."""
        safe_nodes = nodes.clamp(min=0)
        # Read the ring in insertion order so equal timestamps survive a wrap in order.
        rows = safe_nodes[:, None]
        slots = (self._ov_write_pos[rows] + torch.arange(self.overflow_size, device=self.device)) % self.overflow_size
        ov_ids = self._ov_ids[rows, slots]
        ov_times = self._ov_times[rows, slots]
        ov_feats = self._ov_feats[:, :, :csr_feats.size(-1)][rows, slots]
        ov_valid = (nodes[:, None] >= 0) & (ov_ids != self.PADDING_ID) & (ov_times < times.unsqueeze(1))

        all_ids = torch.cat([csr_ids, ov_ids], dim=1)
        all_times = torch.cat([csr_times, ov_times], dim=1)
        all_feats = torch.cat([csr_feats, ov_feats], dim=1)
        all_mask = torch.cat([csr_mask, ov_valid], dim=1)

        sort_times = all_times.masked_fill(~all_mask, float("inf"))
        order = sort_times.argsort(dim=1, stable=True)
        positions = all_mask.sum(dim=1, keepdim=True) - k + torch.arange(k, device=self.device)
        latest = order.gather(1, positions.clamp_min(0))
        out_mask = positions >= 0
        out_ids = all_ids.gather(1, latest).masked_fill(~out_mask, self.PADDING_ID)
        out_times = all_times.gather(1, latest).masked_fill(~out_mask, 0.0)
        out_feats = all_feats.gather(1, latest.unsqueeze(-1).expand(-1, -1, csr_feats.size(-1)))
        out_feats = out_feats.masked_fill(~out_mask.unsqueeze(-1), 0.0)
        return out_ids, out_times, out_feats, out_mask

    def _append_overflow(self, from_nodes: Tensor, to_nodes: Tensor, time: Tensor, feat: Tensor):
        """Append directed edges to overflow ring buffer."""
        if not from_nodes.numel():
            return
        capacity = self.overflow_size
        perm = from_nodes.argsort(stable=True)
        nodes = from_nodes[perm].long()
        groups, inv, counts = torch.unique_consecutive(nodes, return_inverse=True, return_counts=True)
        # Keep the newest capacity events per node and continue at its current write cursor.
        retained = counts.clamp_max(capacity)
        first_kept = counts.cumsum(0) - retained
        positions = torch.arange(nodes.numel(), device=nodes.device) - first_kept[inv]
        keep = torch.nonzero(positions >= 0).flatten()
        rows = perm[keep]
        writers = nodes[keep]
        slots = (self._ov_write_pos[writers] + positions[keep]) % capacity
        self._ov_ids[writers, slots] = to_nodes[rows].int()
        self._ov_times[writers, slots] = time[rows].double()
        self._ov_feats[writers, slots] = feat[rows]
        self._ov_write_pos[groups] += retained

    def _empty_neighbor_data(self, N, k, device, feat_dim):
        return NeighborData(
            neighbor_ids=torch.full((N, k), self.PADDING_ID, dtype=torch.int32, device=device),
            timestamps=torch.zeros(N, k, dtype=torch.float64, device=device),
            edge_feats=torch.zeros(N, k, feat_dim, dtype=torch.float32, device=device),
            mask=torch.zeros(N, k, dtype=torch.bool, device=device),
        )

    def recent_2hop(self, nodes: Tensor, times: Tensor, k1: int, k2: int, *, include_edge_feat: bool = True) -> NeighborData:
        """Get 1-hop and 2-hop neighbors for each query node."""
        if not self._frozen:
            self.freeze_csr()

        N = nodes.shape[0]

        # CUDA fused 2-hop path
        if (self._use_triton and self._ov_ids is None and N > 0 and self.device.type == "cuda"
                and self._native_stream_available()):
            safe_nodes = nodes.clamp(min=0)
            is_padding = nodes < 0
            query_nodes = safe_nodes.masked_fill(is_padding, 0).to(torch.int64)
            query_times = times.to(torch.float64)

            features = self._nbr_feats if include_edge_feat else self._nbr_feats[:, :0]
            (h1_ids, h1_times, h1_feats, h1_mask,
             h2_ids, h2_times, h2_feats, h2_mask) = cuda_temporal_recent_2hop(
                self._offsets, self._nbr_times, self._nbr_ids, features,
                query_nodes, query_times, k1, k2,
            )

            # Zero out padding nodes
            if is_padding.any():
                pad1 = is_padding.unsqueeze(1).expand_as(h1_mask)
                h1_ids = h1_ids.masked_fill(pad1, self.PADDING_ID)
                h1_times = h1_times.masked_fill(pad1, 0.0)
                h1_feats = h1_feats.masked_fill(pad1.unsqueeze(-1), 0.0)
                h1_mask = h1_mask & ~pad1

                pad2 = is_padding.unsqueeze(1).unsqueeze(2).expand_as(h2_mask)
                h2_ids = h2_ids.masked_fill(pad2, self.PADDING_ID)
                h2_times = h2_times.masked_fill(pad2, 0.0)
                h2_feats = h2_feats.masked_fill(pad2.unsqueeze(-1), 0.0)
                h2_mask = h2_mask & ~pad2

            # Mask hop2 by hop1 validity
            hop1_valid = h1_mask.unsqueeze(-1)
            h2_mask = h2_mask & hop1_valid
            h2_ids = h2_ids.masked_fill(~h2_mask, self.PADDING_ID)
            h2_times = h2_times.masked_fill(~h2_mask, 0.0)
            h2_feats = h2_feats.masked_fill(~h2_mask.unsqueeze(-1), 0.0)

            hop1 = NeighborData(
                neighbor_ids=h1_ids, timestamps=h1_times,
                edge_feats=h1_feats, mask=h1_mask,
            )
            hop1.hop2_ids = h2_ids
            hop1.hop2_times = h2_times
            hop1.hop2_feats = h2_feats
            hop1.hop2_mask = h2_mask
            return hop1

        # Fallback: two separate recent() calls
        hop1 = self.recent(nodes, times, k1, include_edge_feat=include_edge_feat)

        N, K1 = hop1.neighbor_ids.shape
        flat_nbrs = hop1.neighbor_ids.reshape(-1)
        flat_nbr_times = hop1.timestamps.reshape(-1)

        hop2 = self.recent(flat_nbrs, flat_nbr_times, k2, include_edge_feat=include_edge_feat)

        hop2_ids = hop2.neighbor_ids.reshape(N, K1, k2)
        hop2_times = hop2.timestamps.reshape(N, K1, k2)
        hop2_feats = hop2.edge_feats.reshape(N, K1, k2, hop2.edge_feats.size(-1))
        hop2_mask = hop2.mask.reshape(N, K1, k2)

        hop1_valid = hop1.mask.unsqueeze(-1)
        hop2_mask = hop2_mask & hop1_valid
        hop2_ids = hop2_ids.masked_fill(~hop2_mask, self.PADDING_ID)
        hop2_times = hop2_times.masked_fill(~hop2_mask, 0.0)
        hop2_feats = hop2_feats.masked_fill(~hop2_mask.unsqueeze(-1), 0.0)

        hop1.hop2_ids = hop2_ids
        hop1.hop2_times = hop2_times
        hop1.hop2_feats = hop2_feats
        hop1.hop2_mask = hop2_mask
        return hop1

    def co_neighbors(self, src: Tensor, dst: Tensor, times: Tensor, k: int = 32) -> Tensor:
        """Compute co-occurrence counts between src and dst neighbor sets."""
        if not self._frozen:
            self.freeze_csr()

        # CUDA fast path
        if (self._use_triton and self._ov_ids is None and src.shape[0] > 0 and self.device.type == "cuda"
                and self._native_stream_available()):
            return cuda_co_neighbor_count(
                self._offsets, self._nbr_times, self._nbr_ids,
                src, dst, times, k,
            )

        # Fallback
        B = src.shape[0]
        all_nbrs = self.recent(torch.cat([src, dst]), torch.cat([times, times]), k, include_edge_feat=False)
        src_ids = all_nbrs.neighbor_ids[:B]
        dst_ids = all_nbrs.neighbor_ids[B:]
        src_mask = all_nbrs.mask[:B]
        dst_mask = all_nbrs.mask[B:]

        eq = src_ids.unsqueeze(2) == dst_ids.unsqueeze(1)
        valid = src_mask.unsqueeze(2) & dst_mask.unsqueeze(1)
        return (eq & valid).any(dim=2).float().sum(dim=1)

    def reset(self):
        """Reset graph to empty state."""
        self._frozen = False
        self._pending.clear()
        self._offsets = None
        self._nbr_ids = None
        self._nbr_times = None
        self._nbr_feats = None
        self._ov_ids = None
        self._ov_times = None
        self._ov_feats = None
        self._ov_write_pos = None
        self._num_edges = 0

    def snapshot(self) -> Snapshot:
        """Freeze the base history and save any populated overflow buffers."""
        if not self._frozen:
            self.freeze_csr()
        if self._ov_ids is None:
            return Snapshot(None, None, None, None, self._num_edges)
        return Snapshot(
            overflow_ids=self._ov_ids.clone(),
            overflow_times=self._ov_times.clone(),
            overflow_feats=self._ov_feats.clone(),
            overflow_write_pos=self._ov_write_pos.clone(),
            num_edges=self._num_edges,
        )

    def restore(self, snap: Snapshot):
        """Restore overflow state from snapshot."""
        if snap.overflow_ids is None:
            self._ov_ids = self._ov_times = self._ov_feats = self._ov_write_pos = None
            self._num_edges = snap.num_edges
            return
        self._ensure_overflow()
        self._ov_ids.copy_(snap.overflow_ids)
        self._ov_times.copy_(snap.overflow_times)
        self._ov_feats.copy_(snap.overflow_feats)
        self._ov_write_pos.copy_(snap.overflow_write_pos)
        self._num_edges = snap.num_edges

    @property
    def num_edges(self) -> int:
        return self._num_edges

    @classmethod
    def from_dataset(
        cls,
        src: Tensor,
        dst: Tensor,
        time: Tensor,
        edge_feat: Optional[Tensor],
        num_nodes: int,
        device: str = "cuda",
        **kwargs,
    ) -> "TemporalGraph":
        """Construct a TemporalGraph by replaying all events and freezing."""
        d_edge = edge_feat.shape[1] if edge_feat is not None else 172
        graph = cls(num_nodes, edge_feat_dim=d_edge, device=device, **kwargs)
        chunk_size = 10000
        n = src.shape[0]
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            s = src[start:end]
            d = dst[start:end]
            t = time[start:end]
            f = edge_feat[start:end] if edge_feat is not None else None
            graph.advance(s, d, t, f)
        graph.freeze_csr()
        return graph
