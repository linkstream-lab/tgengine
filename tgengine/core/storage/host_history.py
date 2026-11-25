"""Exact temporal queries over a CPU or memory-mapped adjacency index."""

from dataclasses import replace

import numpy as np
import torch

from .. import time_windows
from ..batch import NeighborData
from .edge_encoding import decode_features
from .indexed_history import IndexedHistory, _pad_features, _unique_host_features
from .persistent_index import _BLOCK_ROWS


def _lower_bound(start, stop, cutoffs, read):
    lo, hi = np.broadcast_arrays(start, stop, cutoffs)[:2]
    lo, hi = lo.copy(), hi.copy()
    cutoffs = np.broadcast_to(cutoffs, lo.shape)
    while (active := lo < hi).any():
        mid = lo[active] + (hi[active] - lo[active]) // 2
        below = read(mid) < cutoffs[active]
        lo[active] = np.where(below, mid + 1, lo[active])
        hi[active] = np.where(below, hi[active], mid)
    return lo


class HostIndexedHistory(IndexedHistory):
    uses_host_topology = True
    supports_topology_replay = False
    extent_cache = None
    read_metrics = None

    @classmethod
    def from_dataset(cls, *args, block_times=None, **kwargs):
        train, full, batches = super().from_dataset(*args, **kwargs)
        for view, training in ((full, False), (train, True)):
            if block_times is None:
                view._block_times = view.table[2][view.rows[_BLOCK_ROWS - 1::_BLOCK_ROWS].long()].numpy()
            else:
                view._block_times = block_times(training)
        return train, full, batches

    def configure_extent_cache(self, budget, policy):
        from .extent_cache import ExtentCache

        if self.device.type != "cuda" or not budget:
            return
        self.extent_cache = ExtentCache(self.device, budget, policy)

    def _rank(self, start, stop, cutoffs):
        blocks = self._block_times
        if blocks.size:
            first = (start + _BLOCK_ROWS - 1) // _BLOCK_ROWS
            last = stop // _BLOCK_ROWS
            rank = _lower_bound(first, last, cutoffs, blocks.__getitem__)
            start = np.where(rank > first, rank * _BLOCK_ROWS, start)
            stop = np.where(rank < last, (rank + 1) * _BLOCK_ROWS, stop)
        row_ids, ts = self.rows.numpy(), self.table[2].numpy()
        return _lower_bound(start, stop, cutoffs, lambda pos: ts[row_ids[pos]])

    def _query_ends(self, nodes):
        valid = (nodes >= 0) & (nodes < self.num_nodes)
        safe = nodes.clip(0, self.num_nodes - 1)
        offsets = self._offsets.numpy()
        start = offsets[safe].astype(np.int64)
        stop = offsets[safe + 1] if self.counts is None else start + self.counts.numpy()[safe]
        return start, np.where(valid, stop, start)

    def _window_bounds_host(self, nodes, times, widths):
        start, stop = self._query_ends(nodes.numpy())
        cutoffs = times.detach().numpy()
        upper = self._rank(start, stop, cutoffs)
        lower = self._rank(start[:, None], upper[:, None], cutoffs[:, None] - np.asarray(widths, dtype=np.float64))
        return torch.from_numpy(lower), torch.from_numpy(upper)

    def has_history(self, nodes, times):
        start, stop = self._query_ends(nodes.detach().cpu().numpy())
        upper = self._rank(start, stop, times.detach().cpu().numpy())
        return torch.from_numpy(upper > start).to(nodes.device)

    def _recent_rows(self, start, end, k):
        indices = end[:, None] + np.arange(-k, 0, dtype=np.int64)
        valid = indices >= start[:, None]
        result = np.full(indices.shape, -1, dtype=np.int64)
        result[valid] = self.rows.numpy()[indices[valid]]
        return torch.from_numpy(result)

    def recent(self, nodes, times, k, *, include_edge_feat=True):
        host_nodes = nodes.detach().cpu()
        start, stop = self._query_ends(host_nodes.numpy())
        end = self._rank(start, stop, times.detach().cpu().numpy())
        rows = self._recent_rows(start, end, k)
        return self._materialize(host_nodes, rows, nodes.device, include_edge_feat)

    def sample_window(self, nodes, times, width, k, *, strategy="recent", generator=None):
        host_generator = generator
        if nodes.is_cuda and strategy == "uniform":
            rng_device = generator.device if generator is not None else nodes.device
            seed = torch.randint(0, 2**31, (), generator=generator, device=rng_device).item()
            host_generator = torch.Generator().manual_seed(seed)
        result = time_windows.sample(self, nodes.detach().cpu(), times.detach().cpu(),
                                     width, k, strategy, host_generator)
        return result.to(nodes.device)

    def window_aggregates(self, nodes, times, widths, *, partners=None):
        values = time_windows.aggregate(self, nodes.detach().cpu(), times.cpu(), widths,
                                        None if partners is None else partners.detach().cpu())
        device = nodes.device
        return replace(values, counts=values.counts.to(device), latest_age=values.latest_age.to(device),
                       partner_counts=None if values.partner_counts is None else values.partner_counts.to(device))

    def neighbors_from_rows(self, nodes, event_rows, *, include_edge_feat=True):
        if (nodes.ndim != 1 or event_rows.ndim != 2 or event_rows.shape[0] != nodes.numel()
                or event_rows.dtype not in (torch.int32, torch.int64) or event_rows.device != nodes.device):
            raise ValueError("event_rows must be integer rows on the query device")
        return self._materialize(nodes.detach().cpu(), event_rows.cpu(), nodes.device, include_edge_feat)

    def _materialize(self, nodes, rows, device, include_edge_feat):
        if self.read_metrics is not None:
            unique = torch.unique(rows[rows >= 0]).numel()
            topology_row_bytes = sum(col.element_size() for col in self.table[:3])
            self.read_metrics["resolved_topology_bytes"] += unique * topology_row_bytes
            if include_edge_feat:
                features = self.table[3]
                self.read_metrics["resolved_feature_bytes"] += unique * features.shape[1] * features.element_size()
        if self.extent_cache is not None and device.type == "cuda":
            return self._materialize_cached(nodes, rows, device, include_edge_feat)
        src, dst, times, features = self.table
        mask = rows >= 0
        safe = rows.clamp_min(0).long()
        neighbors = torch.where(src[safe] == nodes[:, None], dst[safe], src[safe])
        neighbors = neighbors.int().masked_fill_(~mask, self.PADDING_ID).to(device)
        timestamps = times[safe].masked_fill(~mask, 0).to(device)
        mask = mask.to(device)
        if not include_edge_feat or self.edge_feat_dim == 0:
            values = features.new_empty((*rows.shape, 0), dtype=torch.float32, device=device)
        elif device.type == "cuda" and features.device.type == "cpu":
            if self.host_feature_transfer == "unique":
                values = _unique_host_features(features, rows, mask, self.edge_feat_dim,
                                               self.edge_feature_scale, self._host_feature_cache)
            else:
                values = features[safe].to(device).masked_fill_(~mask.unsqueeze(-1), 0)
                values = decode_features(_pad_features(values, self.edge_feat_dim), self.edge_feature_scale)
        else:
            values = features[safe.to(features.device)].masked_fill(~mask.unsqueeze(-1), 0)
            values = decode_features(_pad_features(values, self.edge_feat_dim), self.edge_feature_scale)
        return NeighborData(neighbors, timestamps, values, mask)

    def _materialize_cached(self, nodes, rows, device, include_edge_feat):
        src, dst, times, features = self.table
        valid = rows >= 0
        unique, inverse = torch.unique(rows[valid].long(), sorted=True, return_inverse=True)
        slots = valid.flatten().nonzero().flatten().to(device)
        inverse = inverse.to(device)
        left, right, ts = self.extent_cache.read("topology", (src, dst, times), unique)
        query_nodes = nodes[:, None].expand_as(rows)[valid].to(device)
        neighbors = torch.full(rows.shape, self.PADDING_ID, dtype=torch.int32, device=device)
        neighbors.flatten()[slots] = torch.where(left[inverse] == query_nodes,
                                                right[inverse], left[inverse]).int()
        timestamps = torch.zeros(rows.shape, dtype=times.dtype, device=device)
        timestamps.flatten()[slots] = ts[inverse]
        width = self.edge_feat_dim if include_edge_feat else 0
        output = features.new_zeros((*rows.shape, width), dtype=torch.float32 if not width else features.dtype,
                                    device=device)
        if width:
            if features.device.type == "cpu" and not features.requires_grad:
                (values,) = self.extent_cache.read("features", (features,), unique)
            else:
                values = features[unique.to(features.device)].to(device)
            output.flatten(0, 1)[slots] = _pad_features(values[inverse], width)
            output = decode_features(output, self.edge_feature_scale)
        return NeighborData(neighbors, timestamps, output, valid.to(device))
