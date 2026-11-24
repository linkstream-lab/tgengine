"""Immutable temporal history with one feature row per event across both graph views."""

from collections.abc import Sequence
from copy import copy

import numpy as np
import torch
from torch.nn.functional import pad

from . import kernels
from .batch import NeighborData, RawBatch
from .temporal_graph import TemporalGraph


class EventBatches(Sequence):
    def __init__(self, table, start, end, size, width, indices=None, negatives=None, node_features=None):
        self.table = table
        self.node_features = node_features
        self.negatives = negatives
        self.start, self.end = start, end
        self.size, self.width = size, width
        self.indices = range((end - start + size - 1) // size) if indices is None else indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return EventBatches(self.table, self.start, self.end, self.size, self.width,
                                self.indices[index], self.negatives, self.node_features)
        first = self.start + self.indices[index] * self.size
        sl = slice(first, min(self.end, first + self.size))
        src, dst, time, features = self.table
        neg = None if self.negatives is None else self.negatives[self.indices[index]]
        node_feat = self.node_features[src[sl]] if self.node_features is not None else None
        edge_feat = _pad_features(features[sl].to(src.device), self.width)
        return RawBatch(src[sl], dst[sl], time[sl], edge_feat,
                        neg=neg, node_feat=node_feat)

    def with_negatives(self, strategy, graph):
        if self.negatives is not None:
            return self
        sampled = copy(self)
        sampled.negatives = {}
        src, dst, times, _ = self.table
        for i in self.indices:
            first = self.start + i * self.size
            sl = slice(first, min(self.end, first + self.size))
            sampled.negatives[i] = strategy.sample(src[sl], dst[sl], times[sl], graph, None)
        return sampled


def _pad_features(values, width):
    return pad(values, (0, width - values.shape[-1])) if width != values.shape[-1] else values


def _offset_dtype(num_relations):
    return np.int32 if num_relations <= np.iinfo(np.int32).max else np.int64


class IndexedHistory(TemporalGraph):
    @classmethod
    def from_dataset(cls, ds, batch_size, width, device, *, edge_feature_device="device"):
        if ds.inductive_edges is not None or ds.node_labels is not None or ds.edge_labels is not None:
            raise ValueError("Indexed history requires contiguous unlabeled event splits")
        if ds.edge_feat is None or width < ds.edge_feat_dim:
            raise ValueError("Indexed history requires edge features and a sufficient output width")
        if edge_feature_device not in ("cpu", "device"):
            raise ValueError("edge_feature_device must be 'cpu' or 'device'")
        if not ds.num_edges or bool((ds.time[1:] < ds.time[:-1]).any()):
            raise ValueError("Indexed history requires nonempty chronological events")
        graph = cls(ds.num_nodes, width, device)
        dtype = np.int32 if ds.num_edges <= np.iinfo(np.int32).max else np.int64
        num_relations = 2 * ds.num_edges
        nodes = np.empty(num_relations, dtype=ds.src.numpy().dtype)
        rows = np.empty(nodes.shape, dtype=dtype)
        bounds = (0, ds.train_end, ds.val_end, ds.num_edges)
        src, dst, ts = (col.numpy() for col in (ds.src, ds.dst, ds.time))
        for start, end in zip(bounds, bounds[1:]):
            for first in range(start, end, batch_size * 512):
                last = min(end, first + batch_size * 512)
                i = np.arange(last - first)
                new_group = i % batch_size == 0
                new_group[1:] |= ts[first + 1:last] != ts[first:last - 1]
                # Within each batch/timestamp tie the reference orders sources before destinations.
                starts = np.flatnonzero(new_group)
                ends = np.append(starts[1:], len(i))
                sizes = ends - starts
                left = 2 * first + i + np.repeat(starts, sizes)
                right = left + np.repeat(sizes, sizes)
                nodes[left], nodes[right] = src[first:last], dst[first:last]
                rows[left] = rows[right] = i + first
        offset_dtype = _offset_dtype(num_relations)
        offsets = np.empty(ds.num_nodes + 1, dtype=offset_dtype)
        offsets[0] = 0
        np.cumsum(np.bincount(nodes, minlength=ds.num_nodes), out=offsets[1:])
        train_counts = np.bincount(nodes[:2 * ds.train_end], minlength=ds.num_nodes).astype(
            offset_dtype, copy=False,
        )
        order = nodes.argsort(kind="stable")
        graph._offsets = torch.from_numpy(offsets).to(device)
        graph.rows = torch.from_numpy(rows[order]).to(device)
        feature_device = "cpu" if edge_feature_device == "cpu" else device
        topology = tuple(col.to(device) for col in (ds.src, ds.dst, ds.time))
        graph.table = (*topology, ds.edge_feat.to(feature_device))
        graph._num_edges = ds.num_edges
        graph._frozen = True
        graph.counts = None
        train = copy(graph)
        train._num_edges = ds.train_end
        train.counts = torch.from_numpy(train_counts).to(device)
        node_features = ds.node_feat.to(device) if ds.node_feat is not None else None
        batches = [EventBatches(graph.table, a, b, batch_size, width, node_features=node_features)
                   for a, b in zip(bounds, bounds[1:])]
        return train, graph, batches

    @property
    def uses_host_edge_features(self):
        return self.device.type == "cuda" and self.table[3].device.type == "cpu"

    @property
    def supports_topology_replay(self):
        return not self.uses_host_edge_features and super().supports_topology_replay

    def _native_stream_available(self):
        return False

    def advance(self, *args, **kwargs):
        raise RuntimeError("Indexed history is immutable")

    def has_history(self, nodes, times):
        valid = (nodes >= 0) & (nodes < self.num_nodes)
        ids = nodes.long().clamp(0, self.num_nodes - 1)
        starts = self._offsets[ids].long()
        counts = self._offsets[ids + 1] - starts if self.counts is None else self.counts[ids]
        first_rows = self.rows[starts.clamp_max(self.rows.numel() - 1)].long()
        return valid & (counts > 0) & (self.table[2][first_rows] < times)

    def recent(self, nodes, times, k, *, include_edge_feat=True):
        src, dst, event_time, features = self.table
        width = self.edge_feat_dim if include_edge_feat else 0
        if (nodes.is_cuda and kernels.HAS_TRITON and features.device == nodes.device
                and 0 < k <= 1024 and not features.requires_grad):
            return NeighborData(*kernels.indexed_recent_features(
                self._offsets, self.rows, self.table, self.counts, nodes, times, k, width,
            ))
        host_features = include_edge_feat and features.device != nodes.device
        if nodes.is_cuda and kernels.HAS_TRITON:
            ids, ts, mask = kernels.indexed_recent(self._offsets, self.rows, event_time, self.counts,
                                                   nodes, times, k)
            safe = ids.long().clamp_min(0)
        else:
            valid = (nodes >= 0) & (nodes < self.num_nodes)
            n = nodes.long().clamp(0, self.num_nodes - 1)
            start = self._offsets[n].long()
            lo = start
            hi = self._offsets[n + 1] if self.counts is None else lo + self.counts[n]
            for _ in range(self.rows.numel().bit_length()):
                mid = lo + (hi - lo) // 2
                before = event_time[self.rows[mid.clamp_max(self.rows.numel() - 1)].long()] < times
                move = (lo < hi) & before
                hi = torch.where((lo < hi) & ~before, mid, hi)
                lo = torch.where(move, mid + 1, lo)
            slots = lo[:, None] + torch.arange(-k, 0, device=nodes.device)
            mask = valid[:, None] & (slots >= start[:, None])
            safe = self.rows[slots.clamp_min(0)].long()
            ts = event_time[safe].masked_fill(~mask, 0)
        neighbors = torch.where(src[safe] == nodes[:, None], dst[safe], src[safe])
        neighbors = neighbors.int().masked_fill(~mask, self.PADDING_ID)
        if host_features:
            host_rows = safe.reshape(-1).cpu()
            if features.requires_grad:
                packed = torch.index_select(features, 0, host_rows)
            else:
                packed = torch.empty((host_rows.numel(), features.shape[1]), dtype=features.dtype,
                                     device="cpu", pin_memory=True)
                torch.index_select(features, 0, host_rows, out=packed)
            values = packed.to(nodes.device, non_blocking=True).reshape(*mask.shape, features.shape[1])
            values = _pad_features(values.masked_fill_(~mask.unsqueeze(-1), 0), self.edge_feat_dim)
        elif include_edge_feat:
            values = _pad_features(features[safe].masked_fill(~mask.unsqueeze(-1), 0), self.edge_feat_dim)
        else:
            values = features.new_empty((*mask.shape, 0), device=nodes.device)
        return NeighborData(neighbors, ts, values, mask)
