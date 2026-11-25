"""Immutable temporal history with one feature row per event across both graph views."""

from collections.abc import Sequence
from copy import copy

import numpy as np
import torch
from torch.nn.functional import pad

from .. import kernels, time_windows
from . import row_materialization
from ..batch import NeighborData, RawBatch
from .edge_encoding import decode_features, validate_edge_feature_encoding
from .host_feature_cache import HostFeatureCache
from .temporal_graph import TemporalGraph


class EventBatches(Sequence):
    def __init__(self, table, start, end, size, width, indices=None, negatives=None, node_features=None,
                 edge_feature_scale=None, node_feature_scale=None, device=None):
        self.table = table
        self.device = table[0].device if device is None else torch.device(device)
        self._load_current_features = True
        self.node_feature_scale = node_feature_scale
        self.node_features = node_features
        self.edge_feature_scale = edge_feature_scale
        self.negatives = negatives
        self.start, self.end = start, end
        self.size, self.width = size, width
        self.indices = range((end - start + size - 1) // size) if indices is None else indices

    def __len__(self):
        return len(self.indices)

    def batch_length(self, index):
        first = self.start + self.indices[index] * self.size
        return min(self.size, self.end - first)

    def __getitem__(self, index):
        if isinstance(index, slice):
            view = copy(self)
            view.indices = self.indices[index]
            return view
        first = self.start + self.indices[index] * self.size
        sl = slice(first, min(self.end, first + self.size))
        src, dst, time = (column[sl].to(self.device) for column in self.table[:3])
        features = self.table[3]
        neg = None if self.negatives is None else self.negatives[self.indices[index]]
        node_feat = self.node_features[src] if self.node_features is not None else None
        if self.node_feature_scale is not None:
            node_feat = decode_features(node_feat, self.node_feature_scale)
        edge_feat = None
        if self._load_current_features:
            edge_feat = _pad_features(decode_features(features[sl].to(src.device), self.edge_feature_scale),
                                      self.width)
        return RawBatch(src, dst, time, edge_feat,
                        neg=neg, node_feat=node_feat)

    def without_current_edge_features(self):
        """Share history features while omitting the raw event payload used by evolve()."""
        view = copy(self)
        view._load_current_features = False
        return view

    def with_negatives(self, strategy, graph):
        if self.negatives is not None:
            return self
        sampled = copy(self)
        sampled.negatives = {}
        src, dst, times, _ = self.table
        for i in self.indices:
            first = self.start + i * self.size
            sl = slice(first, min(self.end, first + self.size))
            sampled.negatives[i] = strategy.sample(src[sl].to(self.device), dst[sl].to(self.device), times[sl].to(self.device), graph, None)
        return sampled


def _pad_features(values, width):
    return pad(values, (0, width - values.shape[-1])) if width != values.shape[-1] else values


def _place_features(features, device, placement, reserve):
    if placement == "cpu":
        return features.cpu()
    if placement == "device" or device.type != "cuda" or features.device == device:
        return features.to(device)
    free, _ = torch.cuda.mem_get_info(device)
    if features.nbytes + reserve <= free:
        try:
            return features.to(device)
        except torch.cuda.OutOfMemoryError:
            pass
    return features.cpu()


def _transfer_feature_rows(features, rows, device):
    if features.requires_grad:
        return torch.index_select(features, 0, rows).to(device, non_blocking=True)

    shape = (rows.numel(), features.shape[1])
    chunk_bytes = 2 * 1024**2
    row_bytes = shape[1] * features.element_size()
    if shape[0] * row_bytes <= chunk_bytes:
        packed = torch.empty(shape, dtype=features.dtype, device="cpu", pin_memory=True)
        torch.index_select(features, 0, rows, out=packed)
        return packed.to(device, non_blocking=True)

    chunk_rows = max(1, chunk_bytes // row_bytes)
    output = torch.empty(shape, dtype=features.dtype, device=device)
    packed = torch.empty((chunk_rows, shape[1]), dtype=features.dtype, device="cpu", pin_memory=True)
    stream = torch.cuda.current_stream(device)
    for start in range(0, len(rows), chunk_rows):
        block = slice(start, min(start + chunk_rows, len(rows)))
        staging = packed[:block.stop - start]
        torch.index_select(features, 0, rows[block], out=staging)
        output[block].copy_(staging, non_blocking=True)
        if block.stop < len(rows):
            stream.synchronize()
    return output


def _unique_host_features(features, event_rows, mask, width, scale, cache):
    device = mask.device
    rows, inverse = torch.unique(event_rows, sorted=True, return_inverse=True)
    host_rows = rows.cpu()
    inverse = inverse.to(device)
    padding = host_rows.numel() > 0 and host_rows[0].item() == -1
    host_rows = host_rows[int(padding):]
    if cache is not None and cache.nbytes:
        cached = cache.lookup(features, host_rows, inverse, width, padding, scale,
                              _transfer_feature_rows, device_rows=rows[int(padding):].to(device))
        if cached is not None:
            return cached
    unpack_int8 = kernels.unpack_int8_host_features if scale is not None and kernels.HAS_TRITON else None
    if unpack_int8 is not None:
        if not host_rows.numel():
            return features.new_zeros((*event_rows.shape, width), dtype=torch.float32, device=device)
        packed = _transfer_feature_rows(features, host_rows, device)
        return unpack_int8(packed, inverse, width, padding, scale)
    if not host_rows.numel() and not features.requires_grad:
        values = features.new_zeros((*event_rows.shape, features.shape[1]), device=device)
    else:
        packed = _transfer_feature_rows(features, host_rows, device)
        if packed.size(0) == 0:
            # Empty index_select preserves the gradient connection when the whole query is padded.
            values = packed.new_zeros((*event_rows.shape, features.shape[1])) + packed.sum()
        else:
            if padding:
                inverse = (inverse - 1).clamp_min_(0)
            values = packed[inverse].masked_fill_(~mask.unsqueeze(-1), 0)
    return decode_features(_pad_features(values, width), scale)


def _offset_dtype(num_relations):
    return np.int32 if num_relations <= np.iinfo(np.int32).max else np.int64


def _history_offsets(counts, dtype):
    offsets = np.empty(counts.size + 1, dtype=dtype)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return offsets


def _event_table(ds, scale):
    features = ds.edge_feat
    if features is None:
        features = torch.empty((ds.num_edges, 0), dtype=torch.float32)
    table = ds.src, ds.dst, ds.time, features
    extra = ds.inductive_edges
    if extra is None:
        return table
    if extra.get("edge_feature_scale", scale) != scale:
        raise ValueError("Inductive edges must use the same edge_feature_scale as the dataset")
    extra_src, extra_dst, extra_time = (extra[name] for name in ("src", "dst", "time"))
    extra_features = extra["edge_feat"]
    shape = (extra_src.numel(), features.shape[1])
    if extra_features is None:
        extra_features = features.new_zeros(shape)
    elif extra_features.shape != shape or extra_features.dtype != features.dtype:
        raise ValueError("Inductive edge features must match the dataset width and dtype")
    if extra_src.numel() == 0:
        return table
    return tuple(torch.cat((main, held_out))
                 for main, held_out in zip(table, (extra_src, extra_dst, extra_time, extra_features), strict=True))


def build_index_arrays(ds, batch_size, scale):
    table = _event_table(ds, scale)
    num_events = table[0].numel()
    src, dst, ts = (col.numpy() for col in table[:3])
    chronological = bool(np.all(ts[1:ds.num_edges] >= ts[:ds.num_edges - 1]))
    dtype = _offset_dtype(num_events)
    num_relations = 2 * num_events
    nodes = np.empty(num_relations, dtype=src.dtype)
    rows = np.empty(nodes.shape, dtype=dtype)
    bounds = (0, ds.train_end, ds.val_end, ds.num_edges)
    for start, end in zip(bounds, bounds[1:]):
        for first in range(start, end, batch_size * 512):
            last = min(end, first + batch_size * 512)
            i = np.arange(last - first)
            new_group = i % batch_size == 0
            if chronological:
                # Splitting monotonic batches at timestamp boundaries preserves the stable tie order.
                new_group[1:] |= ts[first + 1:last] != ts[first:last - 1]
            starts = np.flatnonzero(new_group)
            ends = np.append(starts[1:], len(i))
            sizes = ends - starts
            left = 2 * first + i + np.repeat(starts, sizes)
            right = left + np.repeat(sizes, sizes)
            nodes[left], nodes[right] = src[first:last], dst[first:last]
            rows[left] = rows[right] = i + first
    offset_dtype = _offset_dtype(num_relations)
    train_size = 2 * ds.train_end
    train_nodes = nodes[:train_size]
    train_counts = np.bincount(train_nodes, minlength=ds.num_nodes).astype(offset_dtype, copy=False)
    train_offsets = train_rows = None
    if num_events > ds.num_edges:
        # The eval graph appends all held-out edges as a single batch before stable time sorting.
        split = ds.num_edges + num_events
        nodes[2 * ds.num_edges:split], nodes[split:] = src[ds.num_edges:], dst[ds.num_edges:]
        rows[2 * ds.num_edges:split] = rows[split:] = np.arange(ds.num_edges, num_events, dtype=dtype)
    if not chronological or num_events > ds.num_edges:
        order = np.lexsort((ts[rows], nodes))
        train_offsets = torch.from_numpy(_history_offsets(train_counts, offset_dtype))
        train_order = (
            train_nodes.argsort(kind="stable") if chronological
            else np.lexsort((ts[rows[:train_size]], train_nodes))
        )
        train_rows = torch.from_numpy(rows[train_order])
    else:
        order = nodes.argsort(kind="stable")
    offsets = _history_offsets(np.bincount(nodes, minlength=ds.num_nodes), offset_dtype)
    offsets = torch.from_numpy(offsets)
    rows = torch.from_numpy(rows[order])
    return table, offsets, rows, torch.from_numpy(train_counts), train_offsets, train_rows


class IndexedHistory(TemporalGraph):
    @classmethod
    def from_dataset(cls, ds, batch_size, width, device, *, edge_feature_device="device",
                     edge_feature_scale=None, training_reserve_bytes=0, host_feature_transfer="dense",
                     host_feature_cache_bytes=0, stored_index=None):
        if ds.node_labels is not None or ds.edge_labels is not None:
            raise ValueError("Indexed history requires contiguous unlabeled event splits")
        if width < ds.edge_feat_dim or (ds.edge_feat is None and width != 0):
            raise ValueError("Indexed history requires a sufficient edge feature width")
        if edge_feature_device not in ("auto", "cpu", "device"):
            raise ValueError("edge_feature_device must be 'auto', 'cpu' or 'device'")
        if host_feature_transfer not in ("dense", "unique"):
            raise ValueError("host_feature_transfer must be 'dense' or 'unique'")
        if (isinstance(training_reserve_bytes, bool) or not isinstance(training_reserve_bytes, int)
                or training_reserve_bytes < 0):
            raise ValueError("training_reserve_bytes must be a nonnegative integer")
        dataset_scale = getattr(ds, "edge_feature_scale", None)
        if edge_feature_scale is None:
            edge_feature_scale = dataset_scale
        elif dataset_scale is not None and dataset_scale != edge_feature_scale:
            raise ValueError("edge_feature_scale must match the dataset encoding")
        if edge_feature_scale is not None:
            edge_feature_scale = validate_edge_feature_encoding(
                "int8" if ds.edge_feat is not None and ds.edge_feat.dtype == torch.int8 else None,
                edge_feature_scale,
            )
        if not ds.num_edges:
            raise ValueError("Indexed history requires nonempty events")
        graph = cls(ds.num_nodes, width, device)
        layout = build_index_arrays(ds, batch_size, edge_feature_scale) if stored_index is None else stored_index
        table, offsets, rows, counts, train_offsets, train_rows = layout
        if stored_index is not None and table[0].numel() < ds.num_edges:
            raise ValueError("Stored index has fewer events than the dataset")
        num_events = table[0].numel()
        index_device = "cpu" if graph.uses_host_topology else graph.device
        graph._offsets = offsets.to(index_device)
        graph.rows = rows.to(index_device)
        if not graph.uses_host_topology:
            graph.rows = graph.rows.contiguous()
        topology = tuple(col.to(index_device) for col in table[:3])
        counts = counts.to(index_device)
        node_features = ds.node_feat.to(device) if ds.node_feat is not None else None
        graph.edge_feature_scale = edge_feature_scale
        graph.host_feature_transfer = host_feature_transfer
        graph.table = (*topology, _place_features(table[3], graph.device,
                                                edge_feature_device, training_reserve_bytes))
        graph._host_cache_enabled = True
        graph._host_feature_cache = HostFeatureCache()
        graph.configure_host_feature_cache(host_feature_cache_bytes, training_reserve_bytes=training_reserve_bytes)
        graph._num_edges = num_events
        graph._frozen = True
        graph.counts = None
        train = copy(graph)
        train._num_edges = ds.train_end
        train.counts = counts
        if train_offsets is not None:
            train._offsets = train_offsets.to(index_device)
        if train_rows is not None:
            train.rows = train_rows.to(index_device)
            if not train.uses_host_topology:
                train.rows = train.rows.contiguous()
        bounds = (0, ds.train_end, ds.val_end, ds.num_edges)
        batches = [EventBatches(graph.table, a, b, batch_size, width, node_features=node_features,
                                edge_feature_scale=edge_feature_scale, node_feature_scale=ds.node_feature_scale,
                                device=graph.device)
                   for a, b in zip(bounds, bounds[1:])]
        return train, graph, batches

    uses_host_topology = False

    @property
    def uses_host_edge_features(self):
        return self.device.type == "cuda" and self.table[3].device.type == "cpu"

    def configure_host_feature_cache(self, budget_bytes, *, training_reserve_bytes=0):
        """Set the shared device byte budget for the train and evaluation views."""
        for name, value in (("host_feature_cache_bytes", budget_bytes),
                            ("training_reserve_bytes", training_reserve_bytes)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        budget = budget_bytes if self.host_feature_transfer == "unique" else 0
        self._host_cache_enabled = True
        self._host_feature_cache.configure(self.table[3], self.device, budget,
                                           training_reserve_bytes)

    @property
    def host_feature_cache_bytes(self):
        return self._host_feature_cache.nbytes

    @property
    def host_feature_cache_stats(self):
        """Cumulative cache hits and misses for distinct requested event rows."""
        return self._host_feature_cache.stats

    @property
    def host_feature_cache_refill_bytes(self):
        return self._host_feature_cache.refill_bytes

    @property
    def supports_topology_replay(self):
        return not self.uses_host_edge_features and super().supports_topology_replay

    def _native_stream_available(self):
        return False

    def advance(self, *args, **kwargs):
        raise RuntimeError("Indexed history is immutable")

    def has_history(self, nodes, times):
        if not self.rows.numel():
            return torch.zeros_like(nodes, dtype=torch.bool)
        valid = (nodes >= 0) & (nodes < self.num_nodes)
        ids = nodes.long().clamp(0, self.num_nodes - 1)
        starts = self._offsets[ids].long()
        counts = self._offsets[ids + 1] - starts if self.counts is None else self.counts[ids]
        first_rows = self.rows[starts.clamp_max(self.rows.numel() - 1)].long()
        return valid & (counts > 0) & (self.table[2][first_rows] < times)

    def window_aggregates(self, nodes, times, widths, *, partners=None):
        """Return counts and latest age in each [time - width, time) interval.

        Empty intervals have age zero. Partner counts are returned when partners
        are supplied. A self-loop contributes two incidences.
        """
        return time_windows.aggregate(self, nodes, times, widths, partners)

    def sample_window(self, nodes, times, width, k, *, strategy="recent", generator=None):
        """Return right-aligned event rows in CSR order with -1 padding.

        Sampling is over incidences in [time - width, time). A self-loop has two
        incidences that share an event row. Uniform sampling selects incidences
        without replacement.
        """
        return time_windows.sample(self, nodes, times, width, k, strategy, generator)

    def neighbors_from_rows(self, nodes, event_rows, *, include_edge_feat=True):
        """Materialize indexed neighbors and features from sampled event rows."""
        if nodes.ndim != 1 or event_rows.ndim != 2 or event_rows.shape[0] != nodes.numel():
            raise ValueError("event_rows must have one row per query node")
        if event_rows.dtype not in (torch.int32, torch.int64):
            raise ValueError("event_rows must contain int32 or int64 row IDs")
        if nodes.device != self.table[0].device or event_rows.device != nodes.device:
            raise ValueError("queries must be on the indexed history device")
        fused = row_materialization.try_materialize(
            self.table, nodes, event_rows, self.edge_feat_dim, self.edge_feature_scale,
            self.PADDING_ID, include_edge_feat,
        )
        if fused is not None:
            return fused
        mask = event_rows >= 0
        safe = event_rows.long().clamp_min(0)
        timestamps = self.table[2][safe].masked_fill(~mask, 0)
        return self._neighbors_from_rows(nodes, event_rows, safe, timestamps, mask, include_edge_feat)

    def recent(self, nodes, times, k, *, include_edge_feat=True):
        _, _, event_time, features = self.table
        width = self.edge_feat_dim if include_edge_feat else 0
        if not self.rows.numel():
            result = self._empty_neighbor_data(nodes.numel(), k, nodes.device, width)
            result.timestamps = result.timestamps.to(event_time.dtype)
            return result
        if (nodes.is_cuda and kernels.HAS_TRITON and features.device == nodes.device
                and 0 < k <= 1024 and not features.requires_grad):
            fused_scale = self.edge_feature_scale if width and features.dtype == torch.int8 else None
            ids, ts, values, mask = kernels.indexed_recent_features(
                self._offsets, self.rows, self.table, self.counts, nodes, times, k, width, scale=fused_scale,
            )
            if fused_scale is None:
                values = decode_features(values, self.edge_feature_scale)
            return NeighborData(ids, ts, values, mask)
        host_features = include_edge_feat and features.device != nodes.device
        if nodes.is_cuda and kernels.HAS_TRITON and k > 0:
            event_rows, ts, mask = kernels.indexed_recent(self._offsets, self.rows, event_time,
                                                          self.counts, nodes, times, k)
            safe = event_rows.long().clamp_min(0)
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
            event_rows = self.rows[slots.clamp_min(0)]
            safe = event_rows.long()
            ts = event_time[safe].masked_fill(~mask, 0)
            if host_features and self.host_feature_transfer == "unique":
                event_rows = event_rows.masked_fill(~mask, -1)
        return self._neighbors_from_rows(nodes, event_rows, safe, ts, mask, include_edge_feat)

    def _neighbors_from_rows(self, nodes, event_rows, safe, ts, mask, include_edge_feat):
        src, dst, _, features = self.table
        neighbors = torch.where(src[safe] == nodes[:, None], dst[safe], src[safe])
        neighbors = neighbors.int().masked_fill(~mask, self.PADDING_ID)
        if not include_edge_feat or (self.edge_feat_dim == 0 and not features.requires_grad):
            values = features.new_empty((*mask.shape, 0), device=nodes.device)
        elif features.device != nodes.device:
            if self.host_feature_transfer == "unique":
                values = _unique_host_features(features, event_rows, mask, self.edge_feat_dim,
                                               self.edge_feature_scale,
                                               self._host_feature_cache if self._host_cache_enabled else None)
                return NeighborData(neighbors, ts, values, mask)
            packed = _transfer_feature_rows(features, safe.reshape(-1).cpu(), nodes.device)
            values = packed.reshape(*mask.shape, features.shape[1])
            values = _pad_features(values.masked_fill_(~mask.unsqueeze(-1), 0), self.edge_feat_dim)
        else:
            values = _pad_features(features[safe].masked_fill(~mask.unsqueeze(-1), 0), self.edge_feat_dim)
        return NeighborData(neighbors, ts, decode_features(values, self.edge_feature_scale), mask)
