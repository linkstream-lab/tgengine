from __future__ import annotations

import math

import torch
from torch import Tensor

from tgengine.core.batch import NeighborData, PreparedBatch, RawBatch
from tgengine.core.gather_spec import GatherSpec
from tgengine.core.temporal_graph import TemporalGraph
from tgengine.pipeline.negatives import HistoricalNegative, HistoricalNegPool


class DataPipeline:
    """Optimized data preparation pipeline.

    Reads a model's GatherSpec at init time and builds a fused execution plan.
    The prepare() method executes all graph operations in a single optimized pass.
    """

    def __init__(self, spec: GatherSpec, graph: TemporalGraph):
        self.spec = spec
        self.graph = graph

        neighbors = spec.neighbors
        if neighbors.window is not None:
            if type(neighbors.window) not in (int, float) or not math.isfinite(neighbors.window) or neighbors.window < 0:
                raise ValueError("sampling.window must be a finite nonnegative duration")
            if neighbors.k2 or neighbors.strategy not in ("recent", "recency", "uniform"):
                raise ValueError("Time windows support one-hop recency or uniform sampling")
        elif neighbors.strategy not in ("recent", "recency"):
            raise ValueError("Uniform neighbor sampling requires an explicit time window")
        if (neighbors.window is not None or spec.time_windows) and not hasattr(graph, "window_aggregates"):
            raise ValueError("Time windows require an IndexedHistory graph")

    def query_neighbors(self, nodes: Tensor, times: Tensor) -> NeighborData:
        spec = self.spec.neighbors
        if spec.window is not None:
            strategy = "recent" if spec.strategy == "recency" else spec.strategy
            rows = self.graph.sample_window(nodes, times, spec.window, spec.k, strategy=strategy)
            return self.graph.neighbors_from_rows(nodes, rows, include_edge_feat=spec.include_edge_feat)
        if spec.k2:
            return self.graph.recent_2hop(nodes, times, spec.k, spec.k2, include_edge_feat=spec.include_edge_feat)
        return self.graph.recent(nodes, times, spec.k, include_edge_feat=spec.include_edge_feat)

    def prepare(self, raw_batch: RawBatch) -> PreparedBatch:
        """Resolve the model's declared histories and window statistics for one batch."""
        prepared = PreparedBatch(
            src=raw_batch.src, dst=raw_batch.dst, time=raw_batch.time,
            neg=raw_batch.neg if raw_batch.neg is not None else raw_batch.dst.new_empty(0),
            src_neighbors=None, dst_neighbors=None, neg_neighbors=None,
            neg_src=raw_batch.neg_src, node_labels=raw_batch.node_labels,
            edge_labels=raw_batch.edge_labels, node_feat=raw_batch.node_feat,
        )
        if self.spec.neighbors.for_nodes:
            self._fill_neighbors(raw_batch, prepared)
        if self.spec.co_occurrence:
            if prepared.src_neighbors is not None and prepared.dst_neighbors is not None:
                prepared.co_occurrence = self._co_occur_from_neighbors(prepared.src_neighbors, prepared.dst_neighbors)
            elif self.spec.neighbors.window is None:
                prepared.co_occurrence = self.graph.co_neighbors(prepared.src, prepared.dst, prepared.time,
                                                                 k=self.spec.neighbors.k)
            else:
                nodes = torch.cat((prepared.src, prepared.dst))
                history = self.query_neighbors(nodes, prepared.time.repeat(2))
                b = prepared.batch_size
                prepared.co_occurrence = self._count_shared(history.neighbor_ids[:b], history.neighbor_ids[b:],
                                                            history.mask[:b], history.mask[b:])
        if self.spec.time_windows:
            prepared.pair_window_features = self._window_features(prepared)
        return prepared

    def _window_features(self, batch: PreparedBatch) -> Tensor:
        src, dst, times = batch.src, batch.dst, batch.time
        if batch.neg.numel():
            neg_src = src if batch.neg_src is None else batch.neg_src
            repeats = batch.neg.shape[1] if batch.neg.ndim == 2 else 1
            src = torch.cat((src, neg_src.repeat_interleave(repeats)))
            dst = torch.cat((dst, batch.neg.flatten()))
            times = torch.cat((times, times.repeat_interleave(repeats)))
        nodes, partners = torch.cat((src, dst)), torch.cat((dst, src))
        stats = self.graph.window_aggregates(nodes, times.repeat(2), self.spec.time_windows, partners=partners)
        values = torch.stack((stats.counts.float(), stats.latest_age.float(), stats.partner_counts.float()), -1)
        return values.reshape(2, src.numel(), len(self.spec.time_windows), 3).transpose(0, 1)

    def _fill_neighbors(self, raw_batch: RawBatch, prepared: PreparedBatch):
        k2 = self.spec.neighbors.k2
        node_groups = []
        group_sizes = []

        if "src" in self.spec.neighbors.for_nodes:
            node_groups.append(raw_batch.src)
            group_sizes.append(raw_batch.src.shape[0])
        if "dst" in self.spec.neighbors.for_nodes:
            node_groups.append(raw_batch.dst)
            group_sizes.append(raw_batch.dst.shape[0])
        if "neg" in self.spec.neighbors.for_nodes and raw_batch.neg is not None:
            neg_flat = raw_batch.neg.reshape(-1) if raw_batch.neg.ndim > 1 else raw_batch.neg
            node_groups.append(neg_flat)
            group_sizes.append(neg_flat.shape[0])
        if "neg" in self.spec.neighbors.for_nodes and raw_batch.neg_src is not None:
            node_groups.append(raw_batch.neg_src)
            group_sizes.append(raw_batch.neg_src.shape[0])

        if not node_groups:
            return
        all_nodes = torch.cat(node_groups)
        times_list = []
        if "src" in self.spec.neighbors.for_nodes:
            times_list.append(raw_batch.time)
        if "dst" in self.spec.neighbors.for_nodes:
            times_list.append(raw_batch.time)
        if "neg" in self.spec.neighbors.for_nodes and raw_batch.neg is not None:
            if raw_batch.neg.ndim > 1:
                times_list.append(raw_batch.time.unsqueeze(1).expand_as(raw_batch.neg).reshape(-1))
            else:
                times_list.append(raw_batch.time)
        if "neg" in self.spec.neighbors.for_nodes and raw_batch.neg_src is not None:
            times_list.append(raw_batch.time)
        all_times = torch.cat(times_list)

        all_neighbors = self.query_neighbors(all_nodes, all_times)

        splits = torch.split_with_sizes(all_neighbors.neighbor_ids, group_sizes, dim=0)
        time_splits = torch.split_with_sizes(all_neighbors.timestamps, group_sizes, dim=0)
        feat_splits = torch.split_with_sizes(all_neighbors.edge_feats, group_sizes, dim=0)
        mask_splits = torch.split_with_sizes(all_neighbors.mask, group_sizes, dim=0)

        hop2_id_splits = hop2_time_splits = hop2_feat_splits = hop2_mask_splits = None
        if k2 > 0:
            hop2_id_splits = torch.split_with_sizes(all_neighbors.hop2_ids, group_sizes, dim=0)
            hop2_time_splits = torch.split_with_sizes(all_neighbors.hop2_times, group_sizes, dim=0)
            hop2_feat_splits = torch.split_with_sizes(all_neighbors.hop2_feats, group_sizes, dim=0)
            hop2_mask_splits = torch.split_with_sizes(all_neighbors.hop2_mask, group_sizes, dim=0)

        def _build_nbr(idx: int) -> NeighborData:
            nd = NeighborData(splits[idx], time_splits[idx], feat_splits[idx], mask_splits[idx])
            if k2 > 0:
                nd.hop2_ids = hop2_id_splits[idx]
                nd.hop2_times = hop2_time_splits[idx]
                nd.hop2_feats = hop2_feat_splits[idx]
                nd.hop2_mask = hop2_mask_splits[idx]
            return nd

        idx = 0
        src_nbrs = dst_nbrs = neg_nbrs = neg_src_nbrs = None

        if "src" in self.spec.neighbors.for_nodes:
            src_nbrs = _build_nbr(idx)
            idx += 1
        if "dst" in self.spec.neighbors.for_nodes:
            dst_nbrs = _build_nbr(idx)
            idx += 1
        if "neg" in self.spec.neighbors.for_nodes and raw_batch.neg is not None:
            neg_nbrs = _build_nbr(idx)
            idx += 1
        if "neg" in self.spec.neighbors.for_nodes and raw_batch.neg_src is not None:
            neg_src_nbrs = _build_nbr(idx)
            idx += 1

        prepared.src_neighbors = src_nbrs
        prepared.dst_neighbors = dst_nbrs
        prepared.neg_neighbors = neg_nbrs
        prepared.neg_src_neighbors = neg_src_nbrs

    def prepare_with_hist_neg(self, raw_batch: RawBatch, num_nodes: int) -> PreparedBatch:
        """Sample a negative from the source's recent window, or uniformly for an empty window."""
        k = self.spec.neighbors.k
        B = raw_batch.src.shape[0]
        t = raw_batch.time

        # Phase 1: fused src + dst query
        sd_all = self.query_neighbors(torch.cat([raw_batch.src, raw_batch.dst]), torch.cat([t, t]))
        src_nbrs = NeighborData(
            sd_all.neighbor_ids[:B],
            sd_all.timestamps[:B],
            sd_all.edge_feats[:B],
            sd_all.mask[:B],
        )
        dst_nbrs = NeighborData(
            sd_all.neighbor_ids[B:],
            sd_all.timestamps[B:],
            sd_all.edge_feats[B:],
            sd_all.mask[B:],
        )

        counts = src_nbrs.mask.sum(dim=1)
        # Valid neighbors are right-aligned, with the latest event at k - 1.
        offsets = (torch.rand(B, device=t.device) * counts).long().clamp_max(k - 1)
        history = src_nbrs.neighbor_ids.gather(1, (k - 1 - offsets)[:, None]).flatten().long()
        neg = torch.where(counts > 0, history, torch.randint(num_nodes, (B,), device=t.device))

        # Phase 2: neg neighbor query
        neg_nbrs_raw = self.query_neighbors(neg, t)
        neg_nbrs = NeighborData(
            neg_nbrs_raw.neighbor_ids,
            neg_nbrs_raw.timestamps,
            neg_nbrs_raw.edge_feats,
            neg_nbrs_raw.mask,
        )

        co_occur = None
        if self.spec.co_occurrence:
            co_occur = DataPipeline._co_occur_from_neighbors(src_nbrs, dst_nbrs)

        prepared = PreparedBatch(
            src=raw_batch.src,
            dst=raw_batch.dst,
            neg=neg,
            time=t,
            src_neighbors=src_nbrs,
            dst_neighbors=dst_nbrs,
            neg_neighbors=neg_nbrs,
            co_occurrence=co_occur,
            node_labels=raw_batch.node_labels,
            edge_labels=raw_batch.edge_labels,
            node_feat=raw_batch.node_feat,
        )

        if self.spec.time_windows:
            prepared.pair_window_features = self._window_features(prepared)
        return prepared

    @staticmethod
    def _co_occur_from_neighbors(src_nbrs: NeighborData, dst_nbrs: NeighborData) -> Tensor:
        """Compute co-occurrence counts from already-queried neighbor sets.

        Avoids a redundant graph.recent() call — reuses src/dst NeighborData
        that the main fused query already produced.

        Returns (B,) float tensor of shared-neighbor counts.
        """
        return DataPipeline._count_shared(src_nbrs.neighbor_ids, dst_nbrs.neighbor_ids,
                                          src_nbrs.mask, dst_nbrs.mask)

    @staticmethod
    def _count_shared(src_ids, dst_ids, src_mask, dst_mask):
        eq = src_ids.unsqueeze(2) == dst_ids.unsqueeze(1)           # (B, k, k)
        valid = src_mask.unsqueeze(2) & dst_mask.unsqueeze(1)
        return (eq & valid).any(dim=2).float().sum(dim=1)            # (B,)


# Import after DataPipeline is defined to avoid circular import
from tgengine.pipeline.async_pipeline import AsyncDataPipeline  # noqa: E402
