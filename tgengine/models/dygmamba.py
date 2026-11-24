"""Example: DyGMamba — Mamba-based temporal graph model.

Demonstrates how to define a new model in TGEngine:
1. Set gather_spec to declare data needs
2. Implement forward() with neural network logic
"""

from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from tgengine.core.batch import PreparedBatch
from tgengine.core.gather_spec import GatherSpec, NeighborSpec
from tgengine.models.base import EmbeddingBundle, ModelOutput, TemporalModel
from tgengine.nn import BilinearDecoder, MambaSeqEncoder, Time2Vec
from tgengine.nn.edge_time_projection import project_edge_time


class DyGMamba(TemporalModel):
    """Mamba-based temporal graph model for link prediction."""

    supports_compact_edge_features = True
    gather_spec = GatherSpec(
        neighbors=NeighborSpec(k=32, strategy="recency"),
        co_occurrence=False,
    )

    def __init__(self, d_model: int = 172, d_edge: int = 172, n_layers: int = 2,
                 K: int = gather_spec.neighbors.k, batch_endpoints: bool = False,
                 short_scan: bool = False):
        super().__init__()
        self.gather_spec = replace(self.gather_spec, neighbors=NeighborSpec(k=K))
        self.batch_endpoints = batch_endpoints
        self.time_enc = Time2Vec(d_model)
        self.feat_proj = nn.Linear(d_edge + d_model, d_model)
        self.encoder = MambaSeqEncoder(d_model, n_layers, short_scan=short_scan)
        self.decoder = BilinearDecoder(d_model)

    @property
    def supports_batch_replay(self) -> bool:
        return self.encoder._has_mamba

    @property
    def supports_empty_history_compaction(self) -> bool:
        return (
            type(self) is DyGMamba and self.batch_endpoints and self.encoder._has_mamba
            and self.gather_spec.neighbors.k > 0
            and self.gather_spec.neighbors.for_nodes == ("src", "dst", "neg")
        )

    def encode(self, batch: PreparedBatch) -> EmbeddingBundle:
        multi_neg = batch.neg.ndim == 2
        neg_times = batch.time.repeat_interleave(batch.neg.size(1)) if multi_neg else batch.time
        histories = (batch.src_neighbors, batch.dst_neighbors, batch.neg_neighbors)
        sizes = (batch.batch_size, batch.batch_size, neg_times.size(0))
        if (
            self.batch_endpoints and self.encoder._has_mamba
            and batch.time.is_cuda and batch.batch_size > 0
            and batch.src_neighbors is not None
            and all(
                history is not None and history.batch_size == size
                and history.seq_len == batch.src_neighbors.seq_len
                for history, size in zip(histories, sizes, strict=True)
            )
        ):
            timestamps = torch.cat([history.timestamps for history in histories])
            features = torch.cat([history.edge_feats for history in histories])
            mask = torch.cat([history.mask for history in histories])
            queries = torch.cat((batch.time, batch.time, neg_times))
            selection = batch.history_selection
            if selection is None:
                encoded = self._encode_history(timestamps, features, mask, queries)
            else:
                compact = self._encode_history(
                    timestamps.index_select(0, selection), features.index_select(0, selection),
                    mask.index_select(0, selection), queries.index_select(0, selection),
                )
                encoded = compact.new_zeros((timestamps.shape[0], compact.shape[-1])).index_copy(
                    0, selection, compact,
                )
            src, dst, neg = encoded.split(sizes)
        else:
            src = self._encode_neighbors(batch.src_neighbors, batch.time)
            dst = self._encode_neighbors(batch.dst_neighbors, batch.time)
            neg = self._encode_neighbors(batch.neg_neighbors, neg_times)

        if multi_neg:
            neg = neg.unflatten(0, batch.neg.shape)
        return EmbeddingBundle(src=src, dst=dst, neg=neg)

    def forward(self, batch: PreparedBatch) -> ModelOutput:
        embeddings = self.encode(batch)
        pos_score = self.score_pairs(embeddings.src, embeddings.dst)
        neg_src = embeddings.src.unsqueeze(1) if batch.neg.ndim == 2 else embeddings.src
        neg_score = self.score_pairs(neg_src, embeddings.neg)

        loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
        loss += F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))

        return ModelOutput(loss=loss, pos_score=pos_score, neg_score=neg_score)

    def _encode_neighbors(self, nbrs, query_times):
        return self._encode_history(nbrs.timestamps, nbrs.edge_feats, nbrs.mask, query_times)

    def _encode_history(self, timestamps, edge_feats, mask, query_times):
        dt = query_times.unsqueeze(1) - timestamps
        time_feat = self.time_enc(dt)
        seq = project_edge_time(self.feat_proj, edge_feats, time_feat, self.compact_edge_width)
        return self.encoder(seq, mask)

    @property
    def supports_independent_encode(self) -> bool:
        return True

    def encode_nodes(self, neighbors, times):
        return self._encode_neighbors(neighbors, times)

    def score_pairs(self, src_emb, dst_emb):
        return self.decoder(src_emb, dst_emb)
