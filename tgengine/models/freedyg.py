"""FreeDyG: MLP-Mixer based temporal graph model with 4-channel encoding.

Faithful adaptation of the FreeDyG paper to TGEngine's PreparedBatch interface.

Architecture highlights:
  - 4 feature channels per token: edge, time, node (optional), NIF
  - NIF (Neighbor Interaction Frequency) = vectorized co-occurrence encoding,
    same mechanism as DyGFormer Section 4.1 but applied per-position
  - Each channel projected to d_channel, then concatenated → reduce to d_channel
  - FreeDyGMixerLayer: FFT FilterLayer + token-mixing + channel-mixing
  - Learned weighted aggregation (vs. mean pool in GraphMixer)
  - Two-pass forward like DyGFormer: (src,dst) and (src,neg) pairs
  - supports_independent_encode=False because NIF is pair-dependent
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tgengine.core.batch import NeighborData, PreparedBatch
from tgengine.core.kernels import pair_frequencies
from tgengine.core.gather_spec import GatherSpec, NeighborSpec
from tgengine.models.base import EmbeddingBundle, ModelOutput, TemporalModel
from tgengine.nn.co_neighbor import EndpointChannels
from tgengine.nn import FixedCosineTimeEncoder, MergeDecoder
from tgengine.nn.mlp_mixer import FreeDyGMixerLayer

PADDING_ID = -1


class _NIFEncoder(nn.Module):
    """Encode FreeDyG interaction frequencies with its direct-endpoint adjustment."""

    def __init__(self, d_out: int):
        super().__init__()
        # Each scalar encoded independently, then summed (same as DyGFormer)
        self.proj = nn.Sequential(
            nn.Linear(1, d_out),
            nn.ReLU(),
            nn.Linear(d_out, d_out),
        )

    def forward(self, a_ids: Tensor, b_ids: Tensor, src: Tensor, dst: Tensor) -> Tuple[Tensor, Tensor]:
        a, b = pair_frequencies(a_ids, b_ids)
        # FreeDyG copies the opposite endpoint's observed frequency into both maps.
        # For a self-loop the source-map update happens first and the right history wins if present.
        direct_a = (a_ids == dst[:, None]) & ((src != dst)[:, None] | (a[..., 1] == 0))
        a[..., 1] = torch.where(direct_a, a[..., 0], a[..., 1])
        b[..., 0] = torch.where(b_ids == src[:, None], b[..., 1], b[..., 0])
        a_feat = self.proj(a.unsqueeze(-1)).sum(dim=2)
        b_feat = self.proj(b.unsqueeze(-1)).sum(dim=2)
        return (a_feat.masked_fill((a_ids == PADDING_ID).unsqueeze(-1), 0.0),
                b_feat.masked_fill((b_ids == PADDING_ID).unsqueeze(-1), 0.0))


class FreeDyG(TemporalModel):
    """FreeDyG: 4-channel MLP-Mixer temporal graph model.

    Args:
        d_model: Output embedding dimension.
        d_edge: Edge feature dimension.
        d_time: Time encoding dimension.
        d_nif: NIF feature dimension per position (projected from 2 scalars).
        K: Max neighbors per node.
        num_layers: Number of FreeDyGMixerLayer blocks.
        dropout: Dropout rate.
        token_expansion: Token FFN expansion factor (default 0.5).
        channel_expansion: Channel FFN expansion factor (default 4.0).
        node_raw_features: Optional (num_nodes, d_node) feature matrix. Non-trainable.
    """

    def __init__(
        self,
        d_model: int = 172,
        d_edge: int = 172,
        d_time: int = 100,
        d_nif: int = 172,
        K: int = 32,
        num_layers: int = 2,
        dropout: float = 0.1,
        token_expansion: float = 0.5,
        channel_expansion: float = 4.0,
        node_raw_features: Optional[Tensor] = None,
    ):
        super().__init__()
        self.K = K
        self.gather_spec = GatherSpec(
            neighbors=NeighborSpec(k=K, strategy="recency"),
            co_occurrence=False,  # NIF computed internally from neighbor_ids
        )

        self.time_enc = FixedCosineTimeEncoder(d_time, learnable=False)
        self.nif_enc = _NIFEncoder(d_nif)

        # Channel projections → d_edge each (as in reference)
        self.proj_edge = nn.Linear(d_edge, d_edge)
        self.proj_time = nn.Linear(d_time, d_edge)
        self.proj_nif  = nn.Linear(d_nif,  d_edge)

        if node_raw_features is not None:
            d_node = node_raw_features.shape[1]
            node_buf = torch.cat([
                torch.zeros(1, d_node, dtype=node_raw_features.dtype),
                node_raw_features,
            ], dim=0)
            self.register_buffer("node_raw_features", node_buf)
            self.proj_node = nn.Linear(d_node, d_edge)
            self._has_node_feat = True
        else:
            self.node_raw_features = None
            self._has_node_feat = False
            d_node = 0

        n_channels = 3 + (1 if self._has_node_feat else 0)
        self.reduce = nn.Linear(n_channels * d_edge, d_edge)

        self.mixers = nn.ModuleList([
            FreeDyGMixerLayer(K, d_edge, token_expansion, channel_expansion, dropout)
            for _ in range(num_layers)
        ])

        # Weighted aggregation (learned attention per position)
        self.weightagg = nn.Linear(d_edge, 1)

        self.out_proj = nn.Linear(d_edge, d_model)
        self.decoder = MergeDecoder(d_model)

    def encode(self, batch: PreparedBatch) -> EmbeddingBundle:
        left = self._endpoint(batch.src_neighbors, batch.time)
        right = self._endpoint(batch.dst_neighbors, batch.time)
        src, dst = self._encode_pair(left, right, batch.src, batch.dst)
        neg_left = left if batch.neg_src_neighbors is None else self._endpoint(batch.neg_src_neighbors, batch.time)
        neg_src_id = batch.src if batch.neg_src is None else batch.neg_src
        neg_time = batch.time
        neg_nodes = batch.neg.flatten() if batch.neg.ndim == 2 else batch.neg
        if batch.neg.ndim == 2 and batch.neg.size(1) != 1:
            repeats = batch.neg.size(1)
            neg_time = neg_time.repeat_interleave(repeats)
            neg_src_id = neg_src_id.repeat_interleave(repeats)
            neg_left = neg_left.repeat_pairs(repeats)
        neg_right = self._endpoint(batch.neg_neighbors, neg_time)
        src_for_neg, neg = self._encode_pair(neg_left, neg_right, neg_src_id, neg_nodes)
        if batch.neg.ndim == 2:
            src_for_neg = src_for_neg.unflatten(0, batch.neg.shape)
            neg = neg.unflatten(0, batch.neg.shape)
        return EmbeddingBundle(src=src, dst=dst, neg=neg, src_for_neg=src_for_neg)

    def forward(self, batch: PreparedBatch) -> ModelOutput:
        pair = self.encode(batch)
        pos_score = self.decoder(pair.src, pair.dst)
        neg_score = self.decoder(pair.src_for_neg, pair.neg)
        loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
        loss = loss + F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
        return ModelOutput(loss=loss, pos_score=pos_score, neg_score=neg_score)

    def _endpoint(self, history: NeighborData, time: Tensor) -> EndpointChannels:
        dt = time[:, None].float() - history.timestamps.float()
        encoded = self.time_enc(dt).masked_fill(~history.mask.unsqueeze(-1), 0.0)
        edge = self.proj_edge(history.edge_feats)
        temporal = self.proj_time(encoded)
        node = self.proj_node(self._lookup_node_feat(history.neighbor_ids)) if self._has_node_feat else None
        return EndpointChannels(history.neighbor_ids, edge, temporal, node)

    def _encode_pair(self, left: EndpointChannels, right: EndpointChannels, src: Tensor, dst: Tensor) -> Tuple[Tensor, Tensor]:
        a_nif, b_nif = self.nif_enc(left.ids, right.ids, src, dst)
        a_combined = self.reduce(left.with_interaction(self.proj_nif(a_nif)))
        b_combined = self.reduce(right.with_interaction(self.proj_nif(b_nif)))
        for mixer in self.mixers:
            a_combined = mixer(a_combined)
            b_combined = mixer(b_combined)

        # Weighted aggregation
        a_emb = self._weighted_agg(a_combined)   # (B, d_edge)
        b_emb = self._weighted_agg(b_combined)

        return self.out_proj(a_emb), self.out_proj(b_emb)

    def _lookup_node_feat(self, neighbor_ids: Tensor) -> Tensor:
        """Lookup node features for neighbor IDs. Padding → zero row."""
        ids_shifted = (neighbor_ids.long() + 1).clamp(min=0)
        return self.node_raw_features[ids_shifted]

    def _weighted_agg(self, tokens: Tensor) -> Tensor:
        """Learned weighted aggregation: (B, K, C) → (B, C)."""
        w = self.weightagg(tokens)          # (B, K, 1)
        w = w.transpose(1, 2)               # (B, 1, K)
        out = w.matmul(tokens).squeeze(1)   # (B, C)
        return out

    @property
    def supports_independent_encode(self) -> bool:
        return False  # NIF requires both sides of the pair
