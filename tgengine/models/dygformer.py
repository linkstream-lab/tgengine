"""DyGFormer: Multi-channel patch-based temporal graph model.

Faithful adaptation of the DyGFormer paper (https://arxiv.org/abs/2303.13047)
to TGEngine's PreparedBatch interface.

Architecture highlights:
  - 3 channels per token: edge_feat, time_enc, co-occurrence
  - patch_size groups P consecutive tokens into one patch vector
  - Joint src+dst transformer: src and dst patches attend to EACH OTHER
  - Two forward passes per batch: (src, dst) and (src, neg)
  - supports_independent_encode=False because co-occurrence is pair-dependent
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
from tgengine.nn import FixedCosineTimeEncoder, TransformerBlock

PADDING_ID = -1


class _CoOccurrenceEncoder(nn.Module):
    """Project the two history frequencies at each token, including the self token."""

    def __init__(self, d_out: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(1, d_out),
            nn.ReLU(),
            nn.Linear(d_out, d_out),
        )

    def forward(self, a_ids: Tensor, b_ids: Tensor) -> Tuple[Tensor, Tensor]:
        a_freq, b_freq = pair_frequencies(a_ids, b_ids)
        a_feat = self.proj(a_freq.unsqueeze(-1)).sum(dim=2)
        b_feat = self.proj(b_freq.unsqueeze(-1)).sum(dim=2)
        return a_feat, b_feat


class DyGFormer(TemporalModel):
    """DyGFormer model for link prediction in continuous-time dynamic graphs.

    Uses multi-channel patch encoding + joint (src, dst) transformer.
    Negative pairs are scored in a separate forward pass.

    Args:
        d_model: output embedding dimension.
        d_edge: edge feature dimension.
        d_time: time encoding dimension (Time2Vec output dim).
        d_channel: per-channel projection dimension.
        K: max neighbors to sample per node (= k in NeighborSpec).
        patch_size: group P consecutive tokens per patch (must divide K).
        n_layers: number of transformer layers.
        n_heads: number of attention heads.
        dropout: dropout rate.
        node_feat: optional static node feature matrix (num_nodes, d_node).
                   When provided, adds a 4th channel matching DyGLib's architecture.
                   Must be on CPU at init; moved to device automatically via register_buffer.
        num_nodes: accepted for compatibility with configs using the former dense count tables.
    """

    supports_batch_replay = True

    def __init__(
        self,
        d_model: int = 172,
        d_edge: int = 172,
        d_time: int = 100,
        d_channel: int = 50,
        K: int = 32,
        patch_size: int = 1,
        n_layers: int = 2,
        n_heads: int = 2,
        dropout: float = 0.1,
        node_feat: Optional[Tensor] = None,
        num_nodes: int = 0,
    ):
        super().__init__()
        self.K = K
        self.patch_size = patch_size

        # Sequence = self + K neighbors. Pad to patch_size divisibility (matching DyGLib)
        seq_len = K + 1
        if seq_len % patch_size != 0:
            seq_len += patch_size - seq_len % patch_size
        self.n_patches = seq_len // patch_size
        self.d_channel = d_channel

        # Instance-level gather_spec so K propagates to DataPipeline
        self.gather_spec = GatherSpec(
            neighbors=NeighborSpec(k=K, strategy="recency"),
            co_occurrence=False,  # co-occurrence computed internally from neighbor_ids
        )

        # Fixed cosine time encoding matches DyGLib exactly (1/10^linspace(0,9,d))
        self.time_enc = FixedCosineTimeEncoder(d_time)
        self.co_enc = _CoOccurrenceEncoder(d_channel)

        # Channel projections (patch_size tokens concatenated → d_channel)
        self.proj_edge = nn.Linear(patch_size * d_edge, d_channel)
        self.proj_time = nn.Linear(patch_size * d_time, d_channel)
        self.proj_co = nn.Linear(patch_size * d_channel, d_channel)

        # Optional 4th channel: static node features (matches DyGLib when available)
        if node_feat is not None:
            d_node = node_feat.shape[1]
            self.register_buffer("node_feat", node_feat.float())
            self.proj_node = nn.Linear(patch_size * d_node, d_channel)
            self.n_channels = 4
        else:
            self.node_feat = None
            self.proj_node = None
            self.n_channels = 3

        d_joint = self.n_channels * d_channel
        self.layers = nn.ModuleList([
            TransformerBlock(d_joint, n_heads, dropout) for _ in range(n_layers)
        ])
        self.out_proj = nn.Linear(d_joint, d_model)

        # DyGLib-style MergeLayer decoder: cat(src, dst) → Linear → ReLU → Linear → 1
        self.decoder = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

    def encode(self, batch: PreparedBatch) -> EmbeddingBundle:
        left = self._endpoint(batch.src_neighbors, batch.time, batch.src)
        right = self._endpoint(batch.dst_neighbors, batch.time, batch.dst)
        src, dst = self._encode_pair(left, right)
        neg_left = left
        if batch.neg_src is not None or batch.neg_src_neighbors is not None:
            neg_left = self._endpoint(
                batch.src_neighbors if batch.neg_src_neighbors is None else batch.neg_src_neighbors,
                batch.time, batch.src if batch.neg_src is None else batch.neg_src,
            )
        neg_time = batch.time
        neg_nodes = batch.neg.flatten() if batch.neg.ndim == 2 else batch.neg
        if batch.neg.ndim == 2 and batch.neg.size(1) != 1:
            repeats = batch.neg.size(1)
            neg_time = neg_time.repeat_interleave(repeats)
            neg_left = neg_left.repeat_pairs(repeats)
        neg_right = self._endpoint(batch.neg_neighbors, neg_time, neg_nodes)
        src_for_neg, neg = self._encode_pair(neg_left, neg_right)
        if batch.neg.ndim == 2:
            src_for_neg = src_for_neg.unflatten(0, batch.neg.shape)
            neg = neg.unflatten(0, batch.neg.shape)
        return EmbeddingBundle(src=src, dst=dst, neg=neg, src_for_neg=src_for_neg)

    def forward(self, batch: PreparedBatch) -> ModelOutput:
        pair = self.encode(batch)
        pos_score = self.decoder(torch.cat([pair.src, pair.dst], dim=-1)).squeeze(-1)
        neg_score = self.decoder(torch.cat([pair.src_for_neg, pair.neg], dim=-1)).squeeze(-1)

        loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
        loss = loss + F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
        return ModelOutput(loss=loss, pos_score=pos_score, neg_score=neg_score)

    def _endpoint(self, history: NeighborData, time: Tensor, node: Tensor) -> EndpointChannels:
        ids = torch.cat((node[:, None], history.neighbor_ids), dim=1)
        dt = time[:, None].float() - history.timestamps.float()
        encoded = self.time_enc(dt).masked_fill(~history.mask.unsqueeze(-1), 0.0)
        self_time = self.time_enc(torch.zeros_like(time[:, None], dtype=torch.float32))
        times = torch.cat((self_time, encoded), dim=1)
        edges = F.pad(history.edge_feats, (0, 0, 1, 0))
        edge = self.proj_edge(self._patchify(edges))
        temporal = self.proj_time(self._patchify(times))
        node_features = None
        if self.node_feat is not None:
            node_features = self.proj_node(self._patchify(self.node_feat[ids.long().clamp_min(0)]))
        return EndpointChannels(ids, edge, temporal, node_features)

    def _encode_pair(self, left: EndpointChannels, right: EndpointChannels) -> Tuple[Tensor, Tensor]:
        a_co, b_co = self.co_enc(left.ids, right.ids)
        a_tok = left.with_interaction(self.proj_co(self._patchify(a_co)))
        b_tok = right.with_interaction(self.proj_co(self._patchify(b_co)))
        n_patches = a_tok.shape[1]
        joint = torch.cat([a_tok, b_tok], dim=1)   # (B, 2*n_patches, d_joint)
        for layer in self.layers:
            joint = layer(joint)

        a_out = joint[:, :n_patches, :]
        b_out = joint[:, n_patches:, :]

        # Simple mean over all patches (matching DyGLib)
        a_emb = a_out.mean(dim=1)
        b_emb = b_out.mean(dim=1)

        return self.out_proj(a_emb), self.out_proj(b_emb)

    def _patchify(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        pad = -length % self.patch_size
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        return x.reshape(batch, (length + pad) // self.patch_size, self.patch_size * width)

    @property
    def supports_independent_encode(self) -> bool:
        return False
