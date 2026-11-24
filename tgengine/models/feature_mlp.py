"""Link prediction from causal statistics of recent interactions."""

import torch
from torch import nn
from torch.nn import functional as F

from tgengine.core.batch import NeighborData, PreparedBatch
from tgengine.core.gather_spec import GatherSpec, NeighborSpec
from tgengine.models.base import ModelOutput, TemporalModel
from tgengine.nn.temporal_features import recent_pair_features


class TemporalFeatureMLP(TemporalModel):
    """Score event pairs using recent neighbors or exact time-window statistics."""

    supports_batch_replay = True
    uses_raw_features = False

    def __init__(self, K: int = 64, hidden_dim: int = 32, time_windows: tuple[float, ...] = ()):
        super().__init__()
        if K < 1:
            raise ValueError("K must be positive")
        # Two endpoint windows per pair fit in bounded inference blocks.
        self.eval_block_size = max(1, 262144 // K)
        self.gather_spec = GatherSpec(neighbors=NeighborSpec(k=K, include_edge_feat=False))
        if time_windows:
            self.gather_spec.neighbors.for_nodes = ()
            self.gather_spec.time_windows = tuple(time_windows)
        self.mlp = nn.Sequential(nn.Linear(6 * max(1, len(time_windows)), hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def _recent_features(self, batch: PreparedBatch) -> torch.Tensor:
        pos = recent_pair_features(batch.src, batch.dst, batch.time, batch.src_neighbors, batch.dst_neighbors)
        neg_src = batch.src if batch.neg_src is None else batch.neg_src
        neg_history = batch.src_neighbors if batch.neg_src_neighbors is None else batch.neg_src_neighbors
        neg_time = batch.time
        if batch.neg.ndim == 2:
            repeats = batch.neg.size(1)
            neg_src = neg_src.repeat_interleave(repeats)
            neg_time = neg_time.repeat_interleave(repeats)
            neg_history = NeighborData(
                neg_history.neighbor_ids.repeat_interleave(repeats, dim=0),
                neg_history.timestamps.repeat_interleave(repeats, dim=0),
                neg_history.edge_feats[:, :, :0].repeat_interleave(repeats, dim=0),
                neg_history.mask.repeat_interleave(repeats, dim=0),
            )
        neg = recent_pair_features(neg_src, batch.neg.reshape(-1), neg_time, neg_history, batch.neg_neighbors)
        return torch.cat((pos, neg))

    def forward(self, batch: PreparedBatch) -> ModelOutput:
        features = (batch.pair_window_features.flatten(1) if self.gather_spec.time_windows
                    else self._recent_features(batch))
        logits = self.mlp(features.log1p()).squeeze(-1)
        pos_score, neg_score = logits.split((batch.batch_size, batch.neg.numel()))
        labels = torch.cat((torch.ones_like(pos_score), torch.zeros_like(neg_score)))
        return ModelOutput(loss=F.binary_cross_entropy_with_logits(logits, labels),
                           pos_score=pos_score, neg_score=neg_score.reshape_as(batch.neg))
