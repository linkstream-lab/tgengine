from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
from torch import Tensor


class EndpointChannels(NamedTuple):
    """Projected channels for one endpoint of a pair in the current forward pass."""

    ids: Tensor
    edge: Tensor
    time: Tensor
    node: Tensor | None

    def repeat_pairs(self, repeats: int) -> "EndpointChannels":
        return EndpointChannels(*(x.repeat_interleave(repeats, dim=0) if x is not None else None for x in self))

    def with_interaction(self, interaction: Tensor) -> Tensor:
        channels = [self.edge, self.time, interaction]
        if self.node is not None:
            channels.append(self.node)
        return torch.cat(channels, dim=-1)


class CoNeighborEncoder(nn.Module):
    """Encode co-occurrence counts into feature vectors (DyGFormer Section 4.1)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, co_counts: Tensor) -> Tensor:
        """
        Args:
            co_counts: (B,) or (B, K) co-occurrence counts.

        Returns:
            (B, d_model) encoded co-occurrence features.
        """
        if co_counts.ndim == 1:
            co_counts = co_counts.unsqueeze(-1)
        return self.encoder(co_counts.float().unsqueeze(-1)).mean(dim=-2)
