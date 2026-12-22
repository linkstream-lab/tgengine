from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch import Tensor


class SequenceEncoder(nn.Module, ABC):
    """Base class for sequence-to-representation encoders.

    All sequence encoders share the same interface:
        Input:  (B, K, d_in) sequence of features
                (B, K) boolean mask (True = valid position)
        Output: (B, d_out) fixed-size representation

    This is where model innovation happens. Subclass this to create
    new temporal graph models.
    """

    @abstractmethod
    def forward(self, seq: Tensor, mask: Tensor) -> Tensor:
        """Encode a padded sequence into a fixed-size representation.

        Args:
            seq: (B, K, d_in) input sequence features.
            mask: (B, K) boolean mask. True for valid positions.

        Returns:
            (B, d_out) encoded representation.
        """
        ...


class TransformerSeqEncoder(SequenceEncoder):
    """Multi-head self-attention encoder (DyGFormer-style)."""

    def __init__(self, d_model: int, n_layers: int = 2, n_heads: int = 2, dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.d_model = d_model

    def forward(self, seq: Tensor, mask: Tensor) -> Tensor:
        # Transformer expects src_key_padding_mask: True = IGNORE
        padding_mask = ~mask
        out = self.transformer(seq, src_key_padding_mask=padding_mask)
        # Mean pool over valid positions
        mask_expanded = mask.unsqueeze(-1).float()
        pooled = (out * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        return pooled


class MambaSeqEncoder(SequenceEncoder):
    """Selective State Space Model encoder (Mamba).

    Dispatches at forward time: Mamba (via mamba_ssm) on CUDA tensors,
    GRU on CPU tensors. This lets the same model work in CPU tests and
    GPU training without config changes.
    """

    def __init__(self, d_model: int, n_layers: int = 2, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2, short_scan: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers

        # Always create GRU for CPU
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True)

        # Optionally create Mamba layers for CUDA
        self._has_mamba = False
        if torch.cuda.is_available():
            try:
                from mamba_ssm import Mamba  # type: ignore[import-untyped]
                mamba_layer = Mamba
                if short_scan:
                    try:
                        from .short_scan import ShortScanMamba, available

                        if available():
                            mamba_layer = ShortScanMamba
                    except ImportError:
                        pass
                self.mamba_layers = nn.ModuleList([
                    mamba_layer(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
                    for _ in range(n_layers)
                ])
                self.mamba_norm = nn.LayerNorm(d_model)
                self._has_mamba = True
            except ImportError:
                pass

    def forward(self, seq: Tensor, mask: Tensor) -> Tensor:
        if self._has_mamba and seq.is_cuda:
            out = seq
            for layer in self.mamba_layers:
                out = out + layer(out)  # residual
            out = self.mamba_norm(out)
            mask_f = mask.unsqueeze(-1).float()
            return (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)
        else:
            lengths = mask.sum(dim=1).cpu().clamp(min=1)
            packed = nn.utils.rnn.pack_padded_sequence(
                seq, lengths, batch_first=True, enforce_sorted=False
            )
            _, hidden = self.gru(packed)
            return hidden[-1]


class GRUSeqEncoder(SequenceEncoder):
    """GRU-based sequence encoder with zero-sync static-shape CUDA Graph support."""

    def __init__(self, d_model: int, n_layers: int = 1, static_mask: bool = True):
        super().__init__()
        self.rnn = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.static_mask = static_mask

    def forward(self, seq: Tensor, mask: Tensor) -> Tensor:
        lengths = mask.sum(dim=1)
        order = (~mask).int().argsort(dim=1, stable=True)
        tokens = seq.gather(1, order.unsqueeze(-1).expand_as(seq))
        if self.static_mask:
            # Causal GRU output at index (lengths - 1) is mathematically identical
            # to pack_padded_sequence on left-compacted valid tokens, with zero
            # host sync and full CUDA Graph capture compatibility.
            out, _ = self.rnn(tokens)
            last_idx = (lengths - 1).clamp_min(0)
            batch_idx = torch.arange(seq.size(0), device=seq.device)
            hidden = out[batch_idx, last_idx]
            return hidden.masked_fill((lengths == 0).unsqueeze(-1), 0)
        packed = nn.utils.rnn.pack_padded_sequence(
            tokens, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.rnn(packed)
        return hidden[-1].masked_fill((lengths == 0).unsqueeze(-1), 0)


class MeanPoolEncoder(SequenceEncoder):
    """Simplest baseline: masked mean pooling."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

    def forward(self, seq: Tensor, mask: Tensor) -> Tensor:
        mask_expanded = mask.unsqueeze(-1).float()
        return (seq * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
