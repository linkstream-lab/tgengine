from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class NodeMemory(nn.Module):
    """Persistent node memory for TGN-style models.

    Maintains a memory vector per node that evolves via GRU.
    Also tracks last_updated_times so models can compute delta time in messages.
    """

    def __init__(self, num_nodes: int, d_model: int):
        super().__init__()
        self.num_nodes = num_nodes
        self.d_model = d_model
        self.register_buffer("memory", torch.zeros(num_nodes, d_model))
        self.register_buffer("last_updated_times", torch.zeros(num_nodes))
        self._live_ids = self._live_values = None
        self.register_load_state_dict_post_hook(self._clear_live_after_load)
        self.updater = nn.GRUCell(d_model, d_model)

    def _clear_live_after_load(self, module, incompatible_keys):
        self._live_ids = self._live_values = None

    def _apply(self, fn, recurse=True):
        self._live_ids = self._live_values = None
        return super()._apply(fn, recurse=recurse)

    def read(self, node_ids: Tensor) -> Tensor:
        """(B,) → (B, d_model)."""
        committed = self.memory[node_ids]
        if self._live_ids is None or not self.training or not torch.is_grad_enabled():
            return committed
        positions = torch.searchsorted(self._live_ids, node_ids.contiguous()).clamp_max(self._live_ids.numel() - 1)
        match = self._live_ids[positions] == node_ids
        return torch.where(match.unsqueeze(-1), self._live_values[positions], committed)

    def last_times(self, node_ids: Tensor) -> Tensor:
        """(B,) → (B,) last update timestamps for given nodes."""
        return self.last_updated_times[node_ids]

    def update(self, node_ids: Tensor, messages: Tensor, timestamps: Tensor):
        """Update memory for given nodes and record their timestamps.

        Args:
            node_ids: (B,) nodes to update.
            messages: (B, d_model) input messages.
            timestamps: (B,) current interaction timestamps.
        """
        if not node_ids.numel():
            self._live_ids = self._live_values = None
            return
        order = node_ids.argsort(stable=True)
        ids = node_ids[order]
        last = torch.ones_like(ids, dtype=torch.bool)
        last[:-1] = ids[:-1] != ids[1:]
        rows = order[last]
        ids = node_ids[rows]
        values = self.updater(messages[rows], self.memory[ids])
        self.memory[ids] = values.detach()
        self.last_updated_times[ids] = timestamps[rows].detach()
        # Only the last batch's updates participate in the next loss (truncated BPTT).
        self._live_ids = ids if values.requires_grad and self.training else None
        self._live_values = values if self._live_ids is not None else None

    def checkpoint(self):
        """Save memory + timestamp state."""
        return self.memory.clone(), self.last_updated_times.clone()

    def restore(self, state):
        """Restore saved state."""
        self._live_ids = self._live_values = None
        mem, times = state
        self.memory.copy_(mem)
        self.last_updated_times.copy_(times)

    def reset(self):
        """Reset all memory and timestamps to zeros."""
        self._live_ids = self._live_values = None
        self.memory.zero_()
        self.last_updated_times.zero_()
