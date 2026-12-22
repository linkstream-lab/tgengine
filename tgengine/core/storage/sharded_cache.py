"""Multi-GPU sharded dual-zone feature cache for distributed CTDG training.

When training across P ranks (e.g., PyTorch DDP), each rank owns a deterministic
contiguous shard of the hot/recency feature cache (event_id % world_size == rank
for striped sharding, or partitioned recency/hot ranges), reducing per-GPU cache
VRAM by 1/P while exchanging compact quantized payloads (INT8/INT4) across NVLink
/ PCIe P2P instead of redundant Host->GPU transfers.

Supports both real ``torch.distributed`` process groups (NCCL / Gloo) and
single-process multi-rank emulation for unit testing and bandwidth telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist

from .decay_quantization import PackedQuantTable, decode_packed_torch


@dataclass
class ShardedCacheStats:
    total_queries: int = 0
    local_hits: int = 0
    remote_hits: int = 0
    host_misses: int = 0
    p2p_bytes: int = 0
    host_pcie_bytes: int = 0

    @property
    def combined_hit_rate(self) -> float:
        return (self.local_hits + self.remote_hits) / max(1, self.total_queries)


class ShardedDualZoneCache:
    """Distributed sharded feature cache across P GPUs / ranks.

    Each rank caches rows whose ``owner(row_id) == rank`` within the active
    recency window ``[rec_start, rec_start + global_rec_capacity)``. On lookup:
      1. Local hits are served directly from local GPU VRAM (zero comms).
      2. Remote hits (owned by peer rank r != self.rank) are fetched via
         quantized collective/P2P (INT8 = 1 byte/dim, 4x smaller than FP32).
      3. Cold misses outside the global window are fetched from Host RAM in
         packed INT4/INT2 format and unpacked on GPU.
    """

    def __init__(
        self,
        hot_table: PackedQuantTable,
        cold_table: PackedQuantTable,
        *,
        global_rec_capacity: int,
        rank: int = 0,
        world_size: int = 1,
        device: str | torch.device = "cpu",
        process_group: Optional[object] = None,
    ) -> None:
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
        self.hot_table = hot_table
        self.cold_table = cold_table
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = torch.device(device)
        self.process_group = process_group
        self.dim = hot_table.dim
        self.num_rows = int(hot_table.codes.shape[0])
        self.global_rec_capacity = min(int(global_rec_capacity), self.num_rows)
        # Ceiling division so every global slot maps to a valid local slot
        self.local_rec_capacity = (self.global_rec_capacity + self.world_size - 1) // self.world_size
        self.rec_start = 0

        self.local_codes = torch.zeros(
            (self.local_rec_capacity, hot_table.codes.shape[1]),
            dtype=torch.int8,
            device=self.device,
        )
        self.local_scales = torch.zeros(
            (self.local_rec_capacity,), dtype=torch.float16, device=self.device
        )
        self.stats = ShardedCacheStats()
        self.recenter(0)

    @property
    def local_vram_bytes(self) -> int:
        return self.local_codes.nbytes + self.local_scales.nbytes

    def owner_of(self, row_ids: torch.Tensor) -> torch.Tensor:
        return row_ids % self.world_size

    def local_slot_of(self, row_ids: torch.Tensor) -> torch.Tensor:
        return (row_ids - self.rec_start) // self.world_size

    def recenter(self, latest_event_id: int) -> None:
        """Align the global recency window and populate this rank's local shard."""
        end = min(self.num_rows, max(self.global_rec_capacity, int(latest_event_id) + 1))
        start = max(0, end - self.global_rec_capacity)
        self.rec_start = start
        # Rows in [start, end) owned by this rank
        global_ids = torch.arange(start, end, dtype=torch.long)
        mine = global_ids[global_ids % self.world_size == self.rank]
        if mine.numel():
            slots = (mine - start) // self.world_size
            self.local_codes[slots] = self.hot_table.codes[mine].to(self.device, non_blocking=True)
            self.local_scales[slots] = self.hot_table.scales[mine].to(self.device, non_blocking=True)

    def _gather_local_shard(self, row_ids_cpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (codes, scales) on self.device for rows guaranteed to reside in this rank's shard."""
        slots = self.local_slot_of(row_ids_cpu).to(self.device)
        return self.local_codes[slots], self.local_scales[slots]

    def lookup(
        self,
        row_ids: torch.Tensor,
        *,
        peer_shards: Optional[list["ShardedDualZoneCache"]] = None,
    ) -> torch.Tensor:
        """Fetch and dequantize feature rows for ``row_ids`` (shape ``(...)``).

        Args:
            row_ids: Integer tensor of event IDs (``-1`` denotes padding).
            peer_shards: Optional list of all ``world_size`` shard instances for
                single-process multi-rank verification / P2P emulation when
                ``torch.distributed`` is not initialized.
        """
        orig_shape = row_ids.shape
        flat_cpu = row_ids.detach().to("cpu", dtype=torch.long).reshape(-1)
        out = torch.zeros((flat_cpu.numel(), self.dim), dtype=torch.float32, device=self.device)

        valid = flat_cpu >= 0
        if not bool(valid.any()):
            return out.view(*orig_shape, self.dim)

        valid_pos = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        valid_ids = flat_cpu[valid_pos]
        self.stats.total_queries += int(valid_ids.numel())

        in_window = (valid_ids >= self.rec_start) & (valid_ids < self.rec_start + self.global_rec_capacity)
        owners = self.owner_of(valid_ids)
        is_local = in_window & (owners == self.rank)
        is_remote = in_window & (owners != self.rank)
        is_miss = ~in_window

        # 1. Local hits (zero interconnect, zero PCIe)
        if bool(is_local.any()):
            l_idx = torch.nonzero(is_local, as_tuple=False).squeeze(-1)
            l_ids = valid_ids[l_idx]
            codes, scales = self._gather_local_shard(l_ids)
            out[valid_pos[l_idx].to(self.device)] = codes.float() * scales.float().unsqueeze(-1)
            self.stats.local_hits += int(l_idx.numel())

        # 2. Remote shard hits (quantized INT8 P2P / collective)
        if bool(is_remote.any()):
            r_idx = torch.nonzero(is_remote, as_tuple=False).squeeze(-1)
            r_ids = valid_ids[r_idx]
            u_ids, inv = torch.unique(r_ids, return_inverse=True)
            self.stats.remote_hits += int(r_idx.numel())
            self.stats.p2p_bytes += int(u_ids.numel()) * (self.hot_table.codes.shape[1] + 2)

            if peer_shards is not None:
                u_codes = torch.empty((u_ids.numel(), self.hot_table.codes.shape[1]), dtype=torch.int8, device=self.device)
                u_scales = torch.empty((u_ids.numel(),), dtype=torch.float16, device=self.device)
                u_owners = self.owner_of(u_ids)
                for peer_r in range(self.world_size):
                    if peer_r == self.rank:
                        continue
                    pmask = u_owners == peer_r
                    if bool(pmask.any()):
                        p_pos = torch.nonzero(pmask, as_tuple=False).squeeze(-1)
                        pc, ps = peer_shards[peer_r]._gather_local_shard(u_ids[p_pos])
                        u_codes[p_pos] = pc.to(self.device)
                        u_scales[p_pos] = ps.to(self.device)
                u_fp32 = u_codes.float() * u_scales.float().unsqueeze(-1)
            elif dist.is_available() and dist.is_initialized() and self.world_size > 1:
                u_fp32 = self._collective_fetch_remote(u_ids)
            else:
                # Fallback when invoked standalone without peers
                u_codes = self.hot_table.codes[u_ids].to(self.device)
                u_scales = self.hot_table.scales[u_ids].to(self.device)
                u_fp32 = u_codes.float() * u_scales.float().unsqueeze(-1)

            out[valid_pos[r_idx].to(self.device)] = u_fp32[inv.to(self.device)]

        # 3. Cold misses (Host -> GPU compressed INT4/INT2)
        if bool(is_miss.any()):
            m_idx = torch.nonzero(is_miss, as_tuple=False).squeeze(-1)
            m_ids = valid_ids[m_idx]
            u_ids, inv = torch.unique(m_ids, return_inverse=True)
            self.stats.host_misses += int(m_idx.numel())
            self.stats.host_pcie_bytes += int(u_ids.numel()) * (self.cold_table.codes.shape[1] + 2)
            u_fp32 = decode_packed_torch(
                self.cold_table.codes[u_ids].to(self.device, non_blocking=True),
                self.cold_table.scales[u_ids].to(self.device, non_blocking=True),
                self.cold_table.bits,
            )
            out[valid_pos[m_idx].to(self.device)] = u_fp32[inv.to(self.device)]

        return out.view(*orig_shape, self.dim)

    def _collective_fetch_remote(self, u_ids_cpu: torch.Tensor) -> torch.Tensor:
        """All-to-all style quantized INT8 exchange over torch.distributed."""
        # Broadcast unique requested IDs across ranks via all_gather of padded tensors
        local_n = torch.tensor([u_ids_cpu.numel()], dtype=torch.long, device=self.device)
        all_n = [torch.zeros_like(local_n) for _ in range(self.world_size)]
        dist.all_gather(all_n, local_n, group=self.process_group)
        max_n = int(max(int(x.item()) for x in all_n))
        if max_n == 0:
            return torch.empty((0, self.dim), dtype=torch.float32, device=self.device)

        req = torch.full((max_n,), -1, dtype=torch.long, device=self.device)
        if u_ids_cpu.numel():
            req[: u_ids_cpu.numel()] = u_ids_cpu.to(self.device)
        all_reqs = [torch.empty_like(req) for _ in range(self.world_size)]
        dist.all_gather(all_reqs, req, group=self.process_group)

        # Each rank fills responses for rows it owns across all requesters
        code_w = self.hot_table.codes.shape[1]
        resp_codes = torch.zeros((self.world_size, max_n, code_w), dtype=torch.int8, device=self.device)
        resp_scales = torch.zeros((self.world_size, max_n), dtype=torch.float16, device=self.device)
        for src_r, r_tensor in enumerate(all_reqs):
            r_cpu = r_tensor.cpu()
            mine_mask = (r_cpu >= self.rec_start) & (r_cpu < self.rec_start + self.global_rec_capacity) & (
                r_cpu % self.world_size == self.rank
            )
            if bool(mine_mask.any()):
                pos = torch.nonzero(mine_mask, as_tuple=False).squeeze(-1)
                c, s = self._gather_local_shard(r_cpu[pos])
                resp_codes[src_r, pos.to(self.device)] = c
                resp_scales[src_r, pos.to(self.device)] = s

        gathered_codes = [torch.empty_like(resp_codes[0]) for _ in range(self.world_size)]
        gathered_scales = [torch.empty_like(resp_scales[0]) for _ in range(self.world_size)]
        dist.all_to_all(gathered_codes, [resp_codes[r] for r in range(self.world_size)], group=self.process_group)
        dist.all_to_all(gathered_scales, [resp_scales[r] for r in range(self.world_size)], group=self.process_group)

        my_codes = torch.zeros((u_ids_cpu.numel(), code_w), dtype=torch.int8, device=self.device)
        my_scales = torch.zeros((u_ids_cpu.numel(),), dtype=torch.float16, device=self.device)
        u_owners = self.owner_of(u_ids_cpu)
        for peer_r in range(self.world_size):
            pmask = u_owners == peer_r
            if bool(pmask.any()):
                pos = torch.nonzero(pmask, as_tuple=False).squeeze(-1).to(self.device)
                my_codes[pos] = gathered_codes[peer_r][pos]
                my_scales[pos] = gathered_scales[peer_r][pos]
        return my_codes.float() * my_scales.float().unsqueeze(-1)
