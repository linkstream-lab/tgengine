"""Dual-zone lookahead GPU feature cache with fused Triton INT4/INT2 register unpacking.

Combines:
  - Zone 1 (Recency Ring): contiguous window [rec_start, rec_stop) in INT8 + per-row FP16 scale
    for O(1) range-checked hits on recent temporal locality.
  - Zone 2 (Lookahead Hot-Set): top-M cross-window hot historical edges populated from
    chronological lookahead over upcoming batches (Belady/frequency-guided) in INT8 + FP16 scale.
  - Cold Miss Path: transfers only deduplicated packed INT4 or INT2 bytes from host memory and
    dequantizes directly inside registers in a single fused Triton gather kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .. import kernels
from .decay_quantization import PackedQuantTable, decode_packed_torch

if kernels.HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _dualzone_int4_gather_kernel(
        rec_codes_ptr,      # [REC_CAP, D] int8
        rec_scales_ptr,     # [REC_CAP] float16
        hot_codes_ptr,      # [HOT_CAP, D] int8
        hot_scales_ptr,     # [HOT_CAP] float16
        hot_slot_ptr,       # [N_EDGES] int32 (-1 if absent)
        miss_packed_ptr,    # [M, D//2] uint8
        miss_scales_ptr,    # [M] float16
        ids_ptr,            # [S] int64 (-1 for padding)
        miss_inv_ptr,       # [S] int32 (-1 if hit or padding)
        out_ptr,            # [S, D] float32 or bfloat16
        rec_start,          # int64
        rec_stop,           # int64
        rec_cap,            # int64
        S,                  # total rows
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= S:
            return
        eid = tl.load(ids_ptr + row).to(tl.int64)
        valid_row = eid >= 0
        in_rec = valid_row & (eid >= rec_start) & (eid < rec_stop)
        hot_slot = tl.load(hot_slot_ptr + eid, mask=valid_row & (~in_rec), other=-1)
        in_hot = valid_row & (~in_rec) & (hot_slot >= 0)
        miss_idx = tl.load(miss_inv_ptr + row, mask=valid_row & (~in_rec) & (~in_hot), other=-1)

        half_d = D // 2
        offs_h = tl.arange(0, BLOCK_D // 2)
        mask_h = offs_h < half_d

        if not valid_row:
            v_lo = tl.zeros([BLOCK_D // 2], dtype=tl.float32)
            v_hi = tl.zeros([BLOCK_D // 2], dtype=tl.float32)
        elif in_rec:
            r_slot = eid % rec_cap
            sc = tl.load(rec_scales_ptr + r_slot).to(tl.float32)
            base = r_slot * D
            v_lo = tl.load(rec_codes_ptr + base + offs_h * 2, mask=mask_h, other=0).to(tl.float32) * sc
            v_hi = tl.load(rec_codes_ptr + base + offs_h * 2 + 1, mask=mask_h, other=0).to(tl.float32) * sc
        elif in_hot:
            hs = hot_slot.to(tl.int64)
            sc = tl.load(hot_scales_ptr + hs).to(tl.float32)
            base = hs * D
            v_lo = tl.load(hot_codes_ptr + base + offs_h * 2, mask=mask_h, other=0).to(tl.float32) * sc
            v_hi = tl.load(hot_codes_ptr + base + offs_h * 2 + 1, mask=mask_h, other=0).to(tl.float32) * sc
        else:
            m_ok = mask_h & (miss_idx >= 0)
            mi = miss_idx.to(tl.int64)
            packed = tl.load(miss_packed_ptr + mi * half_d + offs_h, mask=m_ok, other=0x88)
            sc = tl.load(miss_scales_ptr + mi, mask=(miss_idx >= 0), other=0.0).to(tl.float32)
            v_lo = ((packed & 0x0F).to(tl.float32) - 8.0) * sc
            v_hi = (((packed >> 4) & 0x0F).to(tl.float32) - 8.0) * sc

        out_row = out_ptr + row.to(tl.int64) * D
        tl.store(out_row + offs_h * 2, v_lo, mask=mask_h)
        tl.store(out_row + offs_h * 2 + 1, v_hi, mask=mask_h)

    @triton.jit
    def _dualzone_int2_gather_kernel(
        rec_codes_ptr,
        rec_scales_ptr,
        hot_codes_ptr,
        hot_scales_ptr,
        hot_slot_ptr,
        miss_packed_ptr,    # [M, D//4] uint8
        miss_scales_ptr,    # [M] float16
        ids_ptr,
        miss_inv_ptr,
        out_ptr,
        rec_start,
        rec_stop,
        rec_cap,
        S,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= S:
            return
        eid = tl.load(ids_ptr + row).to(tl.int64)
        valid_row = eid >= 0
        in_rec = valid_row & (eid >= rec_start) & (eid < rec_stop)
        hot_slot = tl.load(hot_slot_ptr + eid, mask=valid_row & (~in_rec), other=-1)
        in_hot = valid_row & (~in_rec) & (hot_slot >= 0)
        miss_idx = tl.load(miss_inv_ptr + row, mask=valid_row & (~in_rec) & (~in_hot), other=-1)

        q_d = D // 4
        offs_q = tl.arange(0, BLOCK_D // 4)
        mask_q = offs_q < q_d

        if not valid_row:
            v0 = tl.zeros([BLOCK_D // 4], dtype=tl.float32)
            v1 = v0
            v2 = v0
            v3 = v0
        elif in_rec:
            r_slot = eid % rec_cap
            sc = tl.load(rec_scales_ptr + r_slot).to(tl.float32)
            base = r_slot * D
            v0 = tl.load(rec_codes_ptr + base + offs_q * 4 + 0, mask=mask_q, other=0).to(tl.float32) * sc
            v1 = tl.load(rec_codes_ptr + base + offs_q * 4 + 1, mask=mask_q, other=0).to(tl.float32) * sc
            v2 = tl.load(rec_codes_ptr + base + offs_q * 4 + 2, mask=mask_q, other=0).to(tl.float32) * sc
            v3 = tl.load(rec_codes_ptr + base + offs_q * 4 + 3, mask=mask_q, other=0).to(tl.float32) * sc
        elif in_hot:
            hs = hot_slot.to(tl.int64)
            sc = tl.load(hot_scales_ptr + hs).to(tl.float32)
            base = hs * D
            v0 = tl.load(hot_codes_ptr + base + offs_q * 4 + 0, mask=mask_q, other=0).to(tl.float32) * sc
            v1 = tl.load(hot_codes_ptr + base + offs_q * 4 + 1, mask=mask_q, other=0).to(tl.float32) * sc
            v2 = tl.load(hot_codes_ptr + base + offs_q * 4 + 2, mask=mask_q, other=0).to(tl.float32) * sc
            v3 = tl.load(hot_codes_ptr + base + offs_q * 4 + 3, mask=mask_q, other=0).to(tl.float32) * sc
        else:
            m_ok = mask_q & (miss_idx >= 0)
            mi = miss_idx.to(tl.int64)
            packed = tl.load(miss_packed_ptr + mi * q_d + offs_q, mask=m_ok, other=0x55)
            sc = tl.load(miss_scales_ptr + mi, mask=(miss_idx >= 0), other=0.0).to(tl.float32)
            v0 = ((packed & 0x03).to(tl.float32) - 1.5) * sc
            v1 = (((packed >> 2) & 0x03).to(tl.float32) - 1.5) * sc
            v2 = (((packed >> 4) & 0x03).to(tl.float32) - 1.5) * sc
            v3 = (((packed >> 6) & 0x03).to(tl.float32) - 1.5) * sc

        out_row = out_ptr + row.to(tl.int64) * D
        tl.store(out_row + offs_q * 4 + 0, v0, mask=mask_q)
        tl.store(out_row + offs_q * 4 + 1, v1, mask=mask_q)
        tl.store(out_row + offs_q * 4 + 2, v2, mask=mask_q)
        tl.store(out_row + offs_q * 4 + 3, v3, mask=mask_q)

    @triton.jit
    def _dualzone_3tier_gather_kernel(
        rec_codes_ptr,      # [REC_CAP, D] int8
        rec_scales_ptr,     # [REC_CAP] float16
        hot_codes_ptr,      # [HOT_CAP, D] int8
        hot_scales_ptr,     # [HOT_CAP] float16
        hot_slot_ptr,       # [N_EDGES] int32 (-1 if absent)
        warm4_packed_ptr,   # [M4, D//2] uint8
        warm4_scales_ptr,   # [M4] float16
        cold2_packed_ptr,   # [M2, D//4] uint8
        cold2_scales_ptr,   # [M2] float16
        ids_ptr,            # [S] int64 (-1 for padding)
        miss4_inv_ptr,      # [S] int32 (-1 if not warm INT4 miss)
        miss2_inv_ptr,      # [S] int32 (-1 if not cold INT2 miss)
        out_ptr,            # [S, D] float32 or bfloat16
        rec_start,
        rec_stop,
        rec_cap,
        S,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused 3-tier register-unpack gather: GPU INT8 (Zone 1/2) + Host Warm INT4 + Host Cold INT2."""
        row = tl.program_id(0)
        if row >= S:
            return
        eid = tl.load(ids_ptr + row).to(tl.int64)
        valid_row = eid >= 0
        in_rec = valid_row & (eid >= rec_start) & (eid < rec_stop)
        hot_slot = tl.load(hot_slot_ptr + eid, mask=valid_row & (~in_rec), other=-1)
        in_hot = valid_row & (~in_rec) & (hot_slot >= 0)
        m4_idx = tl.load(miss4_inv_ptr + row, mask=valid_row & (~in_rec) & (~in_hot), other=-1)
        m2_idx = tl.load(miss2_inv_ptr + row, mask=valid_row & (~in_rec) & (~in_hot) & (m4_idx < 0), other=-1)

        q_d = D // 4
        half_d = D // 2
        offs_q = tl.arange(0, BLOCK_D // 4)
        mask_q = offs_q < q_d

        if not valid_row:
            v0 = tl.zeros([BLOCK_D // 4], dtype=tl.float32)
            v1 = v0
            v2 = v0
            v3 = v0
        elif in_rec:
            r_slot = eid % rec_cap
            sc = tl.load(rec_scales_ptr + r_slot).to(tl.float32)
            base = r_slot * D
            v0 = tl.load(rec_codes_ptr + base + offs_q * 4 + 0, mask=mask_q, other=0).to(tl.float32) * sc
            v1 = tl.load(rec_codes_ptr + base + offs_q * 4 + 1, mask=mask_q, other=0).to(tl.float32) * sc
            v2 = tl.load(rec_codes_ptr + base + offs_q * 4 + 2, mask=mask_q, other=0).to(tl.float32) * sc
            v3 = tl.load(rec_codes_ptr + base + offs_q * 4 + 3, mask=mask_q, other=0).to(tl.float32) * sc
        elif in_hot:
            hs = hot_slot.to(tl.int64)
            sc = tl.load(hot_scales_ptr + hs).to(tl.float32)
            base = hs * D
            v0 = tl.load(hot_codes_ptr + base + offs_q * 4 + 0, mask=mask_q, other=0).to(tl.float32) * sc
            v1 = tl.load(hot_codes_ptr + base + offs_q * 4 + 1, mask=mask_q, other=0).to(tl.float32) * sc
            v2 = tl.load(hot_codes_ptr + base + offs_q * 4 + 2, mask=mask_q, other=0).to(tl.float32) * sc
            v3 = tl.load(hot_codes_ptr + base + offs_q * 4 + 3, mask=mask_q, other=0).to(tl.float32) * sc
        elif m4_idx >= 0:
            mi = m4_idx.to(tl.int64)
            p01 = tl.load(warm4_packed_ptr + mi * half_d + offs_q * 2 + 0, mask=mask_q, other=0x88)
            p23 = tl.load(warm4_packed_ptr + mi * half_d + offs_q * 2 + 1, mask=mask_q, other=0x88)
            sc = tl.load(warm4_scales_ptr + mi).to(tl.float32)
            v0 = ((p01 & 0x0F).to(tl.float32) - 8.0) * sc
            v1 = (((p01 >> 4) & 0x0F).to(tl.float32) - 8.0) * sc
            v2 = ((p23 & 0x0F).to(tl.float32) - 8.0) * sc
            v3 = (((p23 >> 4) & 0x0F).to(tl.float32) - 8.0) * sc
        else:
            m_ok = mask_q & (m2_idx >= 0)
            mi = m2_idx.to(tl.int64)
            packed = tl.load(cold2_packed_ptr + mi * q_d + offs_q, mask=m_ok, other=0x55)
            sc = tl.load(cold2_scales_ptr + mi, mask=(m2_idx >= 0), other=0.0).to(tl.float32)
            v0 = ((packed & 0x03).to(tl.float32) - 1.5) * sc
            v1 = (((packed >> 2) & 0x03).to(tl.float32) - 1.5) * sc
            v2 = (((packed >> 4) & 0x03).to(tl.float32) - 1.5) * sc
            v3 = (((packed >> 6) & 0x03).to(tl.float32) - 1.5) * sc

        out_row = out_ptr + row.to(tl.int64) * D
        tl.store(out_row + offs_q * 4 + 0, v0, mask=mask_q)
        tl.store(out_row + offs_q * 4 + 1, v1, mask=mask_q)
        tl.store(out_row + offs_q * 4 + 2, v2, mask=mask_q)
        tl.store(out_row + offs_q * 4 + 3, v3, mask=mask_q)


@dataclass
class DualZoneStats:
    recency_hits: int = 0
    hot_hits: int = 0
    cold_misses: int = 0
    unique_miss_rows: int = 0
    pcie_bytes_transferred: int = 0

    @property
    def total_queries(self) -> int:
        return self.recency_hits + self.hot_hits + self.cold_misses

    @property
    def hit_rate(self) -> float:
        tot = self.total_queries
        return (self.recency_hits + self.hot_hits) / tot if tot else 0.0


class DualZoneLookaheadCache:
    """GPU Dual-Zone (Recency Ring + Lookahead Hot-Set) cache backed by packed INT4/INT2 host storage."""

    def __init__(
        self,
        hot_int8_table: PackedQuantTable,
        cold_packed_table: PackedQuantTable,
        rec_capacity: int,
        hot_capacity: int,
        device: torch.device | str = "cuda",
        archive_int2_table: PackedQuantTable | None = None,
        warm_span: int | None = None,
    ):
        if hot_int8_table.bits != 8:
            raise ValueError("hot_int8_table must use 8-bit quantization")
        if cold_packed_table.bits not in (4, 2):
            raise ValueError("cold_packed_table must use 4-bit or 2-bit packed quantization")
        if hot_int8_table.dim != cold_packed_table.dim:
            raise ValueError("hot and cold tables must share feature dim")
        if archive_int2_table is not None:
            if archive_int2_table.bits != 2 or archive_int2_table.dim != hot_int8_table.dim:
                raise ValueError("archive_int2_table must be 2-bit with matching dim")

        self.hot_src = hot_int8_table
        self.cold_src = cold_packed_table
        self.archive_src = archive_int2_table
        self.warm_span = int(warm_span) if warm_span is not None else max(1, rec_capacity * 4)
        self.num_edges = hot_int8_table.codes.shape[0]
        self.dim = hot_int8_table.dim
        self.device = torch.device(device)
        self.rec_cap = min(max(1, rec_capacity), self.num_edges)
        self.hot_cap = min(max(0, hot_capacity), self.num_edges)

        self.rec_codes = torch.empty((self.rec_cap, self.dim), dtype=torch.int8, device=self.device)
        self.rec_scales = torch.empty((self.rec_cap,), dtype=torch.float16, device=self.device)
        self.rec_start = 0
        self.rec_stop = 0
        self._tile = max(1, self.rec_cap // 4)

        self.hot_codes = torch.empty((max(1, self.hot_cap), self.dim), dtype=torch.int8, device=self.device)
        self.hot_scales = torch.empty((max(1, self.hot_cap),), dtype=torch.float16, device=self.device)
        self.hot_slot_map_gpu = torch.full((self.num_edges,), -1, dtype=torch.int32, device=self.device)
        self.hot_mask_cpu = torch.zeros((self.num_edges,), dtype=torch.bool)
        self._online_freq_cpu = np.zeros((self.num_edges,), dtype=np.float32)
        self.stats = DualZoneStats()

    @property
    def gpu_nbytes(self) -> int:
        return (
            self.rec_codes.nbytes
            + self.rec_scales.nbytes
            + self.hot_codes.nbytes
            + self.hot_scales.nbytes
            + self.hot_slot_map_gpu.nbytes
        )

    def _copy_rec_range(self, begin: int, stop: int) -> None:
        while begin < stop:
            slot = begin % self.rec_cap
            length = min(stop - begin, self.rec_cap - slot)
            self.rec_codes[slot : slot + length].copy_(self.hot_src.codes[begin : begin + length], non_blocking=False)
            self.rec_scales[slot : slot + length].copy_(self.hot_src.scales[begin : begin + length], non_blocking=False)
            begin += length

    def recenter_recency(self, anchor_eid: int) -> None:
        """Advance recency ring buffer so `anchor_eid` falls inside [rec_start, rec_stop)."""
        anchor_eid = max(0, min(anchor_eid, self.num_edges - 1))
        if self.rec_start <= anchor_eid < self.rec_stop:
            return
        page_start = (anchor_eid // self._tile) * self._tile
        start = max(0, min(page_start - self.rec_cap + self._tile, self.num_edges - self.rec_cap))
        stop = start + self.rec_cap
        if start >= self.rec_stop or stop <= self.rec_start:
            self._copy_rec_range(start, stop)
        else:
            if start < self.rec_start:
                self._copy_rec_range(start, self.rec_start)
            if stop > self.rec_stop:
                self._copy_rec_range(self.rec_stop, stop)
        self.rec_start, self.rec_stop = start, stop

    def update_lookahead_hotset(self, upcoming_event_ids: torch.Tensor | np.ndarray) -> int:
        """Populate Zone 2 with top-`hot_cap` most frequently accessed edges outside Recency Ring."""
        if self.hot_cap == 0:
            return 0
        arr = upcoming_event_ids.detach().cpu().numpy() if isinstance(upcoming_event_ids, torch.Tensor) else np.asarray(upcoming_event_ids)
        arr = arr[(arr >= 0) & ((arr < self.rec_start) | (arr >= self.rec_stop))]
        if arr.size == 0:
            return 0
        vals, cnts = np.unique(arr, return_counts=True)
        k = min(self.hot_cap, len(vals))
        top_idx = np.argpartition(-cnts, k - 1)[:k] if k < len(vals) else np.arange(len(vals))
        hot_eids = torch.from_numpy(vals[top_idx].astype(np.int64))

        self.hot_mask_cpu.zero_()
        self.hot_mask_cpu[hot_eids] = True
        self.hot_slot_map_gpu.fill_(-1)
        self.hot_slot_map_gpu[hot_eids.to(self.device)] = torch.arange(k, dtype=torch.int32, device=self.device)
        self.hot_codes[:k].copy_(self.hot_src.codes[hot_eids], non_blocking=False)
        self.hot_scales[:k].copy_(self.hot_src.scales[hot_eids], non_blocking=False)
        return int(k)

    def update_online_hotset(self, recent_event_ids: torch.Tensor | np.ndarray, decay: float = 0.7) -> int:
        """Strictly causal online Zone 2 update using exponentially decayed historical frequency
        (zero future lookahead, used during online streaming inference)."""
        if self.hot_cap == 0:
            return 0
        arr = recent_event_ids.detach().cpu().numpy() if isinstance(recent_event_ids, torch.Tensor) else np.asarray(recent_event_ids)
        arr = arr[arr >= 0]
        self._online_freq_cpu *= float(decay)
        if arr.size > 0:
            vals, cnts = np.unique(arr, return_counts=True)
            self._online_freq_cpu[vals] += cnts.astype(np.float32)
        # Exclude current Zone 1 recency window from Zone 2 candidates
        scores = self._online_freq_cpu.copy()
        scores[self.rec_start : self.rec_stop] = 0.0
        nz = np.flatnonzero(scores > 1e-4)
        if nz.size == 0:
            return 0
        k = min(self.hot_cap, int(nz.size))
        nz_scores = scores[nz]
        top_local = np.argpartition(-nz_scores, k - 1)[:k] if k < nz.size else np.arange(nz.size)
        hot_eids = torch.from_numpy(nz[top_local].astype(np.int64))
        self.hot_mask_cpu.zero_()
        self.hot_mask_cpu[hot_eids] = True
        self.hot_slot_map_gpu.fill_(-1)
        self.hot_slot_map_gpu[hot_eids.to(self.device)] = torch.arange(k, dtype=torch.int32, device=self.device)
        self.hot_codes[:k].copy_(self.hot_src.codes[hot_eids], non_blocking=False)
        self.hot_scales[:k].copy_(self.hot_src.scales[hot_eids], non_blocking=False)
        return int(k)

    def prepare_host_transfer_3tier(self, event_ids_cpu: torch.Tensor, stream: torch.cuda.Stream | None = None):
        """3-tier cold dispatch: GPU INT8 (Zone 1/2) + Host Warm INT4 (eid >= warm_boundary) + Host Cold INT2."""
        if self.archive_src is None:
            raise ValueError("archive_int2_table must be provided for 3-tier execution")
        flat = event_ids_cpu.reshape(-1)
        valid = flat >= 0
        if valid.any():
            max_eid = int(flat[valid].max().item())
            if not (self.rec_start <= max_eid < self.rec_stop):
                self.recenter_recency(max_eid)

        in_rec = valid & (flat >= self.rec_start) & (flat < self.rec_stop)
        in_hot = valid & (~in_rec) & self.hot_mask_cpu[flat.clamp(min=0)]
        is_miss = valid & (~in_rec) & (~in_hot)

        warm_boundary = max(0, self.rec_start - self.warm_span)
        is_m4 = is_miss & (flat >= warm_boundary)
        is_m2 = is_miss & (~is_m4)

        rec_n = int(in_rec.sum().item())
        hot_n = int(in_hot.sum().item())
        miss_n = int(is_miss.sum().item())

        m4_inv_cpu = torch.full((flat.numel(),), -1, dtype=torch.int32)
        m2_inv_cpu = torch.full((flat.numel(),), -1, dtype=torch.int32)
        tx_bytes = 0
        u_count = 0

        if bool(is_m4.any()):
            p4 = torch.nonzero(is_m4, as_tuple=False).squeeze(-1)
            u4, inv4 = torch.unique(flat[p4], return_inverse=True)
            m4_inv_cpu[p4] = inv4.to(torch.int32)
            p4_codes = self.cold_src.codes[u4]
            p4_scales = self.cold_src.scales[u4]
            u_count += int(u4.numel())
            tx_bytes += p4_codes.nbytes + p4_scales.nbytes
        else:
            p4_codes = self.cold_src.codes[:0]
            p4_scales = self.cold_src.scales[:0]

        if bool(is_m2.any()):
            p2 = torch.nonzero(is_m2, as_tuple=False).squeeze(-1)
            u2, inv2 = torch.unique(flat[p2], return_inverse=True)
            m2_inv_cpu[p2] = inv2.to(torch.int32)
            p2_codes = self.archive_src.codes[u2]
            p2_scales = self.archive_src.scales[u2]
            u_count += int(u2.numel())
            tx_bytes += p2_codes.nbytes + p2_scales.nbytes
        else:
            p2_codes = self.archive_src.codes[:0]
            p2_scales = self.archive_src.scales[:0]

        self.stats.recency_hits += rec_n
        self.stats.hot_hits += hot_n
        self.stats.cold_misses += miss_n
        self.stats.unique_miss_rows += u_count
        self.stats.pcie_bytes_transferred += tx_bytes

        if self.device.type == "cuda":
            target_stream = stream if stream is not None else torch.cuda.current_stream(self.device)
            with torch.cuda.stream(target_stream):
                return (
                    "3tier",
                    flat.to(self.device, non_blocking=True),
                    m4_inv_cpu.to(self.device, non_blocking=True),
                    m2_inv_cpu.to(self.device, non_blocking=True),
                    p4_codes.to(self.device, non_blocking=True),
                    p4_scales.to(self.device, non_blocking=True),
                    p2_codes.to(self.device, non_blocking=True),
                    p2_scales.to(self.device, non_blocking=True),
                    event_ids_cpu.shape,
                )
        return ("3tier", flat, m4_inv_cpu, m2_inv_cpu, p4_codes, p4_scales, p2_codes, p2_scales, event_ids_cpu.shape)

    def materialize_3tier(self, prepared_tuple, *, out: torch.Tensor | None = None, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        _, ids_dev, m4_inv_dev, m2_inv_dev, p4_dev, s4_dev, p2_dev, s2_dev, orig_shape = prepared_tuple
        S = ids_dev.numel()
        out_flat = torch.empty((S, self.dim), dtype=out_dtype, device=self.device) if out is None else out.view(S, self.dim)
        if S == 0:
            return out_flat.view(*orig_shape, self.dim)
        if self.device.type == "cuda" and kernels.HAS_TRITON:
            block_d = triton.next_power_of_2(self.dim)
            with torch.cuda.device(self.device):
                _dualzone_3tier_gather_kernel[(S,)](
                    self.rec_codes, self.rec_scales,
                    self.hot_codes, self.hot_scales,
                    self.hot_slot_map_gpu,
                    p4_dev, s4_dev, p2_dev, s2_dev,
                    ids_dev, m4_inv_dev, m2_inv_dev, out_flat,
                    self.rec_start, self.rec_stop, self.rec_cap,
                    S, D=self.dim, BLOCK_D=block_d, num_warps=4,
                )
            return out_flat.view(*orig_shape, self.dim)
        raise RuntimeError("3-tier materialize requires CUDA + Triton")

    def prepare_host_transfer(self, event_ids_cpu: torch.Tensor, stream: torch.cuda.Stream | None = None):
        """Deduplicate cold misses on host and enqueue async packed INT4/INT2 H2D copies."""
        flat = event_ids_cpu.reshape(-1)
        valid = flat >= 0
        if valid.any():
            max_eid = int(flat[valid].max().item())
            if not (self.rec_start <= max_eid < self.rec_stop):
                self.recenter_recency(max_eid)

        in_rec = valid & (flat >= self.rec_start) & (flat < self.rec_stop)
        in_hot = valid & (~in_rec) & self.hot_mask_cpu[flat.clamp(min=0)]
        is_miss = valid & (~in_rec) & (~in_hot)

        rec_n = int(in_rec.sum().item())
        hot_n = int(in_hot.sum().item())
        miss_n = int(is_miss.sum().item())

        miss_inv_cpu = torch.full((flat.numel(),), -1, dtype=torch.int32)
        if miss_n > 0:
            miss_pos = torch.nonzero(is_miss, as_tuple=False).squeeze(-1)
            u_miss, inv_m = torch.unique(flat[miss_pos], return_inverse=True)
            miss_inv_cpu[miss_pos] = inv_m.to(torch.int32)
            packed_cpu = self.cold_src.codes[u_miss]
            scale_cpu = self.cold_src.scales[u_miss]
            u_count = int(u_miss.numel())
            tx_bytes = packed_cpu.nbytes + scale_cpu.nbytes
        else:
            packed_cpu = self.cold_src.codes[:0]
            scale_cpu = self.cold_src.scales[:0]
            u_count = 0
            tx_bytes = 0

        self.stats.recency_hits += rec_n
        self.stats.hot_hits += hot_n
        self.stats.cold_misses += miss_n
        self.stats.unique_miss_rows += u_count
        self.stats.pcie_bytes_transferred += tx_bytes

        if self.device.type == "cuda":
            target_stream = stream if stream is not None else torch.cuda.current_stream(self.device)
            with torch.cuda.stream(target_stream):
                return (
                    flat.to(self.device, non_blocking=True),
                    miss_inv_cpu.to(self.device, non_blocking=True),
                    packed_cpu.to(self.device, non_blocking=True),
                    scale_cpu.to(self.device, non_blocking=True),
                    event_ids_cpu.shape,
                )
        return flat, miss_inv_cpu, packed_cpu, scale_cpu, event_ids_cpu.shape

    def materialize(
        self,
        prepared_tuple,
        *,
        out: torch.Tensor | None = None,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Assemble full output tensor via fused Triton kernel (or PyTorch fallback on CPU)."""
        ids_dev, miss_inv_dev, packed_dev, scale_dev, orig_shape = prepared_tuple
        S = ids_dev.numel()
        if out is None:
            out_flat = torch.empty((S, self.dim), dtype=out_dtype, device=self.device)
        else:
            out_flat = out.view(S, self.dim)

        if S == 0:
            return out_flat.view(*orig_shape, self.dim)

        if self.device.type == "cuda" and kernels.HAS_TRITON:
            block_d = triton.next_power_of_2(self.dim)
            with torch.cuda.device(self.device):
                if self.cold_src.bits == 4:
                    _dualzone_int4_gather_kernel[(S,)](
                        self.rec_codes, self.rec_scales,
                        self.hot_codes, self.hot_scales,
                        self.hot_slot_map_gpu,
                        packed_dev, scale_dev,
                        ids_dev, miss_inv_dev, out_flat,
                        self.rec_start, self.rec_stop, self.rec_cap,
                        S, D=self.dim, BLOCK_D=block_d, num_warps=4,
                    )
                else:
                    _dualzone_int2_gather_kernel[(S,)](
                        self.rec_codes, self.rec_scales,
                        self.hot_codes, self.hot_scales,
                        self.hot_slot_map_gpu,
                        packed_dev, scale_dev,
                        ids_dev, miss_inv_dev, out_flat,
                        self.rec_start, self.rec_stop, self.rec_cap,
                        S, D=self.dim, BLOCK_D=block_d, num_warps=4,
                    )
            return out_flat.view(*orig_shape, self.dim)

        # Exact PyTorch fallback (CPU or no Triton)
        out_flat.zero_()
        valid = ids_dev >= 0
        in_rec = valid & (ids_dev >= self.rec_start) & (ids_dev < self.rec_stop)
        if in_rec.any():
            r_slot = ids_dev[in_rec] % self.rec_cap
            out_flat[in_rec] = decode_packed_torch(self.rec_codes[r_slot], self.rec_scales[r_slot], 8, out_dtype)
        not_rec = valid & (~in_rec)
        if not_rec.any():
            hs = self.hot_slot_map_gpu[ids_dev[not_rec]]
            in_hot_sub = hs >= 0
            not_rec_idx = torch.nonzero(not_rec, as_tuple=False).squeeze(-1)
            if in_hot_sub.any():
                hot_pos = not_rec_idx[in_hot_sub]
                h_slots = hs[in_hot_sub].long()
                out_flat[hot_pos] = decode_packed_torch(self.hot_codes[h_slots], self.hot_scales[h_slots], 8, out_dtype)
            miss_sub = ~in_hot_sub
            if miss_sub.any():
                miss_pos = not_rec_idx[miss_sub]
                mi = miss_inv_dev[miss_pos].long()
                decoded_miss = decode_packed_torch(packed_dev, scale_dev, self.cold_src.bits, out_dtype)
                out_flat[miss_pos] = decoded_miss[mi]
        return out_flat.view(*orig_shape, self.dim)

    def lookup(self, event_ids_cpu: torch.Tensor, *, out: torch.Tensor | None = None, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        prepared = self.prepare_host_transfer(event_ids_cpu)
        return self.materialize(prepared, out=out, out_dtype=out_dtype)
