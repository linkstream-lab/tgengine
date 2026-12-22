"""Single-pass streaming temporal-decay mixed-precision feature quantization.

Implements:
  1. Per-row symmetric INT8, packed INT4 (2 values/byte), and packed INT2 (4 values/byte)
     encoding/decoding with FP16 per-row scales (zero global subspace fitting; supports
     online streaming and inductive unseen text embeddings).
  2. Closed-form Rate-Distortion Optimal Temporal Bit Allocation (Theorem 1):
     given exponential decay weight w(delta_t) ~ exp(-lambda * delta_t) and an average
     bit budget b_bar, solves for optimal tier bit-widths / recency thresholds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class PackedQuantTable:
    """Host-resident packed low-bit feature table with per-row FP16 scales."""

    bits: int                 # 8, 4, or 2
    codes: torch.Tensor       # INT8: (N, D) int8; INT4: (N, D//2) uint8; INT2: (N, D//4) uint8
    scales: torch.Tensor      # (N,) float16
    dim: int                  # original feature dimension D

    @property
    def nbytes(self) -> int:
        return self.codes.nbytes + self.scales.nbytes

    @property
    def compression_ratio(self) -> float:
        fp32_bytes = self.codes.shape[0] * self.dim * 4
        return fp32_bytes / max(1, self.nbytes)


def encode_rowwise_streaming(
    features: np.ndarray | torch.Tensor,
    bits: int,
    *,
    chunk_rows: int = 32768,
    pin_memory: bool = False,
) -> PackedQuantTable:
    """Single-pass streaming symmetric quantization into INT8 / packed INT4 / packed INT2.

    No global statistics or offline SVD/PCA are required: each edge row is quantized
    independently upon arrival in O(D) time.
    """
    if bits not in (8, 4, 2):
        raise ValueError(f"bits must be one of (8, 4, 2), got {bits}")

    arr = features.detach().cpu().numpy() if isinstance(features, torch.Tensor) else np.asarray(features)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature table (N, D), got shape {arr.shape}")
    n_rows, dim = arr.shape
    vals_per_byte = 8 // bits
    if dim % vals_per_byte != 0:
        raise ValueError(f"Feature dim {dim} must be divisible by {vals_per_byte} for {bits}-bit packing")

    if bits == 8:
        codes = torch.empty((n_rows, dim), dtype=torch.int8)
    else:
        codes = torch.empty((n_rows, dim // vals_per_byte), dtype=torch.uint8)
    scales = torch.empty((n_rows,), dtype=torch.float16)

    if bits == 8:
        qmax = 127.0
    elif bits == 4:
        # Signed symmetric range [-7, 7] stored with offset +8 in [1, 15]
        qmax = 7.0
    else:
        # 4-level symmetric mid-riser grid {-1.5, -0.5, +0.5, +1.5} stored as {0, 1, 2, 3}
        qmax = 1.5

    codes_np = codes.numpy()
    scales_np = scales.numpy()

    for start in range(0, n_rows, chunk_rows):
        stop = min(start + chunk_rows, n_rows)
        blk = arr[start:stop].astype(np.float32, copy=False)
        if bits == 2:
            # Outlier-resilient RMS-based scale for 4-level Lloyd-Max-like Gaussian grid
            rms = np.sqrt(np.mean(blk * blk, axis=1))
            sc = np.maximum(rms, 1e-6) * 0.9957
        else:
            max_abs = np.max(np.abs(blk), axis=1)
            sc = np.maximum(max_abs, 1e-6) / qmax
        sc_fp16 = sc.astype(np.float16)
        sc_eff = np.maximum(sc_fp16.astype(np.float32), 1e-6)[:, None]
        scales_np[start:stop] = sc_fp16

        if bits == 8:
            q = np.clip(np.rint(blk / sc_eff), -qmax, qmax)
            codes_np[start:stop] = q.astype(np.int8)
        elif bits == 4:
            q = np.clip(np.rint(blk / sc_eff), -qmax, qmax)
            u = (q.astype(np.int16) + 8).astype(np.uint8)
            codes_np[start:stop] = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
        else:
            # Map x/sc to nearest of {-1.5, -0.5, +0.5, +1.5} -> indices {0, 1, 2, 3}
            u = np.clip(np.floor(blk / sc_eff + 2.0), 0, 3).astype(np.uint8)
            codes_np[start:stop] = (
                (u[:, 0::4] & 0x03)
                | ((u[:, 1::4] & 0x03) << 2)
                | ((u[:, 2::4] & 0x03) << 4)
                | ((u[:, 3::4] & 0x03) << 6)
            )

    if pin_memory and torch.cuda.is_available():
        codes = codes.pin_memory()
        scales = scales.pin_memory()

    return PackedQuantTable(bits=bits, codes=codes, scales=scales, dim=dim)


def decode_packed_torch(
    codes: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference PyTorch dequantization for INT8 / packed INT4 / packed INT2."""
    sc = scales.to(torch.float32).unsqueeze(-1)
    if bits == 8:
        return (codes.to(torch.float32) * sc).to(out_dtype)
    if bits == 4:
        lo = (codes & 0x0F).to(torch.float32) - 8.0
        hi = ((codes >> 4) & 0x0F).to(torch.float32) - 8.0
        out = torch.empty((codes.shape[0], codes.shape[1] * 2), dtype=torch.float32, device=codes.device)
        out[:, 0::2] = lo * sc
        out[:, 1::2] = hi * sc
        return out.to(out_dtype)
    if bits == 2:
        q0 = (codes & 0x03).to(torch.float32) - 1.5
        q1 = ((codes >> 2) & 0x03).to(torch.float32) - 1.5
        q2 = ((codes >> 4) & 0x03).to(torch.float32) - 1.5
        q3 = ((codes >> 6) & 0x03).to(torch.float32) - 1.5
        out = torch.empty((codes.shape[0], codes.shape[1] * 4), dtype=torch.float32, device=codes.device)
        out[:, 0::4] = q0 * sc
        out[:, 1::4] = q1 * sc
        out[:, 2::4] = q2 * sc
        out[:, 3::4] = q3 * sc
        return out.to(out_dtype)
    raise ValueError(f"Unsupported bits={bits}")


def optimal_temporal_bit_allocation(
    decay_weights: np.ndarray,
    avg_bits: float,
    allowed_bits: tuple[int, ...] = (2, 4, 8),
) -> np.ndarray:
    """Rate-distortion optimal bit allocation under exponential temporal decay (Theorem 1).

    For independent quantization noise variance sigma_q^2(b) ~ c * 2^(-2b) weighted by
    w_k^2 (where w_k = w(delta_t_k) is the temporal decay weight of history slot k),
    minimizing sum_k w_k^2 * 2^(-2 b_k) subject to (1/K) sum_k b_k <= avg_bits yields:

        b_k* = avg_bits + log2(w_k) - (1/K) sum_j log2(w_j)

    We snap continuous b_k* onto hardware-aligned bit-widths `allowed_bits` while
    respecting the average budget via greedy water-filling refinement.
    """
    w = np.asarray(decay_weights, dtype=np.float64)
    w = np.maximum(w, 1e-12)
    log_w = np.log2(w)
    b_cont = avg_bits + log_w - log_w.mean()
    allowed = np.array(sorted(allowed_bits), dtype=np.int64)
    # Snap each slot to nearest allowed bit-width
    idx = np.argmin(np.abs(b_cont[:, None] - allowed[None, :]), axis=1)
    bits = allowed[idx].copy()

    # Enforce budget <= avg_bits * K by stepping down lowest-weight high-bit slots
    budget = int(math.floor(avg_bits * len(w) + 1e-9))
    while bits.sum() > budget:
        candidates = np.where(bits > allowed[0])[0]
        if not len(candidates):
            break
        # Pick slot with smallest weight^2 * marginal distortion increase
        best_pos = None
        best_cost = float("inf")
        for pos in candidates:
            cur_b = bits[pos]
            lower_b = allowed[allowed < cur_b][-1]
            delta_dist = (w[pos] ** 2) * (2.0 ** (-2 * lower_b) - 2.0 ** (-2 * cur_b))
            cost_per_bit = delta_dist / (cur_b - lower_b)
            if cost_per_bit < best_cost:
                best_cost = cost_per_bit
                best_pos = pos
        cur_b = bits[best_pos]
        bits[best_pos] = allowed[allowed < cur_b][-1]
    return bits
