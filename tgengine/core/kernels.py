"""Kernels for temporal neighbor sampling: CUDA > Triton > PyTorch fallback."""

from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor

# --- Lazy CUDA extension loading (deferred until first use) ---
# Loading at import time conflicts with mamba_ssm's CUDA kernel (global CUDA context clash).
HAS_CUDA_EXT = False
_cuda_ext = None
_cuda_ext_loaded = False


def _load_cuda_kernels(sources):
    from torch.utils.cpp_extension import _get_build_directory, _get_cuda_arch_flags, _import_module_from_library, load

    # Match the binary to its sources and load prebuilt modules without running ninja.
    build_target = (torch.__version__, torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI,
                    tuple(_get_cuda_arch_flags()))
    digest = sha256(repr(build_target).encode())
    for source in sources:
        digest.update(source.read_bytes())
    name = f"tgengine_cuda_{digest.hexdigest()[:16]}"
    build_dir = _get_build_directory(name, verbose=False)
    if (Path(build_dir) / f"{name}.so").is_file():
        try:
            return _import_module_from_library(name, build_dir, True)
        except (ImportError, OSError):
            pass
    try:
        return load(name=name, sources=[str(source) for source in sources], verbose=False)
    except Exception:
        old_name = "tgengine_cuda"
        old_dir = _get_build_directory(old_name, verbose=False)
        if (Path(old_dir) / f"{old_name}.so").is_file():
            return _import_module_from_library(old_name, old_dir, True)
        raise


def _ensure_cuda_ext():
    global _cuda_ext, HAS_CUDA_EXT, _cuda_ext_loaded
    if _cuda_ext_loaded:
        return
    # _cuda_ext_loaded set True only after successful load (allow retry on transient failure)
    # Preload libcudart from torch lib dir so the extension .so can find it
    # without LD_LIBRARY_PATH (os.environ LD_LIBRARY_PATH does not affect dlopen post-start)
    import ctypes
    try:
        _sp = os.path.dirname(torch.__file__)
        _cands = [
            os.path.join(_sp, "lib", "libcudart.so.12"),
            os.path.join(_sp, "..", "nvidia", "cuda_runtime", "lib", "libcudart.so.12"),
            os.path.expanduser("~/cuda128/lib64/libcudart.so.12"),
        ]
        for _p in _cands:
            if os.path.exists(_p):
                ctypes.CDLL(_p, mode=ctypes.RTLD_GLOBAL)
                break
    except Exception:
        pass
    # CUDA_HOME detection: prefer 12.8 (cuda128 symlink) over system /usr/local/cuda (11.7)
    _cuda128 = os.path.expanduser("~/cuda128")
    if os.path.isdir(_cuda128) and os.path.isdir(os.path.join(_cuda128, "lib64")):
        os.environ["CUDA_HOME"] = _cuda128
        os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + os.path.join(_cuda128, "bin")
    try:
        _csrc_dir = Path(__file__).parent / "csrc"
        sources = [_csrc_dir / "temporal_sample.cu", _csrc_dir / "window_aggregates.cu"]
        if torch.cuda.is_available() and all(source.is_file() for source in sources):
            _cuda_ext = _load_cuda_kernels(sources)
            HAS_CUDA_EXT = True
            _cuda_ext_loaded = True
    except Exception:
        pass


def indexed_window_aggregates(graph, nodes, times, widths, partners):
    native = getattr(_cuda_ext, "indexed_window_aggregates", None)
    if native is None or not nodes.is_cuda or not 1 <= len(widths) <= 8:
        return None
    offsets, rows, counts = graph._offsets, graph.rows, graph.counts
    src, dst, timestamps = graph.table[:3]
    ids = (offsets, rows, src, dst, nodes, partners)
    if (any(x is not None and (x.dtype not in (torch.int32, torch.int64) or not x.is_contiguous())
            for x in ids)
            or counts is not None and (counts.dtype != offsets.dtype or not counts.is_contiguous())
            or timestamps.dtype not in (torch.float32, torch.float64) or not timestamps.is_contiguous()
            or timestamps.requires_grad or times.requires_grad):
        return None
    result = native(offsets, rows, src, dst, timestamps, counts, nodes, times, partners, widths)
    return result[0], result[1], result[2] if partners is not None else None


# --- Triton fallback ---
HAS_TRITON = False

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    pass


if HAS_TRITON:

    @triton.jit
    def _recent_slots(offsets, times, ids, counts, node, query_time, num_nodes,
                      K: tl.constexpr, BLOCK: tl.constexpr, INDEXED: tl.constexpr):
        has_row = (node >= 0) & (node < num_nodes)
        start = tl.load(offsets + node, mask=has_row, other=0)
        lo = start
        hi = tl.load(offsets + node + 1, mask=has_row, other=0)
        if counts is not None:
            hi = start + tl.load(counts + node, mask=has_row, other=0)
        while lo < hi:
            mid = lo + (hi - lo) // 2
            time_idx = tl.load(ids + mid) if INDEXED else mid
            before = tl.load(times + time_idx) < query_time
            lo = tl.where(before, mid + 1, lo)
            hi = tl.where(before, hi, mid)

        slot = tl.arange(0, BLOCK)
        idx = lo.to(tl.int64) - K + slot
        valid = (slot < K) & (idx >= start)
        return slot, idx, valid

    @triton.jit
    def _temporal_recent_k_kernel(offsets, times, ids, nodes, query_times, out_ids, out_times,
                                  out_mask, out_idx, num_nodes, K: tl.constexpr, BLOCK: tl.constexpr,
                                  WITH_FEATURES: tl.constexpr, counts=None, INDEXED: tl.constexpr = False):
        row = tl.program_id(0)
        slot, idx, valid = _recent_slots(offsets, times, ids, counts, tl.load(nodes + row),
                                         tl.load(query_times + row), num_nodes, K, BLOCK, INDEXED)
        out = row.to(tl.int64) * K + slot
        entry = tl.load(ids + idx, valid, other=-1)
        time_idx = entry if INDEXED else idx
        tl.store(out_ids + out, entry, slot < K)
        tl.store(out_times + out, tl.load(times + time_idx, valid, other=0.0), slot < K)
        tl.store(out_mask + out, valid, slot < K)
        if WITH_FEATURES:
            tl.store(out_idx + out, tl.where(valid, idx, 0), slot < K)

    @triton.jit
    def _indexed_features_kernel(offsets, times, rows, counts, nodes, cutoffs, event_src, event_dst,
                                 features, out_ids, out_times, out_mask, out_feats, num_nodes,
                                 K: tl.constexpr, BLOCK: tl.constexpr, SRC_STRIDE: tl.constexpr,
                                 DST_STRIDE: tl.constexpr, ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr,
                                 WIDTH: tl.constexpr, RAW_WIDTH: tl.constexpr, FEATURE_BLOCK: tl.constexpr,
                                 SCALE: tl.constexpr):
        row = tl.program_id(0)
        node = tl.load(nodes + row)
        slot, idx, valid = _recent_slots(offsets, times, rows, counts, node, tl.load(cutoffs + row),
                                         num_nodes, K, BLOCK, True)
        event = tl.load(rows + idx, valid, other=0).to(tl.int64)
        src = tl.load(event_src + event * SRC_STRIDE, valid, other=-1)
        dst = tl.load(event_dst + event * DST_STRIDE, valid, other=-1)
        out = row.to(tl.int64) * K + slot
        tl.store(out_ids + out, tl.where(src == node, dst, src), slot < K)
        tl.store(out_times + out, tl.load(times + event, valid, other=0.0), slot < K)
        tl.store(out_mask + out, valid, slot < K)
        if WIDTH:
            col = tl.arange(0, FEATURE_BLOCK)
            values = tl.load(features + event[:, None] * ROW_STRIDE + col[None, :] * COL_STRIDE,
                             valid[:, None] & (col[None, :] < RAW_WIDTH), other=0)
            if SCALE is not None:
                values = values.to(tl.float32) * SCALE
            tl.store(out_feats + out[:, None] * WIDTH + col[None, :], values,
                     (slot[:, None] < K) & (col[None, :] < WIDTH))

    @triton.jit
    def _materialize_indexed_features(rows, event_src, event_dst, nodes, features, out_ids, out_feats,
                                      slots, K, SRC_STRIDE: tl.constexpr, DST_STRIDE: tl.constexpr,
                                      ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr,
                                      WIDTH: tl.constexpr, RAW_WIDTH: tl.constexpr,
                                      SLOT_BLOCK: tl.constexpr, FEATURE_BLOCK: tl.constexpr,
                                      FEATURE_TILES: tl.constexpr, SCALE: tl.constexpr):
        tile = tl.program_id(0)
        col_tile = tile % FEATURE_TILES
        slot = (tile // FEATURE_TILES).to(tl.int64) * SLOT_BLOCK + tl.arange(0, SLOT_BLOCK)
        col = col_tile * FEATURE_BLOCK + tl.arange(0, FEATURE_BLOCK)
        event = tl.load(rows + slot, slot < slots, other=-1).to(tl.int64)
        valid = event >= 0
        if col_tile == 0:
            node = tl.load(nodes + slot // K, slot < slots, other=-1)
            src = tl.load(event_src + event * SRC_STRIDE, valid, other=-1)
            dst = tl.load(event_dst + event * DST_STRIDE, valid, other=-1)
            tl.store(out_ids + slot, tl.where(src == node, dst, src), slot < slots)
        values = tl.load(features + event[:, None] * ROW_STRIDE + col[None, :] * COL_STRIDE,
                         valid[:, None] & (col[None, :] < RAW_WIDTH), other=0)
        if SCALE is not None:
            values = values.to(tl.float32) * SCALE
        tl.store(out_feats + slot[:, None] * WIDTH + col[None, :], values,
                 (slot[:, None] < slots) & (col[None, :] < WIDTH))

    @triton.jit
    def _unpack_int8_host_features(packed, inverse, output, size,
                                   WIDTH: tl.constexpr, RAW_WIDTH: tl.constexpr,
                                   PAD_OFFSET: tl.constexpr, SCALE: tl.constexpr,
                                   BLOCK: tl.constexpr):
        pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        column = pos % WIDTH
        row = tl.load(inverse + pos // WIDTH, pos < size, other=0) - PAD_OFFSET
        code = tl.load(packed + row * RAW_WIDTH + column,
                       (pos < size) & (row >= 0) & (column < RAW_WIDTH), other=0)
        tl.store(output + pos, code.to(tl.float32) * SCALE, pos < size)


# ============================================================================
# Python wrappers
# ============================================================================

def cuda_temporal_recent_k(
    offsets: Tensor,
    nbr_times: Tensor,
    nbr_ids: Tensor,
    nbr_feats: Tensor,
    query_nodes: Tensor,
    query_times: Tensor,
    k: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fused CUDA kernel: binary search + feature copy in one launch."""
    _ensure_cuda_ext()
    query_nodes_i64 = query_nodes.to(torch.int64).contiguous()
    query_times_f64 = query_times.to(torch.float64).contiguous()

    results = _cuda_ext.temporal_recent_k(
        offsets, nbr_times, nbr_ids, nbr_feats,
        query_nodes_i64, query_times_f64, k,
    )
    out_ids, out_times, out_feats, out_mask = results
    return out_ids, out_times, out_feats, out_mask.bool()


def cuda_temporal_recent_2hop(
    offsets: Tensor,
    nbr_times: Tensor,
    nbr_ids: Tensor,
    nbr_feats: Tensor,
    query_nodes: Tensor,
    query_times: Tensor,
    k1: int,
    k2: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Fused CUDA 2-hop: hop1 + hop2 in two kernel launches (no Python overhead)."""
    _ensure_cuda_ext()
    query_nodes_i64 = query_nodes.to(torch.int64).contiguous()
    query_times_f64 = query_times.to(torch.float64).contiguous()

    results = _cuda_ext.temporal_recent_2hop(
        offsets, nbr_times, nbr_ids, nbr_feats,
        query_nodes_i64, query_times_f64, k1, k2,
    )
    # hop1: ids, times, feats, mask; hop2: ids, times, feats, mask
    h1_ids, h1_times, h1_feats, h1_mask = results[0], results[1], results[2], results[3]
    h2_ids, h2_times, h2_feats, h2_mask = results[4], results[5], results[6], results[7]
    return h1_ids, h1_times, h1_feats, h1_mask.bool(), h2_ids, h2_times, h2_feats, h2_mask.bool()


def cuda_co_neighbor_count(
    offsets: Tensor,
    nbr_times: Tensor,
    nbr_ids: Tensor,
    src_nodes: Tensor,
    dst_nodes: Tensor,
    query_times: Tensor,
    k: int,
) -> Tensor:
    """CUDA co-neighbor counting using shared memory."""
    _ensure_cuda_ext()
    src_i64 = src_nodes.to(torch.int64).contiguous()
    dst_i64 = dst_nodes.to(torch.int64).contiguous()
    times_f64 = query_times.to(torch.float64).contiguous()

    return _cuda_ext.co_neighbor_count(
        offsets, nbr_times, nbr_ids,
        src_i64, dst_i64, times_f64, k,
    )


def cuda_co_occurrence_freq(
    a_ids: Tensor,
    b_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    """CUDA co-occurrence frequency for DyGFormer.

    Args:
        a_ids: (B, K) int32, -1 for padding
        b_ids: (B, K) int32, -1 for padding

    Returns:
        a_freq: (B, K, 2) — [self_count, cross_count] per position
        b_freq: (B, K, 2) — [cross_count, self_count] per position
    """
    _ensure_cuda_ext()
    a_ids_i32 = a_ids.to(torch.int32).contiguous()
    b_ids_i32 = b_ids.to(torch.int32).contiguous()
    results = _cuda_ext.co_occurrence_freq(a_ids_i32, b_ids_i32)
    return results[0], results[1]


def triton_temporal_recent_k(
    offsets: Tensor,
    nbr_times: Tensor,
    nbr_ids: Tensor,
    nbr_feats: Tensor,
    query_nodes: Tensor,
    query_times: Tensor,
    k: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Search frozen CSR rows and read just the requested columns."""
    n = query_nodes.numel()
    width = nbr_feats.size(1)
    ids = nbr_ids.new_empty((n, k))
    times = nbr_times.new_empty((n, k))
    mask = torch.empty((n, k), device=query_nodes.device, dtype=torch.bool)
    if n == 0 or nbr_ids.numel() == 0:
        return ids.fill_(-1), times.zero_(), nbr_feats.new_zeros((n, k, width)), mask.zero_()

    indices = offsets.new_empty((n, k)) if width else offsets
    with torch.cuda.device(query_nodes.device):
        _temporal_recent_k_kernel[(n,)](
            offsets, nbr_times, nbr_ids, query_nodes.long().contiguous(),
            query_times.double().contiguous(), ids, times, mask, indices,
            offsets.numel() - 1, k, triton.next_power_of_2(k), bool(width),
        )
    features = (nbr_feats[indices].masked_fill(~mask.unsqueeze(-1), 0.0) if width
                else nbr_feats.new_empty((n, k, 0)))
    return ids, times, features, mask


if HAS_TRITON:
    @triton.jit
    def _pair_frequency_kernel(a, b, a_out, b_out, K: tl.constexpr, BLOCK: tl.constexpr,
                               ROWS: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * K
        cols = tl.arange(0, BLOCK)
        positions = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
        a_keys = tl.load(a + row + positions, positions < K, other=-1)
        b_keys = tl.load(b + row + positions, positions < K, other=-1)
        a_values = tl.load(a + row + cols, cols < K, other=-1)
        b_values = tl.load(b + row + cols, cols < K, other=-1)
        output = 2 * (row + positions)
        a_in_a = tl.sum((a_keys[:, None] == a_values[None, :]).to(tl.int32), 1)
        a_in_b = tl.sum((a_keys[:, None] == b_values[None, :]).to(tl.int32), 1)
        b_in_a = tl.sum((b_keys[:, None] == a_values[None, :]).to(tl.int32), 1)
        b_in_b = tl.sum((b_keys[:, None] == b_values[None, :]).to(tl.int32), 1)
        tl.store(a_out + output, tl.where(a_keys == -1, 0, a_in_a), positions < K)
        tl.store(a_out + output + 1, tl.where(a_keys == -1, 0, a_in_b), positions < K)
        tl.store(b_out + output, tl.where(b_keys == -1, 0, b_in_a), positions < K)
        tl.store(b_out + output + 1, tl.where(b_keys == -1, 0, b_in_b), positions < K)


def pair_frequencies(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """For each token return its frequencies in (left history, right history). Padding is -1."""
    if a.ndim != 2 or b.ndim != 2 or a.size(0) != b.size(0) or a.device != b.device:
        raise ValueError("Expected two ID matrices with matching batch size and device")
    k = a.size(1)
    if (a.is_cuda and a.shape == b.shape and a.size(0) and 0 < k <= 512
            and not torch._dynamo.is_compiling()):
        with torch.cuda.device(a.device):
            if (HAS_CUDA_EXT and hasattr(_cuda_ext, "co_occurrence_freq")
                    and a.dtype == b.dtype == torch.int32 and torch.cuda.current_stream().cuda_stream == 0):
                return cuda_co_occurrence_freq(a, b)
            if HAS_TRITON:
                left = a.new_empty((*a.shape, 2), dtype=torch.float32)
                right = torch.empty_like(left)
                _pair_frequency_kernel[(a.size(0), triton.cdiv(k, 8))](
                    a.contiguous(), b.contiguous(), left, right, k, triton.next_power_of_2(k), 8,
                )
                return left, right

    a_sorted = a.sort(dim=1).values
    b_sorted = b.sort(dim=1).values

    def frequencies(ids):
        keys = ids.contiguous()
        left = torch.searchsorted(a_sorted, keys, right=True) - torch.searchsorted(a_sorted, keys)
        right = torch.searchsorted(b_sorted, keys, right=True) - torch.searchsorted(b_sorted, keys)
        return torch.stack((left, right), dim=-1).float().masked_fill_((keys == -1).unsqueeze(-1), 0)

    return frequencies(a), frequencies(b)


def indexed_recent(offsets, rows, times, counts, nodes, cutoffs, k):
    shape = (nodes.numel(), k)
    ids = rows.new_empty(shape)
    timestamps = times.new_empty(shape)
    mask = torch.empty(shape, device=nodes.device, dtype=torch.bool)
    if nodes.numel():
        with torch.cuda.device(nodes.device):
            _temporal_recent_k_kernel[(nodes.numel(),)](
                offsets, times, rows, nodes.contiguous(), cutoffs.contiguous(), ids, timestamps,
                mask, offsets, offsets.numel() - 1, k, triton.next_power_of_2(k), False,
                counts, True,
            )
    return ids, timestamps, mask


def unpack_int8_host_features(packed, inverse, width, padding, scale):
    values = torch.empty((*inverse.shape, width), dtype=torch.float32, device=packed.device)
    if values.numel():
        block = 512
        with torch.cuda.device(packed.device):
            _unpack_int8_host_features[(triton.cdiv(values.numel(), block),)](
                packed, inverse, values, values.numel(), width, packed.size(1),
                int(padding), scale, block,
            )
    return values


def indexed_recent_features(offsets, rows, table, counts, nodes, cutoffs, k, width, *, scale=None):
    """Gather neighbor IDs, timestamps and feature columns directly from shared event rows."""
    if k * width > 8192:
        return _indexed_recent_tiled(offsets, rows, table, counts, nodes, cutoffs, k, width, scale)
    src, dst, times, features = table
    shape = (nodes.numel(), k)
    ids = nodes.new_empty(shape, dtype=torch.int32)
    timestamps = times.new_empty(shape)
    mask = nodes.new_empty(shape, dtype=torch.bool)
    dtype = features.dtype if scale is None else torch.float32
    values = features.new_empty((*shape, width), dtype=dtype, device=nodes.device)
    if ids.numel():
        with torch.cuda.device(nodes.device):
            _indexed_features_kernel[(nodes.numel(),)](
                offsets, times, rows, counts, nodes.contiguous(), cutoffs.contiguous(), src, dst,
                features, ids, timestamps, mask, values, offsets.numel() - 1, k,
                triton.next_power_of_2(k), src.stride(0), dst.stride(0),
                features.stride(0), features.stride(1), width, features.size(1),
                triton.next_power_of_2(max(1, width)), scale,
            )
    return ids, timestamps, values, mask


def _indexed_recent_tiled(offsets, rows, table, counts, nodes, cutoffs, k, width, scale):
    """Search indexed history once and write wide features in bounded tiles."""
    src, dst, times, features = table
    event_rows, timestamps, mask = indexed_recent(offsets, rows, times, counts, nodes, cutoffs, k)
    ids = nodes.new_empty(event_rows.shape, dtype=torch.int32)
    dtype = features.dtype if scale is None else torch.float32
    values = features.new_empty((*event_rows.shape, width), dtype=dtype)
    slot_block = 8
    feature_block = 128
    feature_tiles = triton.cdiv(width, feature_block)
    if event_rows.numel():
        with torch.cuda.device(nodes.device):
            _materialize_indexed_features[(triton.cdiv(event_rows.numel(), slot_block) * feature_tiles,)](
                event_rows, src, dst, nodes.contiguous(), features, ids, values, event_rows.numel(), k,
                src.stride(0), dst.stride(0), features.stride(0), features.stride(1),
                width, features.size(1), slot_block, feature_block, feature_tiles, scale,
            )
    return ids, timestamps, values, mask
