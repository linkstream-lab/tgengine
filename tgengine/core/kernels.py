"""Kernels for temporal neighbor sampling: CUDA > Triton > PyTorch fallback."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import Tensor

# --- Lazy CUDA extension loading (deferred until first use) ---
# Loading at import time conflicts with mamba_ssm's CUDA kernel (global CUDA context clash).
HAS_CUDA_EXT = False
_cuda_ext = None
_cuda_ext_loaded = False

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
    import os
    _cuda128 = os.path.expanduser("~/cuda128")
    if os.path.isdir(_cuda128) and os.path.isdir(os.path.join(_cuda128, "lib64")):
        os.environ["CUDA_HOME"] = _cuda128
        os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + os.path.join(_cuda128, "bin")
    try:
        _csrc_dir = Path(__file__).parent / "csrc"
        if (_csrc_dir / "temporal_sample.cu").exists() and torch.cuda.is_available():
            # Load the extension .so. Prefer the cached build via cpp_extension's
            # internal loader (skips ninja — system ninja needs GLIBC_2.35+ and
            # breaks under the glibc 2.39 process switch used for mamba_ssm).
            import os as _os
            _cache_dir = _os.path.expanduser(
                "~/.cache/torch_extensions/py311_cu128/tgengine_cuda"
            )
            _so = _os.path.join(_cache_dir, "tgengine_cuda.so")
            if _os.path.exists(_so):
                from torch.utils.cpp_extension import _import_module_from_library
                _cuda_ext = _import_module_from_library(
                    "tgengine_cuda", _cache_dir, True
                )
            else:
                from torch.utils.cpp_extension import load as _load_ext
                _cuda_ext = _load_ext(
                    name="tgengine_cuda",
                    sources=[str(_csrc_dir / "temporal_sample.cu")],
                    verbose=False,
                )
            HAS_CUDA_EXT = True
            _cuda_ext_loaded = True
    except Exception:
        pass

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
    def _temporal_recent_k_kernel(offsets, times, ids, nodes, query_times, out_ids, out_times,
                                  out_mask, out_idx, num_nodes, K: tl.constexpr, BLOCK: tl.constexpr,
                                  WITH_FEATURES: tl.constexpr):
        row = tl.program_id(0)
        node = tl.load(nodes + row)
        query_time = tl.load(query_times + row)
        has_row = (node >= 0) & (node < num_nodes)
        start = tl.load(offsets + node, mask=has_row, other=0)
        lo = start
        hi = tl.load(offsets + node + 1, mask=has_row, other=0)
        while lo < hi:
            mid = (lo + hi) // 2
            before = tl.load(times + mid) < query_time
            lo = tl.where(before, mid + 1, lo)
            hi = tl.where(before, hi, mid)

        slot = tl.arange(0, BLOCK)
        idx = lo - K + slot
        valid = (slot < K) & (idx >= start)
        out = row * K + slot
        tl.store(out_ids + out, tl.load(ids + idx, valid, other=-1), slot < K)
        tl.store(out_times + out, tl.load(times + idx, valid, other=0.0), slot < K)
        tl.store(out_mask + out, valid, slot < K)
        if WITH_FEATURES:
            tl.store(out_idx + out, tl.where(valid, idx, 0), slot < K)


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
