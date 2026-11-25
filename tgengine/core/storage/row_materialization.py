import torch

from .. import kernels
from ..batch import NeighborData


_ID_DTYPES = (torch.int32, torch.int64)
_VALUE_DTYPES = (
    torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    torch.float16, torch.bfloat16, torch.float32, torch.float64,
)

if kernels.HAS_TRITON:
    import triton
    from triton import language as tl

    @triton.jit(debug=True)
    def _materialize(
        rows, nodes, src, dst, times, features, out_ids, out_times, out_values, out_mask,
        slots, events,
        K: tl.constexpr, ROW_BATCH: tl.constexpr, ROW_SLOT: tl.constexpr, NODE_STRIDE: tl.constexpr,
        SRC_STRIDE: tl.constexpr, DST_STRIDE: tl.constexpr, TIME_STRIDE: tl.constexpr,
        FEATURE_ROW: tl.constexpr, FEATURE_COL: tl.constexpr,
        WIDTH: tl.constexpr, RAW_WIDTH: tl.constexpr, SCALE: tl.constexpr, PADDING_ID: tl.constexpr,
        SLOT_BLOCK: tl.constexpr, FEATURE_BLOCK: tl.constexpr, FEATURE_TILES: tl.constexpr,
    ):
        tile = tl.program_id(0)
        feature_tile = tile % FEATURE_TILES
        slot = (tile // FEATURE_TILES).to(tl.int64) * SLOT_BLOCK + tl.arange(0, SLOT_BLOCK)
        query = slot // K
        active = slot < slots
        event = tl.load(rows + query * ROW_BATCH + (slot % K) * ROW_SLOT, active, other=-1).to(tl.int64)
        valid = (event >= 0) & (event < events)
        if feature_tile == 0:
            tl.device_assert(event < events, "indexed history event row out of bounds")
            node = tl.load(nodes + query * NODE_STRIDE, active, other=0)
            left = tl.load(src + event * SRC_STRIDE, valid, other=0)
            right = tl.load(dst + event * DST_STRIDE, valid, other=0)
            time = tl.load(times + event * TIME_STRIDE, valid, other=0)
            neighbor = tl.where(left == node, right, left)
            tl.store(out_ids + slot, tl.where(valid, neighbor, PADDING_ID), active)
            tl.store(out_times + slot, time, active)
            tl.store(out_mask + slot, valid, active)
        if WIDTH > 0:
            column = feature_tile * FEATURE_BLOCK + tl.arange(0, FEATURE_BLOCK)
            value = tl.load(features + event[:, None] * FEATURE_ROW + column[None, :] * FEATURE_COL,
                            valid[:, None] & (column[None, :] < RAW_WIDTH), other=0)
            if SCALE is not None:
                value = value.to(tl.float32) * SCALE
            tl.store(out_values + slot[:, None] * WIDTH + column[None, :], value,
                     active[:, None] & (column[None, :] < WIDTH))


def try_materialize(table, nodes, event_rows, width, scale, padding_id, include_edge_feat):
    if not kernels.HAS_TRITON or not nodes.is_cuda or nodes.dtype not in _ID_DTYPES:
        return None
    if (torch.compiler.is_compiling() or torch.autograd.forward_ad._current_level >= 0
            or torch._C._are_functorch_transforms_active()):
        return None
    src, dst, times, features = table
    if (src.dtype not in _ID_DTYPES or dst.dtype not in _ID_DTYPES
            or times.dtype not in _VALUE_DTYPES or times.requires_grad
            or src.shape != times.shape or dst.shape != times.shape
            or any(tensor.is_neg() for tensor in (src, dst, times, nodes, event_rows))):
        return None
    if include_edge_feat and features.requires_grad:
        return None
    width = width if include_edge_feat else 0
    if width and (features.device != nodes.device or features.dtype not in _VALUE_DTYPES
                  or features.size(0) != times.numel() or features.is_neg()):
        return None
    shape = event_rows.shape
    ids = nodes.new_empty(shape, dtype=torch.int32)
    timestamps = times.new_empty(shape)
    mask = nodes.new_empty(shape, dtype=torch.bool)
    dtype = features.dtype if scale is None else torch.float32
    values = features.new_empty((*shape, width), dtype=dtype, device=nodes.device)
    if event_rows.numel():
        feature_block = min(256, triton.next_power_of_2(max(width, 1)))
        feature_tiles = max(1, triton.cdiv(width, feature_block))
        slot_block = min(128, 1024 // feature_block)
        feature_strides = features.stride() if width else (0, 0)
        with torch.cuda.device(nodes.device):
            _materialize[(triton.cdiv(event_rows.numel(), slot_block) * feature_tiles,)](
                event_rows, nodes, src, dst, times, features if width else None,
                ids, timestamps, values, mask, event_rows.numel(), times.numel(), shape[1],
                *event_rows.stride(), nodes.stride(0), src.stride(0), dst.stride(0), times.stride(0),
                *feature_strides, width, features.size(1), scale, padding_id,
                slot_block, feature_block, feature_tiles,
            )
    return NeighborData(ids, timestamps, values, mask)
