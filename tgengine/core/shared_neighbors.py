import torch

from . import kernels


if kernels.HAS_TRITON:
    from .kernels import tl, triton

    @triton.jit
    def _count_shared_kernel(
        left, right, left_mask, right_mask, output,
        LEFT_ROW: tl.constexpr, LEFT_COL: tl.constexpr,
        RIGHT_ROW: tl.constexpr, RIGHT_COL: tl.constexpr,
        LEFT_MASK_ROW: tl.constexpr, LEFT_MASK_COL: tl.constexpr,
        RIGHT_MASK_ROW: tl.constexpr, RIGHT_MASK_COL: tl.constexpr,
        LEFT_WIDTH: tl.constexpr, RIGHT_WIDTH: tl.constexpr,
        MAX_ID: tl.constexpr, BLOCK: tl.constexpr, SEARCH_STEPS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        left_valid = tl.load(left_mask + row * LEFT_MASK_ROW + col * LEFT_MASK_COL,
                             col < LEFT_WIDTH, other=False)
        right_valid = tl.load(right_mask + row * RIGHT_MASK_ROW + col * RIGHT_MASK_COL,
                              col < RIGHT_WIDTH, other=False)
        queries = tl.load(left + row * LEFT_ROW + col * LEFT_COL, left_valid, other=0)
        values = tl.load(right + row * RIGHT_ROW + col * RIGHT_COL, right_valid, other=0)
        sentinel = tl.full((BLOCK,), MAX_ID, values.dtype)
        sorted_values = tl.sort(tl.where(right_valid, values, sentinel), descending=False)
        # The valid prefix preserves real MAX_ID entries, even when padding ties with them.
        valid_count = tl.sum(right_valid.to(tl.int32), 0)
        lower = tl.full((BLOCK,), 0, tl.int32)
        upper = tl.full((BLOCK,), 0, tl.int32) + valid_count
        for _ in range(SEARCH_STEPS):
            middle = (lower + upper) // 2
            values = tl.gather(sorted_values, tl.minimum(middle, BLOCK - 1), axis=0)
            advance = (lower < upper) & (values < queries)
            lower = tl.where(advance, middle + 1, lower)
            upper = tl.where(advance, upper, middle)
        values = tl.gather(sorted_values, tl.minimum(lower, BLOCK - 1), axis=0)
        matches = left_valid & (lower < valid_count) & (queries == values)
        tl.store(output + row, tl.sum(matches.to(tl.int32), 0).to(tl.float32))


def count_shared_neighbors(src_ids, dst_ids, src_mask, dst_mask, *, use_triton=True):
    """Count each valid left occurrence whose ID exists in a valid right slot."""
    if (use_triton and kernels.HAS_TRITON and src_ids.is_cuda
            and not torch._dynamo.is_compiling()
            and src_ids.ndim == dst_ids.ndim == 2 and src_ids.size(0) == dst_ids.size(0)
            and src_ids.size(0) and 0 < src_ids.size(1) <= 1024 and 0 < dst_ids.size(1) <= 1024
            and src_ids.shape == src_mask.shape and dst_ids.shape == dst_mask.shape
            and src_ids.device == dst_ids.device == src_mask.device == dst_mask.device
            and src_ids.dtype == dst_ids.dtype and src_ids.dtype in (torch.int32, torch.int64)
            and not (src_ids.is_neg() or dst_ids.is_neg())
            and src_mask.dtype == dst_mask.dtype == torch.bool):
        block = triton.next_power_of_2(max(src_ids.size(1), dst_ids.size(1)))
        output = src_ids.new_empty((src_ids.size(0),), dtype=torch.float32)
        with torch.cuda.device(src_ids.device):
            _count_shared_kernel[(src_ids.size(0),)](
                src_ids, dst_ids, src_mask, dst_mask, output,
                *src_ids.stride(), *dst_ids.stride(), *src_mask.stride(), *dst_mask.stride(),
                src_ids.size(1), dst_ids.size(1), torch.iinfo(dst_ids.dtype).max,
                block, dst_ids.size(1).bit_length(), num_warps=4,
            )
        return output

    equal = src_ids.unsqueeze(2) == dst_ids.unsqueeze(1)
    valid = src_mask.unsqueeze(2) & dst_mask.unsqueeze(1)
    return (equal & valid).any(dim=2).float().sum(dim=1)
