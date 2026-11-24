import torch

from tgengine.core.kernels import HAS_TRITON


if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _gather_historical(src, pool, counts, draws, fallback, out, batch_size, num_nodes,
                           CAPACITY: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        active = index < batch_size * K
        node = tl.load(src + index // K, active, other=-1).to(tl.int64)
        valid_source = active & (node >= 0) & (node < num_nodes)
        count = tl.load(counts + node, valid_source, other=0)
        size = tl.minimum(count, CAPACITY)
        draw = tl.load(draws + index, active, other=0.0)
        slot = (draw * size.to(tl.float32)).to(tl.int64)
        slot = tl.minimum(slot, size - 1)
        negative = tl.load(pool + node * CAPACITY + slot, valid_source & (size > 0), other=-1)
        missing = (negative < 0) | (negative >= num_nodes)
        substitute = tl.load(fallback + index, active & missing, other=0)
        tl.store(out + index, tl.where(missing, substitute, negative), active)


def _gather_historical_torch(src, pool, counts, draws, fallback):
    num_nodes, capacity = pool.shape
    valid_source = (src >= 0) & (src < num_nodes)
    safe_src = torch.where(valid_source, src, 0).long()
    size = counts[safe_src].clamp(max=capacity).unsqueeze(1)
    slots = (draws * size.float()).long()
    slots = torch.minimum(slots, (size - 1).clamp_min(0))
    negative = pool[safe_src.unsqueeze(1), slots]
    valid = valid_source.unsqueeze(1) & (size > 0) & (negative >= 0) & (negative < num_nodes)
    return torch.where(valid, negative, fallback)


def sample_historical_multi(src, pool, counts, num_negatives, *, use_triton=True):
    if src.ndim != 1 or src.dtype not in (torch.int32, torch.int64) or src.device != pool.device:
        raise ValueError("src must be an int32 or int64 vector on the reservoir device")
    shape = (src.numel(), num_negatives)
    if src.numel() == 0:
        return src.new_empty(shape, dtype=torch.long)
    draws = torch.rand(shape, dtype=torch.float32, device=src.device)
    fallback = torch.randint(pool.size(0), shape, device=src.device)
    if src.is_cuda and HAS_TRITON and use_triton:
        output = torch.empty_like(fallback)
        block = 256
        with torch.cuda.device(src.device):
            _gather_historical[(triton.cdiv(output.numel(), block),)](
                src.contiguous(), pool, counts, draws, fallback, output,
                src.numel(), pool.size(0), pool.size(1), num_negatives, block,
            )
        return output
    return _gather_historical_torch(src, pool, counts, draws, fallback)
