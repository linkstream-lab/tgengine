import torch

from tgengine.core.kernels import HAS_TRITON


if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _max_run_start(left, right):
        return tl.maximum(left, right)

    @triton.jit
    def _reservoir_keys(sources, counts, draws, slots, keys, increments, batch_size,
                        num_nodes, CAPACITY: tl.constexpr, BLOCK: tl.constexpr):
        block_start = tl.program_id(0).to(tl.int64) * BLOCK
        position = block_start + tl.arange(0, BLOCK)
        active = position < batch_size
        source = tl.load(sources + position, active, other=-1).to(tl.int64)
        previous = tl.load(sources + position - 1, active & (position > 0), other=-1)
        valid = (source >= 0) & (source < num_nodes)
        tl.device_assert(~active | valid, "source index out of bounds")

        # Only the run at the beginning of a block can have started in an earlier block.
        first_source = tl.load(sources + block_start)
        before_block = tl.load(sources + block_start - 1, block_start > 0, other=-1)
        first_start = block_start
        if (block_start > 0) & (first_source == before_block):
            low = tl.full((), 0, tl.int64)
            while low < first_start:
                mid = (low + first_start) // 2
                smaller = tl.load(sources + mid) < first_source
                low = tl.where(smaller, mid + 1, low)
                first_start = tl.where(smaller, first_start, mid)
        run_starts = tl.where(source != previous, position, first_start)
        run_length = position - tl.associative_scan(run_starts, 0, _max_run_start) + 1

        count = tl.load(counts + source, active & valid, other=0)
        edge_number = count + run_length
        fill = edge_number <= CAPACITY
        # PyTorch's scalar / tensor uses a rounded reciprocal followed by multiplication.
        probability = tl.div_rn(1.0, edge_number.to(tl.float32)) * CAPACITY
        draw = tl.load(draws + position, active, other=1.0)
        slot = tl.load(slots + position, active, other=0)
        slot = tl.where(fill, edge_number - 1, slot)
        accepted = valid & (fill | (draw < probability))
        tl.store(keys + position, tl.where(accepted, source * CAPACITY + slot, -1), active)

        next_source = tl.load(sources + position + 1, position + 1 < batch_size, other=-1)
        last_source = valid & (next_source != source)
        tl.store(increments + position, tl.where(last_source, run_length, 0), active)

    @triton.jit
    def _commit_reservoir(sources, source_order, dst, keys, key_order, increments,
                          pool, counts, batch_size, DST_STRIDE: tl.constexpr,
                          BLOCK: tl.constexpr):
        position = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        active = position < batch_size
        key = tl.load(keys + position, active, other=-1)
        next_key = tl.load(keys + position + 1, position + 1 < batch_size, other=-1)
        winner = active & (key >= 0) & (next_key != key)
        source_position = tl.load(key_order + position, winner, other=0)
        original_position = tl.load(source_order + source_position, winner, other=0)
        destination = tl.load(dst + original_position * DST_STRIDE, winner, other=0)
        tl.store(pool + key, destination.to(tl.int32), winner)

        increment = tl.load(increments + position, active, other=0)
        last_source = active & (increment > 0)
        source = tl.load(sources + position, last_source, other=0).to(tl.int64)
        tl.atomic_add(counts + source, increment, last_source, sem="relaxed")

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


def try_update_historical(src, dst, pool, counts, rng_device):
    if (not HAS_TRITON or not pool.is_cuda or src.device != pool.device
            or dst.device != pool.device or src.ndim != 1 or dst.shape != src.shape
            or torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active()
            or dst.is_neg()
            or src.layout != torch.strided or dst.layout != torch.strided
            or src.dtype not in (torch.int32, torch.int64)
            or dst.dtype not in (torch.int32, torch.int64)):
        return False

    with torch.cuda.device(pool.device):
        sources, source_order = src.sort(stable=True)
        batch_size = src.numel()
        num_nodes, capacity = pool.shape
        draws = torch.rand(batch_size, device=rng_device)
        slots = torch.randint(0, capacity, (batch_size,), device=rng_device)
        keys = torch.empty_like(source_order)
        increments = torch.empty_like(source_order)
        block = 128
        grid = (triton.cdiv(batch_size, block),)
        _reservoir_keys[grid](
            sources, counts, draws, slots, keys, increments, batch_size, num_nodes,
            capacity, block, debug=True,
        )
        keys, key_order = keys.sort(stable=True)
        _commit_reservoir[grid](
            sources, source_order, dst, keys, key_order, increments, pool, counts,
            batch_size, dst.stride(0), block,
        )
    torch.autograd.graph.increment_version((pool, counts))
    return True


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
