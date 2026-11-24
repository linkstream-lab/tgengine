import pytest
import torch

from tgengine.pipeline.negative_kernels import HAS_TRITON
from tgengine.pipeline.negatives import HistoricalNegPool


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not HAS_TRITON,
    reason="CUDA and Triton are required",
)


def _require_triton_update(monkeypatch):
    def unexpected_fallback(*args):
        pytest.fail("CUDA reservoir update fell back to PyTorch")

    monkeypatch.setattr(HistoricalNegPool, "_update_torch", unexpected_fallback)


@pytest.mark.parametrize("capacity", [1, 19, 259])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_reservoir_update_matches_torch_across_batches(monkeypatch, capacity, dtype):
    device = torch.device("cuda", torch.cuda.current_device())
    reference = HistoricalNegPool(64, capacity, device)
    update_reference = reference._update_torch
    candidate = HistoricalNegPool(64, capacity, device)
    _require_triton_update(monkeypatch)

    interleaved = torch.tensor([17, 7, 7, 3, 7, 17, 7], device=device, dtype=dtype)
    strided_sources = interleaved.repeat(99).repeat_interleave(2)[::2]
    sources = (
        interleaved[:1],
        strided_sources,
        interleaved[:0],
        torch.full((513,), 7, device=device, dtype=dtype),
        torch.arange(1, 59, device=device, dtype=dtype),
    )
    with torch.random.fork_rng(devices=[device]):
        torch.cuda.manual_seed(24)
        for batch, src in enumerate(sources):
            destinations = torch.arange(src.numel() * 2, device=device, dtype=dtype)
            dst = (destinations // 4 + batch)[::2]
            before = torch.cuda.get_rng_state(device)
            update_reference(src, dst)
            expected_rng_state = torch.cuda.get_rng_state(device)
            torch.cuda.set_rng_state(before, device)
            candidate.update(src, dst)
            assert torch.equal(torch.cuda.get_rng_state(device), expected_rng_state)
            assert torch.equal(candidate._pool, reference._pool)
            assert torch.equal(candidate._count, reference._count)


def test_reservoir_rejected_edges_leave_slots_untouched(monkeypatch):
    candidate = HistoricalNegPool(5, 3, "cuda")
    _require_triton_update(monkeypatch)
    device = candidate._pool.device
    src = torch.tensor([3, 1, 3, 3], device=device)
    dst = torch.tensor([4, 2, 1, 0], device=device)
    candidate._pool.copy_(torch.arange(15, device=device).view(5, 3))
    candidate._count[3] = 1 << 28
    previous_pool = candidate._pool.clone()

    def fixed_draws(size, *, device):
        return torch.full((size,), 0.5, device=device)

    monkeypatch.setattr(torch, "rand", fixed_draws)
    candidate.update(src, dst)

    previous_pool[1, 0] = 2
    assert torch.equal(candidate._pool, previous_pool)
    assert candidate._count.tolist() == [0, 1, 0, (1 << 28) + 3, 0]


def test_reservoir_uses_reciprocal_then_multiplies_for_acceptance(monkeypatch):
    candidate = HistoricalNegPool(5, 3, "cuda")
    _require_triton_update(monkeypatch)
    device = candidate._pool.device
    candidate._pool[3] = torch.tensor([1, 2, 3], device=device)
    candidate._count[3] = 6

    def threshold_draw(size, *, device):
        return torch.full((size,), 3 / 7, dtype=torch.float32, device=device)

    def fixed_slot(low, high, size, *, device):
        return torch.full(size, 1, dtype=torch.int64, device=device)

    monkeypatch.setattr(torch, "rand", threshold_draw)
    monkeypatch.setattr(torch, "randint", fixed_slot)
    candidate.update(torch.tensor([3], device=device), torch.tensor([4], device=device))

    assert candidate._pool[3].tolist() == [1, 4, 3]
    assert candidate._count[3].item() == 7


def test_reservoir_update_reads_logical_destination_values():
    pool = HistoricalNegPool(4, 2, "cuda")
    src = torch.tensor([0, 1], device="cuda")
    dst = torch._neg_view(torch.tensor([-2, -3], device="cuda"))
    pool.update(src, dst)
    assert pool._pool[:2, 0].tolist() == [2, 3]
