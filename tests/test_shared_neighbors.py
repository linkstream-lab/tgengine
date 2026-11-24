import pytest
import torch

from tgengine.core.kernels import HAS_TRITON
from tgengine.core.shared_neighbors import count_shared_neighbors
from tgengine.core.temporal_graph import TemporalGraph
from tgengine.pipeline import DataPipeline


CUDA = pytest.param(
    "cuda",
    marks=pytest.mark.skipif(not torch.cuda.is_available() or not HAS_TRITON,
                             reason="requires CUDA and Triton"),
)


@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(("left_width", "right_width"), [
    (128, 128), (256, 256), (512, 512), (1024, 1024), (769, 513), (127, 1023),
])
def test_shared_neighbors_preserves_left_multiplicity_and_right_existence(
    device, dtype, left_width, right_width,
):
    extreme = torch.iinfo(dtype)
    generator = torch.Generator().manual_seed(104)
    left = torch.randint(-10, 10, (left_width, 8), dtype=dtype, generator=generator).to(device).T
    right = torch.randint(-10, 10, (right_width, 8), dtype=dtype, generator=generator).to(device).T
    left_mask = (torch.rand((left_width, 8), generator=generator) < 0.7).to(device).T
    right_mask = (torch.rand((right_width, 8), generator=generator) < 0.4).to(device).T
    left[:4, :5] = torch.tensor(
        [[0, 0, extreme.min, extreme.max, 0], [extreme.max, -1, -1, 0, 0],
         [0, 0, 0, 0, 0], [-1, extreme.max, 0, 0, 0]],
        dtype=dtype, device=device,
    )
    left_mask[:4, :] = False
    left_mask[:4, :4] = True
    right[:3, :5] = torch.tensor(
        [[extreme.max, 0, 0, extreme.min, extreme.min], [extreme.max, 0, -1, -1, 0],
         [0, 0, 0, 0, 0]],
        dtype=dtype, device=device,
    )
    right_mask[:3, :] = False
    right_mask[0, [0, 1, 2, 4]] = True
    right_mask[1, [2, 3]] = True
    right[3, :] = -1
    right_mask[3, :] = True

    expected = count_shared_neighbors(left, right, left_mask, right_mask, use_triton=False)
    actual = DataPipeline._count_shared(left, right, left_mask, right_mask)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual[:4], torch.tensor([4., 2., 0., 1.], device=device))


@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize(("left_width", "right_width", "expected"), [
    (1, 1, 1), (1025, 3, 1025), (0, 1, 0), (1, 0, 0),
])
def test_shared_neighbors_width_boundaries(device, left_width, right_width, expected):
    left = torch.zeros((2, left_width), dtype=torch.int32, device=device)
    right = torch.zeros((2, right_width), dtype=torch.int32, device=device)
    left_mask = torch.ones_like(left, dtype=torch.bool)
    right_mask = torch.ones_like(right, dtype=torch.bool)
    right_mask[1] = False
    actual = count_shared_neighbors(left, right, left_mask, right_mask)
    torch.testing.assert_close(actual, torch.tensor([expected, 0], dtype=torch.float32, device=device))


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_shared_neighbors_reads_logical_ids_from_negative_views(device):
    ids = torch.tensor([[-1, 2], [1, 1]], dtype=torch.int32, device=device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    actual = count_shared_neighbors(ids, torch._neg_view(ids), mask, mask)
    torch.testing.assert_close(actual, torch.zeros(2, dtype=torch.float32, device=device))


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_co_neighbors_with_overflow_counts_history_entries(device):
    def edges(src, dst, times):
        return (torch.tensor(src, device=device), torch.tensor(dst, device=device),
                torch.tensor(times, dtype=torch.float64, device=device))

    graph = TemporalGraph(4, edge_feat_dim=0, overflow_size=8, device=device)
    graph.advance(*edges([1, 2], [0, 0], [1, 1]))
    graph.freeze_csr()
    graph.advance(*edges([1, 2, 2, 1], [0, 0, 0, 3], [2, 2, 3, 4]))

    src, dst, times = edges([1, 2, 1], [2, 1, 2], [5, 5, 2])
    actual = graph.co_neighbors(src, dst, times, k=128)
    torch.testing.assert_close(actual, torch.tensor([2., 3., 1.], device=device))
