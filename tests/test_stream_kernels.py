import pytest
import torch

from tgengine.core.kernels import HAS_TRITON
from tgengine.core.temporal_graph import TemporalGraph


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not HAS_TRITON, reason="requires CUDA and Triton",
)


def _equal_neighbors(actual, expected):
    for field in ("neighbor_ids", "timestamps", "edge_feats", "mask"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)


@pytest.mark.parametrize("width", (0, 5))
@pytest.mark.parametrize("capacity", (1, 3, 64))
def test_streaming_matches_eager_on_worker_stream(width, capacity):
    fast = TemporalGraph(7, width, overflow_size=capacity)
    eager = TemporalGraph(7, width, overflow_size=capacity, use_triton=False)
    worker = torch.cuda.Stream()
    with torch.cuda.stream(worker):
        def batch(src, dst, times, first=0):
            features = torch.arange(first, first + len(src), device="cuda", dtype=torch.float32)
            return (
                torch.tensor(src, device="cuda", dtype=torch.int32),
                torch.tensor(dst, device="cuda", dtype=torch.int32),
                torch.tensor(times, device="cuda", dtype=torch.float64),
                features[:, None].expand(-1, width),
            )

        base = batch([0, 1, 0, 2, 3], [1, 0, 2, 3, 3], [4, 4, 1, -4, 4], 10)
        updates = [
            batch([0, 1, 0, 0, 0, 3, 5], [2, 0, 0, 4, 5, 5, 3], [4, 2, 4, -1, 4, 0, 1], 20),
            batch([0, 2, 0, 4, 0, 2, 2], [4, 0, 5, 0, 2, 3, 5], [4, 4, -2, 3, 2, 0, 8], 30),
            (*batch([0, 1, 3], [1, 0, 3], [4, 4, 4])[:3], None),
        ]
        nodes = torch.tensor([0, -1, 1, 0, 6, 2, 3, 4, 5], device="cuda")
        cutoffs = torch.tensor([4, 9, 9, 9, 9, 0, 8, 2, 8], dtype=torch.float64, device="cuda")
        for graph in (fast, eager):
            graph.advance(*base)
            graph.freeze_csr()
        for update in updates:
            fast.advance(*update)
            eager.advance(*update)
            actual_state, expected_state = fast.snapshot(), eager.snapshot()
            for field in ("overflow_ids", "overflow_times", "overflow_feats", "overflow_write_pos"):
                torch.testing.assert_close(getattr(actual_state, field), getattr(expected_state, field), rtol=0, atol=0)
            for k in (0, 1, 7):
                for project_features in (False, True):
                    actual = fast.recent(nodes, cutoffs, k, include_edge_feat=project_features)
                    expected = eager.recent(nodes, cutoffs, k, include_edge_feat=project_features)
                    _equal_neighbors(actual, expected)


def test_streaming_gathers_gradients_from_csr_and_ring():
    outputs = []
    grads = []
    for fast in (True, False):
        graph = TemporalGraph(5, 2, overflow_size=3, use_triton=fast)
        src = torch.tensor([0, 0, 0, 0], device="cuda")
        dst = torch.tensor([1, 2, 3, 4], device="cuda")
        times = torch.tensor([0, 1, -1, 1], dtype=torch.float64, device="cuda")
        features = torch.arange(8, device="cuda", dtype=torch.float32).reshape(4, 2).requires_grad_()
        graph.advance(src[:2], dst[:2], times[:2], features[:2])
        graph.freeze_csr()
        graph.advance(src[2:], dst[2:], times[2:], features[2:])

        result = graph.recent(src, times.new_full(src.shape, 2), 3)
        weights = torch.arange(result.edge_feats.numel(), device="cuda").view_as(result.edge_feats)
        (result.edge_feats * weights).sum().backward()
        outputs.append(result)
        grads.append(features.grad)
    _equal_neighbors(*outputs)
    torch.testing.assert_close(*grads, rtol=0, atol=0)


def test_streaming_empty_csr_and_infinite_timestamp():
    for fast in (True, False):
        graph = TemporalGraph(3, edge_feat_dim=1, overflow_size=3, use_triton=fast)
        graph.freeze_csr()
        src = torch.tensor([0, 0], device="cuda")
        dst = torch.tensor([1, 2], device="cuda")
        times = torch.tensor([-float("inf"), float("inf")], device="cuda")
        graph.advance(src, dst, times, torch.tensor([[6.0], [7.0]], device="cuda"))
        result = graph.recent(src, times, 4)
        assert result.neighbor_ids.tolist() == [[-1, -1, -1, -1], [-1, -1, -1, 1]]
        assert result.edge_feats.squeeze(-1).tolist() == [[0, 0, 0, 0], [0, 0, 0, 6]]
