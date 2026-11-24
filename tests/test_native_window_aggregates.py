import pytest
import torch

from tgengine.core import kernels
from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import IndexedHistory
from tgengine.core.time_windows import _aggregate_reference


@pytest.fixture
def native_graphs(request):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    kernels._ensure_cuda_ext()
    if not hasattr(kernels._cuda_ext, "indexed_window_aggregates"):
        if request.config.getoption("--require-gpu-kernels"):
            pytest.fail("tgengine_cuda lacks the native indexed window aggregation binding")
        pytest.skip("native CUDA window aggregation unavailable")

    src = torch.tensor([0, 1, 0, 0, 3, 0], dtype=torch.int32).repeat(19)
    dst = torch.tensor([1, 0, 0, 2, 0, 1], dtype=torch.int32).repeat(19)
    times = torch.arange(src.numel(), dtype=torch.float64).div_(2).floor_()
    dataset = TemporalDataset(src, dst, times, None, None, 6, src.numel(), 88, 100)
    train, full, _ = IndexedHistory.from_dataset(dataset, 5, 0, "cuda")
    return train, full


@pytest.mark.parametrize("with_partners", [False, True])
@pytest.mark.parametrize("wide_offsets", [False, True])
def test_native_indexed_windows_match_reference(native_graphs, with_partners, wide_offsets):
    nodes = torch.tensor([0, 4, 0, 3, 0, 6, -1], dtype=torch.int32, device="cuda")
    times = torch.tensor([0., 10., 80., 80., 45., 80., 80.], dtype=torch.float64, device="cuda")
    partners = torch.tensor([0, 0, 1, 0, -1, 0, 0], device="cuda") if with_partners else None
    widths = (1., 0., 22., 80., 1., 0.9999999999, 100., 2.)
    for graph in native_graphs:
        if wide_offsets:
            graph._offsets = graph._offsets.long()
            graph.rows = graph.rows.long()
            if graph.counts is not None:
                graph.counts = graph.counts.long()
            src, dst, timestamps, features = graph.table
            graph.table = src.long(), dst, timestamps.float(), features
        expected = _aggregate_reference(graph, nodes, times, widths, partners)
        counts, age, partner_counts = kernels.indexed_window_aggregates(graph, nodes, times, widths, partners)
        torch.testing.assert_close(counts, expected.counts, rtol=0, atol=0)
        torch.testing.assert_close(age, expected.latest_age, rtol=0, atol=0)
        torch.testing.assert_close(partner_counts, expected.partner_counts, rtol=0, atol=0)


def test_native_indexed_windows_capture_on_current_stream(native_graphs):
    _, graph = native_graphs
    nodes = torch.tensor([0, 3], device="cuda")
    times = torch.tensor([2., 3.], dtype=torch.float64, device="cuda")
    partners = torch.tensor([1, 0], device="cuda")
    widths = (2., 9.)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        kernels.indexed_window_aggregates(graph, nodes, times, widths, partners)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=stream):
        counts, age, partner_counts = kernels.indexed_window_aggregates(graph, nodes, times, widths, partners)

    times.add_(10)
    capture.replay()
    expected = _aggregate_reference(graph, nodes, times, widths, partners)
    torch.testing.assert_close(counts, expected.counts, rtol=0, atol=0)
    torch.testing.assert_close(age, expected.latest_age, rtol=0, atol=0)
    torch.testing.assert_close(partner_counts, expected.partner_counts, rtol=0, atol=0)
