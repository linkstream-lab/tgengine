import pytest
import torch

from tgengine.core import kernels, row_materialization
from tgengine.core.dataset import TemporalDataset
from tgengine.core.gather_spec import GatherSpec, NeighborSpec
from tgengine.core.indexed_history import IndexedHistory
from tgengine.pipeline import DataPipeline


TRITON = pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.HAS_TRITON, reason="Triton CUDA unavailable",
)
CUDA = pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
)


def _graph(device, *, scale=None, width=137, raw_width=67, placement="device"):
    dtype = torch.float32 if scale is None else torch.int8
    features = (torch.arange(6 * raw_width).reshape(6, raw_width) % 256 - 128).to(dtype)
    dataset = TemporalDataset(
        torch.tensor([0, 1, 0, 0, 3, 0]),
        torch.tensor([1, 0, 0, 2, 0, 1]),
        torch.tensor([0.75, 1.25, 1.25, 1.5, 2., 2.], dtype=torch.float64),
        features, None, 6, 6, 4, 5, edge_feature_scale=scale,
    )
    _, graph, _ = IndexedHistory.from_dataset(dataset, 3, width, device, edge_feature_device=placement)
    return graph


def _strided(tensor):
    storage = tensor.new_empty(tuple(2 * size for size in tensor.shape))
    result = storage[(slice(None, None, 2),) * tensor.ndim]
    result.copy_(tensor)
    return result


def _assert_neighbors(actual, expected):
    for field in ("neighbor_ids", "timestamps", "edge_feats", "mask"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field), atol=0, rtol=0)


def _unexpected_reference(*args):
    pytest.fail("Triton-compatible query reached reference materialization")


@TRITON
@pytest.mark.parametrize("scale", [None, 1., 0.0031, float.fromhex("0x1p-149")])
@pytest.mark.parametrize("row_dtype", [torch.int32, torch.int64])
def test_fused_rows_match_reference_with_strides_and_wide_padding(monkeypatch, scale, row_dtype):
    graph = _graph("cuda", scale=scale, width=259, raw_width=257)
    graph.table = tuple(map(_strided, graph.table))
    nodes = _strided(torch.tensor([0, 1, 4, -1], device="cuda", dtype=torch.int32))
    rows = _strided(torch.tensor(
        [[-2, 2, 1, 2, 3], [-9, -1, -1, 0, 1], [-1, -1, -1, -1, 5], [-1] * 5],
        device="cuda", dtype=row_dtype,
    ))
    for queries, selected in ((nodes, rows), (nodes, rows[:, :0]), (nodes[:0], rows[:0])):
        with monkeypatch.context() as patch:
            patch.setattr(row_materialization, "try_materialize", lambda *args: None)
            expected = graph.neighbors_from_rows(queries, selected)
        with monkeypatch.context() as patch:
            patch.setattr(graph, "_neighbors_from_rows", _unexpected_reference)
            actual = graph.neighbors_from_rows(queries, selected)
        _assert_neighbors(actual, expected)


@TRITON
@pytest.mark.parametrize("placement,raw_width,include_edge_feat", [("cpu", 67, False), ("device", 0, True)])
def test_fused_topology_only_uses_empty_feature_output(monkeypatch, placement, raw_width, include_edge_feat):
    graph = _graph("cuda", scale=0.0031, width=raw_width, raw_width=raw_width, placement=placement)
    nodes = torch.tensor([0, -1], device="cuda")
    rows = torch.tensor([[-1, 1], [-1, -1]], device="cuda")
    with monkeypatch.context() as patch:
        patch.setattr(row_materialization, "try_materialize", lambda *args: None)
        expected = graph.neighbors_from_rows(nodes, rows, include_edge_feat=include_edge_feat)
    monkeypatch.setattr(graph, "_neighbors_from_rows", _unexpected_reference)
    _assert_neighbors(graph.neighbors_from_rows(nodes, rows, include_edge_feat=include_edge_feat), expected)
    assert expected.edge_feats.shape == (2, 2, 0)
    assert expected.edge_feats.dtype == torch.float32


@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize("gradient_field", [2, 3])
def test_rows_preserve_timestamp_and_feature_gradients(device, gradient_field):
    graph = _graph(device, width=7, raw_width=2)
    graph.table[gradient_field].requires_grad_()
    nodes = torch.tensor([0, 1], device=device)
    rows = torch.tensor([[-1, 1, 1], [2, -1, 3]], device=device)
    result = graph.neighbors_from_rows(nodes, rows)
    (result.timestamps.sum() + result.edge_feats.sum()).backward()
    grad = graph.table[gradient_field].grad
    expected = torch.tensor([0, 2, 1, 1, 0, 0], device=device, dtype=grad.dtype)
    if gradient_field == 3:
        expected = expected[:, None].expand_as(grad)
    torch.testing.assert_close(grad, expected)


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_rows_preserve_forward_mode_tangents(device):
    graph = _graph(device, width=7, raw_width=2)
    nodes = torch.tensor([0, 1], device=device)
    rows = torch.tensor([[-1, 1, 1], [2, -1, 3]], device=device)
    src, dst, times, features = graph.table
    forward_ad = torch.autograd.forward_ad
    with forward_ad.dual_level():
        graph.table = (
            src, dst, forward_ad.make_dual(times, torch.ones_like(times)),
            forward_ad.make_dual(features, torch.ones_like(features)),
        )
        result = graph.neighbors_from_rows(nodes, rows)
        time_tangent = forward_ad.unpack_dual(result.timestamps).tangent
        feature_tangent = forward_ad.unpack_dual(result.edge_feats).tangent
        expected = (rows >= 0).to(times.dtype)
        torch.testing.assert_close(time_tangent, expected)
        expected_features = torch.zeros_like(result.edge_feats)
        expected_features[..., :2] = expected.unsqueeze(-1)
        torch.testing.assert_close(feature_tangent, expected_features)


@TRITON
def test_pipeline_window_materialization_replays(monkeypatch):
    graph = _graph("cuda", scale=0.0031)
    pipeline = DataPipeline(GatherSpec(neighbors=NeighborSpec(k=5, window=2.)), graph)
    nodes = torch.tensor([0, 1, -1], device="cuda")
    times = torch.tensor([2., 2.25, 3.], device="cuda")
    with monkeypatch.context() as patch:
        patch.setattr(row_materialization, "try_materialize", lambda *args: None)
        expected = pipeline.query_neighbors(nodes, times)
    monkeypatch.setattr(graph, "_neighbors_from_rows", _unexpected_reference)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        pipeline.query_neighbors(nodes, times)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=stream):
        actual = pipeline.query_neighbors(nodes, times)
    capture.replay()
    _assert_neighbors(actual, expected)
