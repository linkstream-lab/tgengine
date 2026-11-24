from collections import Counter

import numpy as np
import pytest
import torch

from tgengine.core import kernels
from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import IndexedHistory
from tgengine.core.time_windows import _aggregate_reference, _sample_reference


CUDA = pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
)
TRITON = pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.HAS_TRITON, reason="Triton CUDA unavailable",
)


def _graphs(device, *, topology_only=False):
    ds = TemporalDataset(
        torch.tensor([0, 1, 0, 0, 3, 0]),
        torch.tensor([1, 0, 0, 2, 0, 1]),
        torch.tensor([0.75, 1.25, 1.25, 1.5, 2., 2.], dtype=torch.float64),
        None if topology_only else torch.arange(12).reshape(6, 2).float(),
        None, np.int64(6), 6, 4, 5,
    )
    ds.inductive_edges = {
        "src": torch.tensor([0, 4]), "dst": torch.tensor([4, 0]),
        "time": torch.tensor([1., 2.], dtype=torch.float64), "edge_feat": None,
    }
    return IndexedHistory.from_dataset(ds, 3, ds.edge_feat_dim, device, edge_feature_device="cpu")


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_aggregate_window_boundaries_and_train_isolation(device):
    train, full, _ = _graphs(device)
    nodes = torch.tensor([0, 1, 0, 5, -1, 6], device=device)
    times = torch.tensor([2., 1.25, 2.25, 3., 3., 3.], device=device)
    partners = torch.tensor([0, 0, 4, 0, 0, 0], device=device)
    widths = (0.75, 0.5, 1.25, 0., 0.75)
    for graph, full_view in ((train, False), (full, True)):
        result = graph.window_aggregates(nodes, times, widths, partners=partners)
        expected_counts = [
            [4, 1, 5 + full_view, 0, 4],
            [1, 1, 1, 0, 1],
            [1 + 3 * full_view, 3 * full_view, 4 + 4 * full_view, 0, 1 + 3 * full_view],
            [0] * 5, [0] * 5, [0] * 5,
        ]
        expected_age = [
            [0.5, 0.5, 0.5, 0., 0.5],
            [0.5, 0.5, 0.5, 0., 0.5],
            [0.25 if full_view else 0.75, 0.25 if full_view else 0.,
             0.25 if full_view else 0.75, 0., 0.25 if full_view else 0.75],
            [0.] * 5, [0.] * 5, [0.] * 5,
        ]
        expected_partners = [
            [2, 0, 2, 0, 2],
            [1, 1, 1, 0, 1],
            [full_view, full_view, 2 * full_view, 0, full_view],
            [0] * 5, [0] * 5, [0] * 5,
        ]
        assert result.counts.tolist() == expected_counts
        assert result.latest_age.tolist() == expected_age
        assert result.partner_counts.tolist() == expected_partners
        assert graph.window_aggregates(nodes, times, widths).partner_counts is None


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_recent_window_rows_align_with_host_features_and_topology_only(device):
    nodes = torch.tensor([0, 0, 4, -1], device=device)
    times = torch.tensor([2., 1.25, 3., 3.], device=device)
    _, full, _ = _graphs(device)
    rows = full.sample_window(nodes, times, 1., 5)
    assert rows.tolist() == [[6, 2, 1, 2, 3], [-1, -1, -1, 0, 6],
                             [-1, -1, -1, -1, 7], [-1] * 5]
    neighbors = full.neighbors_from_rows(nodes, rows)
    assert neighbors.neighbor_ids.tolist() == [[4, 0, 1, 0, 2], [-1, -1, -1, 1, 4],
                                               [-1, -1, -1, -1, 0], [-1] * 5]
    assert neighbors.timestamps[0].tolist() == [1., 1.25, 1.25, 1.25, 1.5]
    assert neighbors.edge_feats[0].tolist() == [[0., 0.], [4., 5.], [2., 3.], [4., 5.], [6., 7.]]
    assert torch.equal(neighbors.mask, rows >= 0)
    assert full.neighbors_from_rows(nodes, rows, include_edge_feat=False).edge_feats.shape == (4, 5, 0)
    _, topology, batches = _graphs(device, topology_only=True)
    assert topology.table[3].shape == (8, 0)
    assert batches[0][0].edge_feat.shape == (3, 0)
    assert torch.equal(topology.sample_window(nodes, times, 1., 5), rows)
    assert topology.neighbors_from_rows(nodes, rows).edge_feats.shape == (4, 5, 0)


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_partner_scan_and_recent_output_cross_tile_boundaries(device):
    events = torch.arange(97)
    ds = TemporalDataset(torch.zeros_like(events), events % 3 + 1, events.double(),
                         None, None, 4, 97, 90, 94)
    _, graph, _ = IndexedHistory.from_dataset(ds, 8, 0, device)
    nodes = torch.tensor([0], device=device)
    times = torch.tensor([96.], device=device)
    partners = torch.tensor([2], device=device)
    result = graph.window_aggregates(nodes, times, (97., 36.5, 32., 1.), partners=partners)
    assert result.counts.tolist() == [[96, 36, 32, 1]]
    assert result.partner_counts.tolist() == [[32, 12, 11, 0]]
    assert result.latest_age.tolist() == [[1.] * 4]
    rows = graph.sample_window(nodes, times, 97., 270)
    assert rows[0].tolist() == [-1] * 174 + list(range(96))


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_uniform_samples_distinct_incidences_and_reproduces_generator(device):
    _, full, _ = _graphs(device)
    nodes = torch.full((3000,), 0, dtype=torch.long, device=device)
    times = torch.full_like(nodes, 2., dtype=torch.float64)
    # One self-loop appears as two entries in this five-incidence window.
    def draw(seed, k):
        return full.sample_window(
            nodes, times, 1., k, strategy="uniform",
            generator=torch.Generator(device=device).manual_seed(seed),
        )

    result = draw(13, 2)
    assert torch.equal(result, draw(13, 2))
    assert not torch.equal(result, draw(45, 2))
    frequencies = Counter(map(tuple, result.tolist()))
    assert sum(frequencies.values()) == 3000
    expected = Counter(map(tuple, (
        (a, b) for i, a in enumerate((6, 2, 1, 2, 3)) for b in (6, 2, 1, 2, 3)[i + 1:]
    )))
    assert frequencies.keys() == expected.keys()
    for pair, multiplicity in expected.items():
        assert frequencies[pair] == pytest.approx(300 * multiplicity, rel=0.3)
    assert draw(13, 7)[0].tolist() == [-1, -1, 6, 2, 1, 2, 3]


@TRITON
def test_triton_uses_device_backend_and_matches_reference(monkeypatch):
    monkeypatch.setattr(kernels, "indexed_window_aggregates", lambda *args: None)
    _, graph, _ = _graphs("cuda")
    storage = torch.tensor([0, 42, 0, 42, 4, 42, -1, 42], device="cuda")
    nodes = storage[::2]
    times = torch.tensor([2., 2.25, 3., 4.], device="cuda", dtype=torch.float64)
    partners = torch.tensor([1, 4, 0, -1], device="cuda")
    widths = (0.4999999999, 1., 0., 0.75, 1e9) * 13
    expected = _aggregate_reference(graph, nodes, times, widths, partners)
    recent = _sample_reference(graph, nodes, times, widths[0], 5, "recent", None)

    def unexpected(*args):
        pytest.fail("reference path called on Triton-compatible CUDA inputs")

    monkeypatch.setattr("tgengine.core.time_windows._aggregate_reference", unexpected)
    monkeypatch.setattr("tgengine.core.time_windows._sample_reference", unexpected)
    actual = graph.window_aggregates(nodes, times, widths, partners=partners)
    for field in ("counts", "latest_age", "partner_counts"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
    assert torch.equal(graph.sample_window(nodes, times, widths[0], 5), recent)


def test_empty_queries_and_width_validation():
    _, graph, _ = _graphs("cpu")
    nodes, times = torch.tensor([0]), torch.tensor([2.])
    assert graph.window_aggregates(nodes, times, ()).counts.shape == (1, 0)
    assert graph.window_aggregates(nodes[:0], times[:0], (1.,)).latest_age.shape == (0, 1)
    assert graph.sample_window(nodes, times, 1., 0).shape == (1, 0)
    assert graph.sample_window(nodes, times, 0., 2).tolist() == [[-1, -1]]
    for width in (True, float("nan"), float("inf"), -1):
        with pytest.raises(ValueError, match="window widths"):
            graph.window_aggregates(nodes, times, (width,))
        with pytest.raises(ValueError, match="window widths"):
            graph.sample_window(nodes, times, width, 5)


@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_pipeline_window_features_follow_each_positive_and_negative_pair(device):
    from tgengine import DataPipeline, RawBatch, TemporalFeatureMLP

    _, graph, _ = _graphs(device, topology_only=True)
    model = TemporalFeatureMLP(time_windows=(1., 3.)).to(device)
    ids = torch.tensor([0, 1], device=device)
    raw = RawBatch(ids, ids.flip(0), torch.tensor([2., 3.], device=device),
                   neg=torch.tensor([[4, 1], [3, 0]], device=device), neg_src=ids.flip(0))
    prepared = DataPipeline(model.gather_spec, graph).prepare(raw)
    assert prepared.src_neighbors is None
    left = torch.cat((raw.src, raw.neg_src.repeat_interleave(2)))
    right = torch.cat((raw.dst, raw.neg.flatten()))
    times = torch.cat((raw.time, raw.time.repeat_interleave(2)))
    for endpoint, (node, partner) in enumerate(((left, right), (right, left))):
        stats = _aggregate_reference(graph, node, times, (1., 3.), partner)
        expected = torch.stack((stats.counts, stats.latest_age, stats.partner_counts), -1).float()
        torch.testing.assert_close(prepared.pair_window_features[:, endpoint], expected)
    output = model(prepared)
    assert output.neg_score.shape == raw.neg.shape
    output.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@TRITON
def test_uniform_replay_draws_new_samples_within_each_window():
    _, graph, _ = _graphs("cuda")
    nodes = torch.zeros(100, device="cuda", dtype=torch.int64)
    times = torch.full((100,), 2., device="cuda", dtype=torch.float64)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.sample_window(nodes, times, 1., 2, strategy="uniform")
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=stream):
        rows = graph.sample_window(nodes, times, 1., 2, strategy="uniform")
    capture.replay()
    first = rows.clone()
    capture.replay()
    assert not torch.equal(first, rows)
    for selected in (first, rows):
        sampled_times = graph.table[2][selected]
        assert ((selected >= 0) & (sampled_times >= 1.) & (sampled_times < 2.)).all()
