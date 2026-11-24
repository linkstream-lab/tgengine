import pytest
import torch

from tgengine.core import indexed_history, kernels
from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import IndexedHistory


def _dataset(encoded=False):
    features = torch.arange(-6, 6, dtype=torch.int8 if encoded else torch.float32).reshape(3, 4)[:, ::2]
    ds = TemporalDataset(torch.zeros(3, dtype=torch.long), torch.ones(3, dtype=torch.long),
                         torch.arange(1, 4, dtype=torch.float64), features, None, 3, 3, 2, 3)
    ds.edge_feature_scale = 0.125 if encoded else None
    return ds


def _graph(ds, budget=0, device="cuda", **kwargs):
    return IndexedHistory.from_dataset(
        ds, 2, 5, device, edge_feature_device="cpu", host_feature_transfer="unique",
        host_feature_cache_bytes=budget, **kwargs,
    )


def _assert_recent(a, b):
    for field in ("neighbor_ids", "timestamps", "edge_feats", "mask"):
        torch.testing.assert_close(getattr(a, field), getattr(b, field), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("triton", [False, True])
def test_partial_history_cache_shares_rows_and_transfers_only_misses(monkeypatch, encoded, triton):
    if triton and not kernels.HAS_TRITON:
        pytest.skip("Triton unavailable")
    monkeypatch.setattr(kernels, "HAS_TRITON", triton)
    ds = _dataset(encoded)
    row_bytes = ds.edge_feat.size(1) * ds.edge_feat.element_size()
    train, full, batches = _graph(ds, 2 * row_bytes + 1)
    ref_train, ref_full, ref_batches = _graph(ds)
    assert train.host_feature_cache_bytes == full.host_feature_cache_bytes == 2 * row_bytes
    for split, ref_split in zip(batches, ref_batches, strict=True):
        for batch, ref_batch in zip(split, ref_split, strict=True):
            torch.testing.assert_close(batch.edge_feat, ref_batch.edge_feat)

    nodes = torch.tensor([0, 1, 2, -1], device="cuda")
    first = torch.full((4,), 2., device="cuda", dtype=torch.float64)
    all_events = torch.full_like(first, 4.)
    queries = [(train, ref_train, first), (full, ref_full, first), (full, ref_full, all_events),
               (full, ref_full, all_events), (full, ref_full, first)]
    expected = [ref.recent(nodes, times, 5) for _, ref, times in queries]
    reads = []
    transfer = indexed_history._transfer_feature_rows

    def track(features, rows, device):
        reads.append(rows.tolist())
        return transfer(features, rows, device)

    monkeypatch.setattr(indexed_history, "_transfer_feature_rows", track)
    for (graph, _, times), ref in zip(queries, expected, strict=True):
        _assert_recent(graph.recent(nodes, times, 5), ref)
    assert reads == [[0], [0]]
    assert train.host_feature_cache_refill_bytes == 4 * row_bytes
    assert train.host_feature_cache_stats == full.host_feature_cache_stats == (7, 2)

    full.recent(nodes, first, 5, include_edge_feat=False)
    full.recent(nodes, torch.zeros_like(first), 5)
    full.recent(nodes, first, 0)
    full.recent(nodes[:0], first[:0], 5)
    assert full.host_feature_cache_stats == (7, 2)

    train.configure_host_feature_cache(0)
    assert full.host_feature_cache_bytes == 0
    assert full.host_feature_cache_stats == (0, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_partial_history_cache_handles_streams_and_feature_changes():
    ds = _dataset()
    train, full, _ = _graph(ds, 8)
    _, ref, _ = _graph(ds)
    nodes = torch.tensor([0, 1], device="cuda")
    early = torch.full((2,), 2., device="cuda", dtype=torch.float64)
    late = torch.full_like(early, 4.)
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    first.wait_stream(torch.cuda.current_stream())
    second.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(first):
        cold = train.recent(nodes, early, 3)
    with torch.cuda.stream(second):
        warm = full.recent(nodes, early, 3)
        evict = full.recent(nodes, late, 3)
    with torch.cuda.stream(first):
        refill = full.recent(nodes, early, 3)
    torch.cuda.current_stream().wait_stream(first)
    torch.cuda.current_stream().wait_stream(second)
    for actual, times in [(cold, early), (warm, early), (evict, late), (refill, early)]:
        _assert_recent(actual, ref.recent(nodes, times, 3))

    ds.edge_feat[0].add_(10)
    _assert_recent(full.recent(nodes, early, 3), ref.recent(nodes, early, 3))
    ds.edge_feat.requires_grad_()
    full.recent(nodes, early, 3).edge_feats.sum().backward()
    expected = torch.zeros_like(ds.edge_feat)
    expected[0] = 2
    torch.testing.assert_close(ds.edge_feat.grad, expected)
    assert full.host_feature_cache_stats == (5, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_partial_history_cache_uses_inductive_event_rows():
    ds = _dataset()
    ds.inductive_edges = {
        "src": torch.tensor([2]),
        "dst": torch.tensor([0]),
        "time": torch.tensor([1.5], dtype=ds.time.dtype),
        "edge_feat": torch.tensor([[25., -25.]]),
    }
    train, full, _ = _graph(ds, 16)
    ref_train, ref_full, _ = _graph(ds)
    nodes = torch.tensor([0, 2], device="cuda")
    times = torch.full((2,), 2., device="cuda", dtype=ds.time.dtype)
    for graph, ref in [(train, ref_train), (full, ref_full), (full, ref_full)]:
        _assert_recent(graph.recent(nodes, times, 3), ref.recent(nodes, times, 3))
    assert full.host_feature_cache_stats == (3, 2)


def test_partial_history_cache_budget_validation_and_cpu_fallback():
    ds = _dataset()
    _, graph, _ = _graph(ds, 16, device="cpu")
    assert graph.host_feature_cache_bytes == 0
    assert graph.host_feature_cache_stats == (0, 0)
    for budget in (-1, True, 1.5):
        with pytest.raises(ValueError, match="host_feature_cache_bytes"):
            _graph(ds, budget, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_partial_history_cache_respects_training_reserve_and_handles_allocation_failure(monkeypatch):
    _, graph, _ = _graph(_dataset())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (20, 20))
    graph.configure_host_feature_cache(96, training_reserve_bytes=11)
    assert graph.host_feature_cache_bytes == 8
    graph.configure_host_feature_cache(96, training_reserve_bytes=13)
    assert graph.host_feature_cache_bytes == 0

    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("test allocation failure")

    monkeypatch.setattr(torch, "empty", fail)
    graph.configure_host_feature_cache(96)
    assert graph.host_feature_cache_bytes == 0
