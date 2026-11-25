import mmap

import numpy as np
import pytest
import torch

from tgengine.core.dataset import TemporalDataset
from tgengine.core.storage.host_history import HostIndexedHistory
from tgengine.core.storage.indexed_history import IndexedHistory
from tgengine.core.storage.persistent_index import PersistentIndex, write_index


def dataset():
    times = (torch.arange(800, dtype=torch.float64) // 3) * 0.25
    src = torch.arange(800) % 7
    dst = torch.zeros_like(src)
    feat = torch.arange(1600, dtype=torch.int64).reshape(-1, 2).remainder(100).to(torch.int8)
    return TemporalDataset(src, dst, times, feat, None, 8, 800, 600, 700,
                           edge_feature_scale=0.125)


def assert_neighbors(actual, expected):
    for key in vars(expected):
        value = getattr(expected, key)
        if value is not None:
            torch.testing.assert_close(getattr(actual, key), value, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("layout", ["flat", "paged"])
def test_persistent_host_and_device_index_match(tmp_path, device, layout):
    ds = dataset()
    path = tmp_path / "index"
    write_index(path, ds, 17, name="fixture", index_layout=layout)
    stored = PersistentIndex(path, expected_dataset="fixture")
    torch.testing.assert_close(stored.arrays["training_destinations"], ds.dst[:ds.train_end].unique())
    ref_train, ref_full, ref_batches = IndexedHistory.from_dataset(ds, 17, 2, device)
    host_train, host_full, host_batches = HostIndexedHistory.from_dataset(
        stored.dataset, 17, 2, device, stored_index=stored.layout, block_times=stored.block_times,
        adjacency_pages=stored.adjacency_pages, edge_feature_device="cpu", host_feature_transfer="unique",
    )
    assert host_full.table[0].device.type == "cpu"
    nodes = torch.tensor([0, 0, 0, 1, 4, 7, -1, 9], device=device)
    times = torch.tensor([0, 27, 59.75, 8., 39., 2., 9., 9.], dtype=torch.float64, device=device)
    for host, ref in ((host_train, ref_train), (host_full, ref_full)):
        for k in (0, 7, 260):
            assert_neighbors(host.recent(nodes, times, k), ref.recent(nodes.clamp_max(7), times, k))
        assert_neighbors(host.recent_2hop(nodes, times, 8, 3), ref.recent_2hop(nodes, times, 8, 3))
        args = (nodes, times, (0., 2.5, 60.))
        actual = host.window_aggregates(*args, partners=nodes)
        expected = ref.window_aggregates(*args, partners=nodes)
        for key in vars(expected):
            torch.testing.assert_close(getattr(actual, key), getattr(expected, key), rtol=0, atol=0)
        torch.testing.assert_close(host.sample_window(nodes, times, 25, 20),
                                   ref.sample_window(nodes, times, 25, 20))
        query_generator = torch.Generator(device=device).manual_seed(5)
        sample = host.sample_window(nodes, times, 25, 20, strategy="uniform", generator=query_generator)
        query_generator.manual_seed(5)
        torch.testing.assert_close(sample, host.sample_window(nodes, times, 25, 20, strategy="uniform",
                                                               generator=query_generator))
        if device == "cpu":
            query_generator.manual_seed(5)
            torch.testing.assert_close(sample, ref.sample_window(nodes, times, 25, 20, strategy="uniform",
                                                                  generator=query_generator))
        selected = host.neighbors_from_rows(nodes, sample)
        delta = times[:, None] - selected.timestamps
        assert ((delta[selected.mask] > 0) & (delta[selected.mask] <= 25)).all()
    for got, want in zip(host_batches, ref_batches, strict=True):
        torch.testing.assert_close(got[0].src, want[0].src)
        torch.testing.assert_close(got[-1].edge_feat, want[-1].edge_feat)


def test_persistent_index_preserves_separate_train_layout(tmp_path):
    ds = dataset()
    ds.inductive_edges = dict(src=torch.tensor([0, 1]), dst=torch.tensor([5, 0]),
                              time=torch.tensor([0., 100.], dtype=torch.float64),
                              edge_feat=torch.ones((2, 2), dtype=torch.int8), edge_feature_scale=0.125)
    path = tmp_path / "index"
    write_index(path, ds, 9, name="fixture")
    with pytest.raises(FileExistsError):
        write_index(path, ds, 9)
    with pytest.raises(ValueError, match="expected"):
        PersistentIndex(path, expected_dataset="other")
    stored = PersistentIndex(path)
    train, full, _ = HostIndexedHistory.from_dataset(
        stored.dataset, 11, 2, "cpu", stored_index=stored.layout, block_times=stored.block_times)
    ref_train, ref_full, _ = IndexedHistory.from_dataset(ds, 9, 2, "cpu")
    for host, ref in ((train, ref_train), (full, ref_full)):
        nodes = torch.tensor([0, 1])
        times = torch.tensor([27., 106.])
        assert_neighbors(host.recent(nodes, times, 99), ref.recent(nodes, times, 99))
    mapped = np.load(path / "edge_feat.npy", mmap_mode="r")
    assert mapped.shape == (802, 2)


def test_paged_analytics_against_an_unsorted_event_table(tmp_path):
    src = torch.tensor([0, 1, 1, 0, 1, 1, 3, 1])
    dst = torch.tensor([1, 2, 2, 1, 1, 2, 0, 0])
    time = torch.tensor([4., 2., 4., 5., 1., 2., 0., 5.], dtype=torch.float64)
    ds = TemporalDataset(src, dst, time, None, None, 5, 8, 4, 6)
    ds.inductive_edges = dict(src=torch.tensor([4]), dst=torch.tensor([1]),
                              time=torch.tensor([3.], dtype=torch.float64), edge_feat=None)
    path = tmp_path / "paged"
    write_index(path, ds, 2, index_layout="paged")
    index = PersistentIndex(path, features=False)
    assert not (path / "rows.npy").exists()
    events = list(index.iter_events(start=2., stop=5., batch_size=2))
    assert np.concatenate([event.rows for event in events]).tolist() == [1, 5, 8, 0, 2]
    events = list(index.iter_events(training=True, stop=5., batch_size=2))
    assert np.concatenate([event.rows for event in events]).tolist() == [1, 0, 2]

    def walks(training):
        return {first: set(second) for first, second in index.iter_two_hop(0, 6., start=1., training=training)}

    assert walks(True) == {0: {1}, 3: {0, 1, 2}}
    assert walks(False) == {0: {1, 4, 5, 8}, 3: {0, 1, 2, 4, 5, 8}, 7: {0, 1, 2, 4, 5, 8}}
    assert next(second for first, second in index.iter_two_hop(0, 6., start=1.) if first == 0).tolist().count(4) == 1
    csr = index.snapshot_csr(start=2., stop=5.)
    dense = torch.zeros((5, 5), dtype=torch.float64)
    dense[0, 1], dense[1, 2], dense[4, 1] = 1., 3., 1.
    torch.testing.assert_close(csr.to_dense(), dense)
    assert index.snapshot_csr(stop=-1.)._nnz() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("policy", ["fixed", "joint"])
def test_bounded_extent_cache_matches_uncached_host_history(policy):
    ds = dataset()
    _, graph, _ = HostIndexedHistory.from_dataset(ds, 17, 2, "cuda", edge_feature_device="cpu")
    nodes = torch.tensor([0, 0], device="cuda")
    times = torch.tensor([120.5, 131.0], device="cuda")
    expected = graph.recent(nodes, times, 400)
    budget = 32768
    graph.configure_extent_cache(budget, policy)
    for _ in range(4):
        assert_neighbors(graph.recent(nodes, times, 400), expected)
    stats = graph.extent_cache.stats
    assert 0 < stats["peak_live_cache_bytes"] <= budget
    assert stats["topology_hit_rows"] and stats["features_hit_rows"]


def test_load_from_training_config_does_not_reload_dataset(tmp_path, monkeypatch):
    from tgengine.engine import Engine
    from tgengine.run import train_from_config

    path = tmp_path / "index"
    write_index(path, dataset(), 17, name="fixture", data_options={
        "load_eval_negatives": False, "edge_feature_dtype": "int8", "edge_feature_scale": 0.125,
    })

    def forbidden(*args, **kwargs):
        pytest.fail("Loading a stored index must not access the source dataset")

    def train(self):
        assert self.graph.uses_host_topology
        assert self.train_batches[0].edge_feat.shape == (17, 2)
        return {"ap": 1.0}

    monkeypatch.setattr("tgengine.core.dataset.load_dataset", forbidden)
    monkeypatch.setattr(Engine, "train", train)
    assert train_from_config({
        "data": {"dataset": "fixture", "index_path": str(path), "topology_device": "cpu",
                 "edge_feature_dtype": "int8", "edge_feature_scale": 0.125},
        "training": {"device": "cpu", "batch_size": 17},
        "model": {"name": "graphmixer", "d_edge": 2},
        "eval": {"name": "ap"},
    }) == {"ap": 1.0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scenario", ["fits", "low_budget", "placement_oom"])
def test_training_places_topology_automatically(tmp_path, monkeypatch, scenario):
    from tgengine.engine import Engine
    from tgengine.run import train_from_config

    data = {"dataset": "fixture", "edge_feature_device": "cpu", "training_reserve_gib": 0}
    if scenario == "low_budget":
        path = tmp_path / "paged"
        write_index(path, dataset(), 17, index_layout="paged", name="fixture")
        data["index_path"] = str(path)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 0))
    else:
        monkeypatch.setattr("tgengine.core.dataset.load_dataset", lambda *args, **kwargs: dataset())
    if scenario == "placement_oom":
        original = IndexedHistory.from_dataset.__func__

        def from_dataset(cls, *args, **kwargs):
            if cls is IndexedHistory:
                raise torch.OutOfMemoryError("injected CUDA topology placement failure")
            return original(cls, *args, **kwargs)

        monkeypatch.setattr(IndexedHistory, "from_dataset", classmethod(from_dataset))

    def train(self):
        assert self.graph.device.type == "cuda"
        assert self.graph.uses_host_topology == (scenario != "fits")
        if scenario == "low_budget":
            assert self.graph._adjacency_pages is not None
        return {"ap": 1.0}

    monkeypatch.setattr(Engine, "train", train)
    assert train_from_config({
        "data": data,
        "training": {"device": "cuda", "batch_size": 17},
        "model": {"name": "graphmixer", "d_edge": 2},
        "eval": {"name": "ap"},
    }) == {"ap": 1.0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sparse_extent_demand_reads_only_selected_rows():
    from tgengine.core.storage.extent_cache import ExtentCache

    values = torch.arange(1024, dtype=torch.float64)
    rows = torch.tensor([7, 260, 519, 901])
    cache = ExtentCache("cuda", 16384, "joint")
    (output,) = cache.read("topology", (values,), rows)
    torch.testing.assert_close(output.cpu(), values[rows])
    assert cache.stats["uploaded_bytes"] == len(rows) * values.element_size()
    assert cache.stats["topology_refills"] == 0


@pytest.mark.skipif(not hasattr(mmap.mmap, "madvise"), reason="requires mmap advice")
def test_random_io_advice_keeps_event_rows_identical(tmp_path):
    write_index(tmp_path / "index", dataset(), 17)
    normal = PersistentIndex(tmp_path / "index")
    random_access = PersistentIndex(tmp_path / "index", io_advice="random")
    for key in normal.arrays:
        torch.testing.assert_close(normal.arrays[key], random_access.arrays[key])
