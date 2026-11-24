import numpy as np
import pytest
import torch
from torch.nn.functional import pad

from tgengine.core.dataset import TemporalDataset, load_dataset
from tgengine.core.indexed_history import IndexedHistory, _offset_dtype, _place_features
from tgengine.core.temporal_graph import TemporalGraph
from tgengine.engine import Engine, TrainConfig, APEval
from tgengine.models.dygmamba import DyGMamba
from tgengine.pipeline.negatives import HistoricalNegative, RandomNegative


def data():
    times = torch.tensor([1., 2., 2., 2., 3., 4., 5., 5., 6., 9.], dtype=torch.float64)
    return TemporalDataset(torch.tensor([0, 1, 0, 0, 2, 1, 1, 4, 4, 1]),
                           torch.tensor([1, 2, 1, 0, 1, 0, 4, 1, 1, 0]), times,
                           torch.arange(20).reshape(10, 2).float(), None, 6, 10, 6, 8)


def test_indexed_offsets_include_the_csr_end():
    max_edges = np.iinfo(np.int32).max // 2
    assert _offset_dtype(2 * max_edges) == np.int32
    assert _offset_dtype(2 * (max_edges + 1)) == np.int64


@pytest.mark.parametrize(("device", "edge_device"), [
    ("cpu", "device"),
    pytest.param("cuda", "device", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable")),
    pytest.param("cuda", "cpu", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_indexed_views_match_histories_and_features(device, edge_device):
    ds = data()
    train, full, batches = IndexedHistory.from_dataset(ds, 4, 5, device, edge_feature_device=edge_device)
    assert train.table is full.table and train.rows.data_ptr() == full.rows.data_ptr()
    assert train._offsets.dtype == full._offsets.dtype == train.counts.dtype == torch.int32
    assert all(t.device.type == device for t in (*train.table[:3], train._offsets, train.rows, train.counts))
    if edge_device == "cpu":
        assert train.table[3] is ds.edge_feat
        assert not train.supports_topology_replay
    for actual, splits in [(train, batches[:1]), (full, batches)]:
        ref = TemporalGraph(6, 5, device)
        ref.preload([b for group in splits for b in group])
        nodes = torch.tensor([1, 0, 2, 1, 1, 0, -1, 5], device=device)
        times = torch.tensor([1.5, 2., 2.5, 5., 12., 12., 12., 12.], device=device)
        torch.testing.assert_close(actual.has_history(nodes, times), ref.recent(nodes, times, 1).mask[:, 0])
        for width in (True, False):
            a = actual.recent(nodes, times, 5, include_edge_feat=width)
            b = ref.recent(nodes, times, 5, include_edge_feat=width)
            for name in ("neighbor_ids", "timestamps", "edge_feats", "mask"):
                torch.testing.assert_close(getattr(a, name), getattr(b, name), rtol=0, atol=0)
    neg = batches[-1].with_negatives(RandomNegative(6), full)
    assert neg.with_negatives(None, full) is neg
    torch.testing.assert_close(neg[0].neg, neg[:1][0].neg)
    torch.testing.assert_close(batches[0][0].edge_feat, pad(ds.edge_feat[:4], (0, 3)).to(device))


@pytest.mark.parametrize(("device", "edge_device", "encoded", "train_end"), [
    ("cpu", "device", False, 6),
    ("cpu", "cpu", True, 6),
    ("cpu", "cpu", True, 0),
    pytest.param("cuda", "device", True, 6, marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable")),
    pytest.param("cuda", "cpu", True, 6, marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_indexed_held_out_history_matches_legacy_split_order(device, edge_device, encoded, train_end):
    from tgengine.core.batch import RawBatch

    ds = data()
    ds.train_end = train_end
    ds.inductive_edges = {
        "src": torch.tensor([0, 5, 0, 5]),
        "dst": torch.tensor([0, 0, 1, 5]),
        "time": torch.tensor([2., 1.5, 2., 4.], dtype=torch.float64),
        "edge_feat": torch.tensor([[60., -62.], [72., -74.], [80., -82.], [90., -92.]]),
    }
    held_out_batch = RawBatch(**{name: tensor.to(device) for name, tensor in ds.inductive_edges.items()})
    if encoded:
        ds.edge_feature_scale = ds.inductive_edges["edge_feature_scale"] = 0.5
        ds.edge_feat = (ds.edge_feat * 2).to(torch.int8)
        held_out_batch.edge_feat = held_out_batch.edge_feat * 0.5
        ds.inductive_edges["edge_feat"] = ds.inductive_edges["edge_feat"].to(torch.int8)
    width = ds.edge_feat_dim
    train, full, batches = IndexedHistory.from_dataset(
        ds, 2, width, device, edge_feature_device=edge_device, host_feature_transfer="unique",
    )
    assert train.table is full.table
    assert train._num_edges == ds.train_end
    assert full._num_edges == ds.num_edges + held_out_batch.batch_size
    assert full.table[3].shape[0] == full._num_edges
    assert full.table[3].dtype == ds.edge_feat.dtype
    assert train.counts.sum().item() == 2 * ds.train_end
    assert [sum(batch.batch_size for batch in split) for split in batches] == [ds.train_size, ds.val_size, ds.test_size]
    legacy = [ds.get_batches(split, 2, device) for split in ("train", "val", "test")]
    nodes = torch.tensor([0, 0, 0, 1, 5, 5, 4, 4], device=device)
    times = torch.tensor([2., 2.5, 3., 2.5, 2.5, 5., 5., 6.], device=device)
    for actual, history in ((train, legacy[0]), (full, sum(legacy, []) + [held_out_batch])):
        expected = TemporalGraph(ds.num_nodes, width, device)
        expected.preload(history)
        for k in (1, 2, 7):
            a, b = actual.recent(nodes, times, k), expected.recent(nodes, times, k)
            for name in ("neighbor_ids", "timestamps", "edge_feats", "mask"):
                torch.testing.assert_close(getattr(a, name), getattr(b, name), rtol=0, atol=0)
        torch.testing.assert_close(actual.has_history(nodes, times), b.mask.any(dim=-1))


def test_indexed_unsorted_splits_keep_event_and_tied_history_order():
    ds = data()
    ds.time = torch.tensor([2., 1., 2., 2., 3., 2., 2., 1., 2., 9.], dtype=torch.float64)
    ds.edge_feat = (ds.edge_feat * 2).to(torch.int8)
    ds.edge_feature_scale = 0.5
    train, full, batches = IndexedHistory.from_dataset(ds, 4, ds.edge_feat_dim, "cpu")
    assert train.table is full.table and full.table[3] is ds.edge_feat
    legacy = [ds.get_batches(split, 4, "cpu") for split in ("train", "val", "test")]
    for actual, expected in zip(batches, legacy, strict=True):
        for a, b in zip(actual, expected, strict=True):
            for field in ("src", "dst", "time", "edge_feat"):
                torch.testing.assert_close(getattr(a, field), getattr(b, field), rtol=0, atol=0)
    cutoffs = torch.tensor([1., 2., 2.5, 10.], dtype=ds.time.dtype)
    nodes = torch.arange(ds.num_nodes).repeat_interleave(cutoffs.numel())
    times = cutoffs.repeat(ds.num_nodes)
    for actual, history in ((train, legacy[0]), (full, sum(legacy, []))):
        expected = TemporalGraph(ds.num_nodes, ds.edge_feat_dim, "cpu")
        expected.preload(history)
        for k in (1, 3, 9):
            a, b = actual.recent(nodes, times, k), expected.recent(nodes, times, k)
            for name in ("neighbor_ids", "timestamps", "edge_feats", "mask"):
                torch.testing.assert_close(getattr(a, name), getattr(b, name), rtol=0, atol=0)
        torch.testing.assert_close(actual.has_history(nodes, times), b.mask.any(dim=-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("sampler", [RandomNegative, HistoricalNegative])
def test_host_features_train_and_evaluate_with_async_pipeline(sampler):
    from tgengine.models.graphmixer import GraphMixer

    ds = data()
    results = []
    for edge_device, async_pipeline, transfer in [
        ("device", False, "dense"),
        ("cpu", False, "dense"),
        ("cpu", True, "dense"),
        ("cpu", True, "unique"),
    ]:
        torch.manual_seed(104)
        graph, full, batches = IndexedHistory.from_dataset(
            ds, 2, 5, "cuda", edge_feature_device=edge_device, host_feature_transfer=transfer,
        )
        model = GraphMixer(d_model=8, d_edge=5, d_time=8, K=3, dropout=0.25)
        neg = sampler(6, pool_size=8) if sampler is HistoricalNegative else sampler(6)
        engine = Engine(model, graph, *batches, neg, APEval(),
                        TrainConfig(device="cuda", batch_size=2, async_pipeline=async_pipeline, seed=104),
                        preloaded_eval_graph=full)
        draws = []
        with model.register_forward_pre_hook(lambda _model, args: draws.append(args[0].neg.clone())):
            loss = engine._train_epoch()
        cuda_rng = torch.cuda.get_rng_state()
        history = (neg._pool._pool, neg._pool._count) if sampler is HistoricalNegative else ()
        tensors = (cuda_rng, *draws, *history, *model.parameters(), *(p.grad for p in model.parameters()))
        results.append((loss, engine._evaluate(engine.val_batches), tensors))
    expected_loss, expected_metrics, expected_tensors = results[0]
    for loss, metrics, tensors in results[1:]:
        assert loss == pytest.approx(expected_loss)
        assert metrics == expected_metrics
        for actual, expected in zip(tensors, expected_tensors, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("transfer", ["dense", "unique"])
def test_host_lookup_preserves_feature_gradients(transfer):
    gradients, empty_gradients = [], []
    for device in ("cpu", "cuda"):
        ds = data()
        ds.edge_feat.requires_grad_()
        graph, _, _ = IndexedHistory.from_dataset(ds, 4, 5, device, edge_feature_device="cpu",
                                                   host_feature_transfer=transfer)
        nodes = torch.tensor([0, 1, 0, -1, 6], device=device)
        times = torch.tensor([2., 8., 8., 8., 8.], device=device)
        graph.recent(nodes, times, 7).edge_feats.sum().backward()
        gradients.append(ds.edge_feat.grad)
        ds.edge_feat.grad = None
        graph.recent(nodes, torch.zeros_like(times), 7).edge_feats.sum().backward()
        empty_gradients.append(ds.edge_feat.grad)
    assert gradients[0].sum() > 0
    torch.testing.assert_close(*gradients, rtol=0, atol=0)
    torch.testing.assert_close(*empty_gradients, rtol=0, atol=0)


@pytest.mark.parametrize(("device", "edge_device"), [
    ("cpu", "device"),
    pytest.param("cuda", "device", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable")),
    pytest.param("cuda", "cpu", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_indexed_int8_decodes_current_and_recent_rows(device, edge_device):
    ds = data()
    ds.edge_feat = (ds.edge_feat - 10).to(torch.int8)
    ds.edge_feature_scale = 0.125
    expected = data()
    expected.edge_feat = ds.edge_feat.float() * ds.edge_feature_scale
    train, full, batches = IndexedHistory.from_dataset(
        ds, 4, 5, device, edge_feature_device=edge_device, host_feature_transfer="unique",
    )
    ref_train, ref_full, ref_batches = IndexedHistory.from_dataset(expected, 4, 5, device)
    assert train.table is full.table and full.table[3].dtype == torch.int8
    for split, ref_split in zip(batches, ref_batches, strict=True):
        for b, ref_b in zip(split[:], ref_split, strict=True):
            torch.testing.assert_close(b.edge_feat, ref_b.edge_feat, rtol=0, atol=0)
    nodes = torch.tensor([0, 1, 0, -1, 6], device=device)
    times = torch.tensor([2., 8., 8., 8., 8.], device=device)
    for actual, ref in ((train, ref_train), (full, ref_full)):
        for k, include in ((7, True), (7, False), (0, True)):
            a = actual.recent(nodes, times, k, include_edge_feat=include)
            b = ref.recent(nodes, times, k, include_edge_feat=include)
            for field in ("neighbor_ids", "timestamps", "edge_feats", "mask"):
                torch.testing.assert_close(getattr(a, field), getattr(b, field), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_unique_host_gather_reads_only_requested_rows(monkeypatch):
    from tgengine.core import indexed_history

    ds = data()
    _, graph, _ = IndexedHistory.from_dataset(
        ds, 4, 5, "cuda", edge_feature_device="cpu", host_feature_transfer="unique",
    )
    reads = []
    transfer = indexed_history._transfer_feature_rows

    def track_rows(features, rows, device):
        reads.append(rows.tolist())
        return transfer(features, rows, device)

    monkeypatch.setattr(indexed_history, "_transfer_feature_rows", track_rows)
    nodes = torch.tensor([0, 1, 0, -1, 6], device="cuda")
    times = torch.full(nodes.shape, 2., device="cuda")
    graph.recent(nodes, times, 7)
    graph.recent(nodes, torch.zeros_like(times), 7)
    graph.recent(nodes, times, 7, include_edge_feat=False)
    assert reads == [[0]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize(("width", "scale"), [
    (2, 0.1),
    (5, float(np.finfo(np.float32).smallest_subnormal)),
    (257, float(np.finfo(np.float32).max) / 128),
])
def test_fused_int8_host_gather_matches_unfused(monkeypatch, width, scale):
    from tgengine.core import kernels

    if not kernels.HAS_TRITON:
        pytest.skip("requires CUDA Triton")
    ds = data()
    ds.edge_feat = ds.edge_feat.to(torch.int8)
    ds.edge_feat[0] = torch.tensor([-128, 127], dtype=torch.int8)
    ds.edge_feature_scale = scale
    _, graph, _ = IndexedHistory.from_dataset(
        ds, 4, width, "cuda", edge_feature_device="cpu", host_feature_transfer="unique",
    )
    nodes = torch.tensor([0, 1, 0, -1, 6], device="cuda")
    times = torch.full(nodes.shape, 2., device="cuda")
    queries = [
        (nodes, times, 7),
        (nodes[:3], times[:3], 1),
        (nodes, torch.zeros_like(times), 7),
        (nodes[:0], times[:0], 7),
        (nodes, times, 0),
    ]
    calls = []
    unpack = kernels.unpack_int8_host_features

    def track_unpack(packed, inverse, width, padding, scale):
        calls.append(padding)
        return unpack(packed, inverse, width, padding, scale)

    monkeypatch.setattr(kernels, "unpack_int8_host_features", track_unpack)
    fused = [graph.recent(*query).edge_feats for query in queries]
    assert calls == [True, False]
    monkeypatch.setattr(kernels, "unpack_int8_host_features", None)
    for actual, query in zip(fused, queries, strict=True):
        torch.testing.assert_close(actual, graph.recent(*query).edge_feats, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("table_fits", [True, False])
def test_auto_feature_placement_keeps_training_reserve(monkeypatch, table_fits):
    ds = data()
    reserve = 1024
    free = ds.edge_feat.nbytes + reserve - int(not table_fits)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, free))
    train, full, _ = IndexedHistory.from_dataset(
        ds, 4, 5, "cuda", edge_feature_device="auto", training_reserve_bytes=reserve,
    )
    assert train.uses_host_edge_features == full.uses_host_edge_features == (not table_fits)
    assert train.table is full.table


def test_auto_feature_placement_recovers_from_cuda_allocation_failure(monkeypatch):
    features = data().edge_feat
    to = torch.Tensor.to
    device = torch.device("cuda:0")

    def fail_feature_copy(tensor, target):
        if tensor is features and target == device:
            raise torch.cuda.OutOfMemoryError("test placement failure")
        return to(tensor, target)

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4096, 4096))
    monkeypatch.setattr(torch.Tensor, "to", fail_feature_copy)
    assert _place_features(features, device, "auto", 1024) is features
    with pytest.raises(torch.cuda.OutOfMemoryError):
        _place_features(features, device, "device", 1024)


@pytest.mark.parametrize("model_name", ["dygmamba", "graphmixer"])
@pytest.mark.parametrize("width", [3, 8])
def test_one_indexed_query_supplies_feature_columns_and_pair_stats(monkeypatch, model_name, width):
    from tgengine.core import kernels
    from tgengine.core.batch import RawBatch
    from tgengine.models.graphmixer import GraphMixer
    from tgengine.nn.temporal_features import recent_pair_features
    from tgengine.pipeline import DataPipeline

    if not torch.cuda.is_available() or not kernels.HAS_TRITON:
        pytest.skip("requires CUDA Triton")

    ds = data()
    ds.edge_feat = torch.arange(60, dtype=torch.float32).reshape(10, 6)[:, ::2]
    _, actual, _ = IndexedHistory.from_dataset(ds, 4, width, "cuda")
    _, expected, _ = IndexedHistory.from_dataset(ds, 4, width, "cpu")
    queries = []
    launches = []
    recent = actual.recent
    gather = kernels.indexed_recent_features

    def recent_once(nodes, times, k, **kwargs):
        queries.append(nodes.numel())
        return recent(nodes, times, k, **kwargs)

    def gather_once(offsets, rows, table, counts, nodes, times, k, width, **kwargs):
        launches.append((nodes.numel(), k, width))
        return gather(offsets, rows, table, counts, nodes, times, k, width, **kwargs)

    monkeypatch.setattr(actual, "recent", recent_once)
    monkeypatch.setattr(kernels, "indexed_recent_features", gather_once)
    model_cls = {"dygmamba": DyGMamba, "graphmixer": GraphMixer}[model_name]
    spec = model_cls(d_model=8, d_edge=width, K=5).gather_spec

    def prepare(graph, device):
        nodes = torch.tensor([0, 1, 5, 2, 4], device=device)
        raw = RawBatch(nodes, nodes.roll(1), torch.tensor([2., 5., 12., 2.5, 10.], device=device),
                       neg=nodes.roll(2))
        batch = DataPipeline(spec, graph).prepare(raw)
        pos_stats = recent_pair_features(batch.src, batch.dst, batch.time, batch.src_neighbors, batch.dst_neighbors)
        neg_stats = recent_pair_features(batch.src, batch.neg, batch.time, batch.src_neighbors, batch.neg_neighbors)
        return batch, pos_stats, neg_stats

    batch, *stats = prepare(actual, "cuda")
    ref, *ref_stats = prepare(expected, "cpu")
    assert queries == [15]
    assert launches == [(15, 5, width)]
    for got, want in zip(stats, ref_stats):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
    for endpoint in ("src_neighbors", "dst_neighbors", "neg_neighbors"):
        for field in ("neighbor_ids", "timestamps", "edge_feats", "mask"):
            got = getattr(getattr(batch, endpoint), field)
            want = getattr(getattr(ref, endpoint), field)
            torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


@pytest.mark.parametrize(("k", "width"), [(129, 172), (255, 259)])
def test_tiled_indexed_gather_matches_wide_reference(k, width):
    from tgengine.core import kernels

    if not torch.cuda.is_available() or not kernels.HAS_TRITON:
        pytest.skip("requires CUDA Triton")

    ds = data()
    ds.edge_feat = torch.arange(10 * 344, dtype=torch.float32).reshape(10, 344)[:, ::2]
    train, full, _ = IndexedHistory.from_dataset(ds, 4, width, "cuda")
    nodes = torch.tensor([0, 1, 4, -1, 6], device="cuda")
    times = torch.tensor([2., 8., 10., 10., 10.], device="cuda")
    ref_train, ref_full, _ = IndexedHistory.from_dataset(ds, 4, width, "cpu")
    for graph, reference in [(train, ref_train), (full, ref_full)]:
        result = graph.recent(nodes, times, k)
        ref = reference.recent(nodes.cpu(), times.cpu(), k)
        for field in ("neighbor_ids", "timestamps", "edge_feats", "mask"):
            torch.testing.assert_close(getattr(result, field).cpu(), getattr(ref, field), rtol=0, atol=0)


@pytest.mark.parametrize(("k", "width"), [(5, 137), (32, 259)])
@pytest.mark.parametrize("scale", [1., 0.0031, float.fromhex("0x1p-149"), float.fromhex("0x1.fffffep+120")])
def test_recent_fuses_int8_decode_in_compact_and_tiled_gathers(monkeypatch, k, width, scale):
    from tgengine.core import kernels
    from tgengine.core.edge_encoding import decode_features
    from tgengine.core.gather_spec import GatherSpec, NeighborSpec
    from tgengine.pipeline import DataPipeline

    if not torch.cuda.is_available() or not kernels.HAS_TRITON:
        pytest.skip("requires CUDA Triton")

    ds = data()
    raw_width = width - 2
    ds.edge_feat = (torch.arange(10 * raw_width).reshape(10, raw_width) % 256 - 128).to(torch.int8)
    ds.edge_feature_scale = scale
    _, graph, _ = IndexedHistory.from_dataset(ds, 4, width, "cuda")
    src, dst, times, features = graph.table
    strided = features.new_empty((features.size(0), 2 * raw_width))[:, ::2]
    strided.copy_(features)
    graph.table = src, dst, times, strided
    nodes = torch.tensor([0, 1, 4, -1, 6], device="cuda")
    cutoffs = torch.tensor([2., 8., 10., 10., 10.], device="cuda")
    gather = kernels.indexed_recent_features
    scales = []

    def unfused(*args, scale=None):
        scales.append(scale)
        ids, ts, values, mask = gather(*args)
        return ids, ts, decode_features(values, scale), mask

    for include_edge_feat in (True, False):
        pipeline = DataPipeline(GatherSpec(neighbors=NeighborSpec(k=k, include_edge_feat=include_edge_feat)), graph)
        with monkeypatch.context() as patch:
            patch.setattr(kernels, "indexed_recent_features", unfused)
            expected = pipeline.query_neighbors(nodes, cutoffs)
        actual = pipeline.query_neighbors(nodes, cutoffs)
        for field in ("neighbor_ids", "timestamps", "edge_feats", "mask"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
        assert actual.edge_feats.dtype == torch.float32
        assert actual.edge_feats.shape == (nodes.numel(), k, width if include_edge_feat else 0)
    assert scales == [scale, None]


def test_selected_columns(tmp_path):
    path = tmp_path / "tgbl-local"
    path.mkdir()
    (path / "edgelist.csv").write_text("src,dst,ts,words,cycle,score\n0,1,11,3,4,9\n1,2,12,2,0,8\n")
    (path / "val_ns.pkl").write_bytes(b"not requested")
    ds = load_dataset("tgbl-local", str(tmp_path), edge_columns=["cycle", "words"], load_eval_negatives=False)
    torch.testing.assert_close(ds.decoded_edge_features("cpu"), torch.tensor([[4., 3.], [0., 2.]]))
    for bad in ([], ["words", "words"], ["src"]):
        with pytest.raises(ValueError):
            load_dataset("tgbl-local", str(tmp_path), edge_columns=bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real Mamba CUDA kernels")
@pytest.mark.parametrize(("train_end", "batch_endpoints", "batch_sizes"), [
    pytest.param(6, False, [2, 2, 2], id="repeated-replay"),
    pytest.param(5, True, [2, 2, 1], id="batched-endpoints-with-tail"),
])
def test_mamba_indexed_replay_and_checkpoint(tmp_path, train_end, batch_endpoints, batch_sizes):
    ds = data()
    ds.train_end = train_end

    def make(indexed):
        torch.manual_seed(102)
        model = DyGMamba(
            d_model=16, d_edge=8, n_layers=1, K=4, batch_endpoints=batch_endpoints and indexed,
        )
        if not model.encoder._has_mamba:
            pytest.skip("Mamba CUDA dependency unavailable")
        train, full, batches = IndexedHistory.from_dataset(ds, 2, 8, "cuda")
        if not indexed:
            train, full = TemporalGraph(6, 8, "cuda"), None
            batches = [list(b) for b in batches]
        return Engine(model, train, *batches, RandomNegative(6), APEval(),
                      TrainConfig(device="cuda", replay_batches=indexed), preloaded_eval_graph=full)
    eager, replay = make(False), make(True)
    assert replay._replay_batches
    assert [batch.batch_size for batch in replay.train_batches] == batch_sizes
    outputs = []
    for engine in [eager, replay]:
        torch.manual_seed(24)
        loss = engine._train_epoch()
        state = torch.cuda.get_rng_state()
        raw = engine.val_batches[0]
        raw.neg = raw.src
        with torch.no_grad():
            out = engine.model(engine.pipeline.prepare(raw))
        outputs.append((loss, state, out.pos_score, out.neg_score))
    assert outputs[0][0] == pytest.approx(outputs[1][0], abs=2e-5)
    for a, b in zip(outputs[0][1:], outputs[1][1:]):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-5)
    for p, q in zip(eager.model.parameters(), replay.model.parameters()):
        torch.testing.assert_close(p, q, rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=2e-5)
        for key, expected in eager.optimizer.state[p].items():
            torch.testing.assert_close(expected.cpu(), replay.optimizer.state[q][key].cpu(), rtol=2e-4, atol=2e-5)
    path = str(tmp_path / "model.pt")
    replay.save_checkpoint(path)
    restored = make(False)
    restored.load_checkpoint(path)
    for p, q in zip(restored.model.parameters(), replay.model.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)


@pytest.mark.parametrize("name", ["tgn", "graphmixer", "dygformer"])
def test_backbone_uses_same_indexed_inputs(name):
    from tgengine.models.dygformer import DyGFormer
    from tgengine.models.graphmixer import GraphMixer
    from tgengine.models.tgn import TGN
    from tgengine.pipeline import DataPipeline

    torch.manual_seed(104)
    ds = data()
    train, _, batches = IndexedHistory.from_dataset(ds, 4, 8, "cpu")
    ordinary = TemporalGraph(6, 8, "cpu")
    ordinary.preload(list(batches[0]))
    model = {"tgn": lambda: TGN(6, d_model=8, d_edge=8, K=3),
             "graphmixer": lambda: GraphMixer(d_model=8, d_edge=8, d_time=8, K=3),
             "dygformer": lambda: DyGFormer(d_model=8, d_edge=8, d_time=8, K=3)}[name]()
    model.eval()
    raw = batches[0][-1]
    raw.neg = raw.src
    results = [model(DataPipeline(model.gather_spec, g).prepare(raw)) for g in (ordinary, train)]
    for key in ("loss", "pos_score", "neg_score"):
        torch.testing.assert_close(getattr(results[0], key), getattr(results[1], key), rtol=0, atol=0)
    if name == "tgn":
        state = model.freeze()
        for group in batches[0]:
            model.evolve(group.src, group.dst, group.time, group.edge_feat)
        model.thaw(state)
        torch.testing.assert_close(state[0], model.memory.memory, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("sampling", [RandomNegative, HistoricalNegative])
def test_adaptive_prefetch_keeps_training_order_and_rng_with_partial_tail(sampling):
    from tgengine.models.graphmixer import GraphMixer

    n = 86
    ids = torch.arange(n)
    ds = TemporalDataset(ids % 6, (ids + 1) % 6, ids.double(), torch.ones(n, 2),
                         None, 6, n, 83, 85)
    graph, full, batches = IndexedHistory.from_dataset(ds, 2, 2, "cuda", edge_feature_device="cpu")
    runs = []
    for mode in (False, "auto"):
        torch.manual_seed(204)
        model = GraphMixer(d_model=8, d_edge=2, d_time=8, K=3, dropout=0.25)
        neg = sampling(6, pool_size=8) if sampling is HistoricalNegative else sampling(6)
        engine = Engine(model, graph, *batches, neg, APEval(),
                        TrainConfig(device="cuda", batch_size=2, async_pipeline=mode), preloaded_eval_graph=full)
        observed = []
        with model.register_forward_pre_hook(lambda m, args: observed.append((args[0].time, args[0].neg))):
            engine._train_epoch()
        if mode == "auto":
            assert engine.prefetch_schedule.decision_count == 1
            assert engine.prefetch_schedule.remaining == 31
        times, negatives = map(torch.cat, zip(*observed))
        assert times.tolist() == list(range(ds.train_end))
        states = [torch.cuda.get_rng_state(), negatives, *model.parameters()]
        if sampling is HistoricalNegative:
            states += [neg._pool._count, neg._pool._pool]
        for state in engine.optimizer.state.values():
            assert int(state["step"]) == len(batches[0])
            states.extend([state["exp_avg"], state["exp_avg_sq"]])
        runs.append(states)
    for actual, expected in zip(*runs, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_host_transfer_across_chunk_boundaries_on_worker_stream():
    from tgengine.core.indexed_history import _transfer_feature_rows

    features = torch.arange(18001 * 129, dtype=torch.int32).reshape(-1, 129)[:, 1:]
    rows = torch.arange(18000, -1, -1).repeat(2)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        transferred = _transfer_feature_rows(features, rows, stream.device)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(transferred.cpu(), features[rows], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("prefetch", [False, True])
def test_host_training_reads_current_features_only_for_evolve(prefetch, monkeypatch):
    from tgengine.core.indexed_history import EventBatches
    from tgengine.models.graphmixer import GraphMixer

    ds = data()
    train, full, batches = IndexedHistory.from_dataset(ds, 2, 5, "cuda", edge_feature_device="cpu")
    model = GraphMixer(d_model=8, d_edge=5, d_time=8, K=3)
    engine = Engine(model, train, *batches, RandomNegative(ds.num_nodes), APEval(),
                    TrainConfig(device="cuda", batch_size=2, async_pipeline=prefetch),
                    preloaded_eval_graph=full)
    expected = [raw.edge_feat.clone() for raw in batches[0]]
    read = []
    get = EventBatches.__getitem__

    def observe(view, index):
        result = get(view, index)
        if not isinstance(index, slice):
            read.append(result.edge_feat)
        return result

    monkeypatch.setattr(EventBatches, "__getitem__", observe)
    engine._train_epoch()
    assert read == [None] * len(expected)

    evolved = []
    monkeypatch.setattr(model, "evolve", lambda src, dst, time, feat: evolved.append(feat))
    engine._train_epoch()
    assert len(evolved) == len(expected)
    for actual, original in zip(evolved, expected, strict=True):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
    torch.testing.assert_close(batches[0][:1][0].edge_feat, expected[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_custom_host_training_pipeline_can_read_event_payload(monkeypatch):
    from tgengine.models.graphmixer import GraphMixer

    ds = data()
    train, full, batches = IndexedHistory.from_dataset(ds, 2, 5, "cuda", edge_feature_device="cpu")
    engine = Engine(GraphMixer(d_model=8, d_edge=5, d_time=8, K=3), train, *batches,
                    RandomNegative(ds.num_nodes), APEval(),
                    TrainConfig(device="cuda", batch_size=2, async_pipeline=False), preloaded_eval_graph=full)
    prepare = engine.pipeline.prepare
    seen = []

    def use_events(batch):
        seen.append(batch.edge_feat)
        return prepare(batch)

    monkeypatch.setattr(engine.pipeline, "prepare", use_events)
    engine._train_epoch()
    for raw, event_features in zip(batches[0], seen, strict=True):
        torch.testing.assert_close(event_features, raw.edge_feat)
