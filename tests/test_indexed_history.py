import numpy as np
import pytest
import torch
from torch.nn.functional import pad

from tgengine.core.dataset import TemporalDataset, load_dataset
from tgengine.core.indexed_history import IndexedHistory, _offset_dtype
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("sampler", [RandomNegative, HistoricalNegative])
def test_host_features_train_and_evaluate_with_async_pipeline(sampler):
    from tgengine.models.graphmixer import GraphMixer

    ds = data()
    results = []
    for edge_device, async_pipeline in [("device", False), ("cpu", False), ("cpu", True)]:
        torch.manual_seed(104)
        graph, full, batches = IndexedHistory.from_dataset(ds, 2, 5, "cuda", edge_feature_device=edge_device)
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
def test_host_lookup_preserves_feature_gradients():
    gradients = []
    for device in ("cpu", "cuda"):
        ds = data()
        ds.edge_feat.requires_grad_()
        graph, _, _ = IndexedHistory.from_dataset(ds, 4, 5, device, edge_feature_device="cpu")
        nodes = torch.tensor([0, 1, 0, -1, 6], device=device)
        times = torch.tensor([2., 8., 8., 8., 8.], device=device)
        graph.recent(nodes, times, 7).edge_feats.sum().backward()
        gradients.append(ds.edge_feat.grad)
    assert gradients[0].sum() > 0
    torch.testing.assert_close(*gradients, rtol=0, atol=0)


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

    def gather_once(offsets, rows, table, counts, nodes, times, k, width):
        launches.append((nodes.numel(), k, width))
        return gather(offsets, rows, table, counts, nodes, times, k, width)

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


def test_selected_columns(tmp_path):
    path = tmp_path / "tgbl-local"
    path.mkdir()
    (path / "edgelist.csv").write_text("src,dst,ts,words,cycle,score\n0,1,11,3,4,9\n1,2,12,2,0,8\n")
    (path / "val_ns.pkl").write_bytes(b"not requested")
    ds = load_dataset("tgbl-local", str(tmp_path), edge_columns=["cycle", "words"], load_eval_negatives=False)
    torch.testing.assert_close(ds.edge_feat, torch.tensor([[4., 3.], [0., 2.]]))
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
