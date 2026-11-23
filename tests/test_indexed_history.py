import numpy as np
import pytest
import torch
from torch.nn.functional import pad

from tgengine.core.dataset import TemporalDataset, load_dataset
from tgengine.core.indexed_history import IndexedHistory, _offset_dtype
from tgengine.core.temporal_graph import TemporalGraph
from tgengine.engine import Engine, TrainConfig, APEval
from tgengine.models.dygmamba import DyGMamba
from tgengine.pipeline.negatives import RandomNegative


def data():
    times = torch.tensor([1., 2., 2., 2., 3., 4., 5., 5., 6., 9.], dtype=torch.float64)
    return TemporalDataset(torch.tensor([0, 1, 0, 0, 2, 1, 1, 4, 4, 1]),
                           torch.tensor([1, 2, 1, 0, 1, 0, 4, 1, 1, 0]), times,
                           torch.arange(20).reshape(10, 2).float(), None, 6, 10, 6, 8)


def test_indexed_offsets_include_the_csr_end():
    max_edges = np.iinfo(np.int32).max // 2
    assert _offset_dtype(2 * max_edges) == np.int32
    assert _offset_dtype(2 * (max_edges + 1)) == np.int64


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_indexed_views_match_histories_and_features(device):
    ds = data()
    train, full, batches = IndexedHistory.from_dataset(ds, 4, 5, device)
    assert train.table is full.table and train.rows.data_ptr() == full.rows.data_ptr()
    assert train._offsets.dtype == full._offsets.dtype == train.counts.dtype == torch.int32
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
