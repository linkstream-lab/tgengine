import pytest
import torch

from tgengine.core import kernels
from tgengine.core.batch import RawBatch
from tgengine.core.dataset import TemporalDataset
from tgengine.core.temporal_graph import TemporalGraph
from tgengine.engine import APEval, Engine, TrainConfig
from tgengine.models.feature_mlp import TemporalFeatureMLP
from tgengine.nn.temporal_features import recent_pair_features
from tgengine.pipeline.negatives import RandomNegative


devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", devices)
def test_history_projection_preserves_order_and_strict_cutoffs(device, monkeypatch):
    if device == "cuda" and kernels.HAS_TRITON:
        kernels._ensure_cuda_ext()
        monkeypatch.setattr(kernels, "HAS_CUDA_EXT", False)
    graph = TemporalGraph(5, edge_feat_dim=1, device=device)
    def raw(src, dst, time, feat):
        return RawBatch(torch.tensor(src, device=device), torch.tensor(dst, device=device),
                        torch.tensor(time, dtype=torch.float64, device=device),
                        torch.tensor(feat, dtype=torch.float32, device=device)[:, None])
    graph.preload([raw([0, 1, 0], [1, 0, 1], [2, 2, 1], [10, 20, 30]),
                   raw([0], [1], [2], [40])])
    nodes = torch.tensor([0, 0, 4, -1], device=device)
    times = torch.tensor([2, 3, 3, 3], device=device, dtype=torch.float64)
    for with_overflow in (False, True):
        if with_overflow:
            extra = raw([0], [2], [2.5], [50])
            graph.advance(extra.src, extra.dst, extra.time, extra.edge_feat)
        full = graph.recent_2hop(nodes, times, 5, 3)
        thin = graph.recent_2hop(nodes, times, 5, 3, include_edge_feat=False)
        for field in ("neighbor_ids", "timestamps", "mask", "hop2_ids", "hop2_times", "hop2_mask"):
            assert torch.equal(getattr(thin, field), getattr(full, field))
        assert thin.edge_feats.shape == (4, 5, 0)
        assert thin.hop2_feats.shape == (4, 5, 3, 0)
        assert full.edge_feats[0, full.mask[0], 0].tolist() == [30]
        if not with_overflow:
            assert full.edge_feats[1, full.mask[1], 0].tolist() == [30, 10, 20, 40]
        assert not thin.mask[2:].any()
        other = graph.recent(torch.ones_like(nodes), times, 5, include_edge_feat=False)
        result = recent_pair_features(nodes, torch.ones_like(nodes), times, thin, other)
        assert result[0].tolist() == [1, 1, 1, 1, 1, 1]
        expected = [5, 0.5, 4, 4, 1, 4] if with_overflow else [4, 1, 4, 4, 1, 4]
        assert result[1].tolist() == expected
        assert result[2, :3].tolist() == [0, 0, 0]


def test_batch_blocks_preserve_filtered_rows_and_dataset_storage():
    n = 8211
    rows = torch.arange(n)
    dataset = TemporalDataset(rows % 7, rows % 13, rows.double(), rows[:, None].float(),
                              torch.arange(14).view(7, 2), 13, n, 0, n,
                              new_node_val_mask=(rows % 17 != 0),
                              node_labels=torch.arange(7), edge_labels=rows * 3)
    for filtered in (False, True):
        batches = dataset.get_batches("val", 43, "cpu", inductive_only=filtered)
        selected = rows[dataset.new_node_val_mask] if filtered else rows
        for key, want in (("src", selected % 7), ("time", selected.double()),
                          ("node_labels", selected % 7), ("edge_labels", selected * 3),
                          ("node_feat", dataset.node_feat[selected % 7]),
                          ("edge_feat", selected[:, None].float())):
            assert torch.equal(torch.cat([getattr(b, key) for b in batches]), want)
        batches[0].src.fill_(-1)
        assert (dataset.src >= 0).all()


@pytest.mark.skipif(not torch.cuda.is_available() or not kernels.HAS_TRITON, reason="requires CUDA and Triton")
def test_replay_optimizer_state_tail_batch_and_resume(tmp_path):
    device = "cuda"
    def engine(replay):
        torch.manual_seed(41)
        groups = []
        for i, size in enumerate((5, 5, 3, 5)):
            src = torch.arange(size, device=device)
            groups.append(RawBatch(src, (src + i + 1) % 8,
                                   torch.full((size,), 2.0 + i, dtype=torch.float64, device=device)))
        return Engine(model=TemporalFeatureMLP(K=5), graph=TemporalGraph(8, edge_feat_dim=0, device=device),
                      train_batches=groups, val_batches=groups[:1], test_batches=groups[-1:],
                      neg_strategy=RandomNegative(8), eval_protocol=APEval(),
                      config=TrainConfig(device=device, epochs=2, replay_batches=replay))

    eager, replay = engine(False), engine(True)
    assert replay._replay_batches
    for model in (eager, replay):
        torch.manual_seed(123)
        model._train_epoch()
        model._current_epoch = 1
    path = str(tmp_path / "eager.pt")
    eager.save_checkpoint(path)
    resumed = engine(True)
    assert resumed.load_checkpoint(path) == 1
    for model in (eager, replay, resumed):
        torch.manual_seed(124)
        loss = model._train_epoch()
        assert 0 < loss < 2
        assert all(s["step"].item() == 8 for s in model.optimizer.state.values())
    for expected, actual, restored in zip(eager.model.parameters(), replay.model.parameters(),
                                          resumed.model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)
        torch.testing.assert_close(restored, expected, rtol=1e-4, atol=2e-6)


def test_loader_omits_attributes_without_changing_inductive_history(tmp_path, monkeypatch):
    import numpy as np
    from tgengine.core.dataset import load_dataset

    root = tmp_path / "sample"
    root.mkdir()
    rows = [(i % 8, 8 + i % 9, i) for i in range(96)]
    (root / "ml_sample.csv").write_text("u,i,ts\n" + "".join(f"{s},{d},{t}\n" for s, d, t in rows))
    np.save(root / "ml_sample.npy", np.ones((len(rows), 3), dtype=np.float32))
    np.save(root / "ml_sample_node.npy", np.ones((17, 2), dtype=np.float32))
    full = load_dataset("sample", tmp_path)

    def unexpected(*args, **kwargs):
        pytest.fail("Topology-only loading read an attribute array")

    monkeypatch.setattr(np, "load", unexpected)
    thin = load_dataset("sample", tmp_path, load_features=False)
    assert thin.edge_feat is thin.node_feat is None
    for field in ("src", "dst", "time", "new_node_val_mask", "new_node_test_mask"):
        assert torch.equal(getattr(full, field), getattr(thin, field))
    assert (thin.train_end, thin.val_end) == (full.train_end, full.val_end)
    for field in ("src", "dst", "time"):
        assert torch.equal(full.inductive_edges[field], thin.inductive_edges[field])


def test_feature_mlp_multiple_negative_candidates():
    from tgengine.pipeline import DataPipeline

    graph = TemporalGraph(6, device="cpu", edge_feat_dim=0)
    model = TemporalFeatureMLP(K=3)
    raw = RawBatch(torch.tensor([0, 1]), torch.tensor([1, 3]), torch.tensor([1., 2.], dtype=torch.float64))
    graph.preload([raw])
    pipe = DataPipeline(model.gather_spec, graph)
    raw.neg = torch.tensor([[2, 3], [0, 4]])
    multi = model(pipe.prepare(raw)).neg_score
    for i in range(2):
        single = RawBatch(raw.src, raw.dst, raw.time, neg=raw.neg[:, i])
        torch.testing.assert_close(multi[:, i], model(pipe.prepare(single)).neg_score)


def test_recent_negative_uses_projected_right_aligned_history():
    from tgengine.pipeline import DataPipeline

    graph = TemporalGraph(4, device="cpu", edge_feat_dim=2)
    graph.advance(torch.tensor([0]), torch.tensor([2]), torch.tensor([1.0]))
    pipe = DataPipeline(TemporalFeatureMLP(K=5).gather_spec, graph)
    raw = RawBatch(torch.tensor([0, 1]), torch.tensor([3, 3]), torch.tensor([2.0, 2.0]))
    result = pipe.prepare_with_hist_neg(raw, 4)
    assert result.neg[0].item() == 2
    assert 0 <= result.neg[1].item() < 4
    for neighbors in (result.src_neighbors, result.dst_neighbors, result.neg_neighbors):
        assert neighbors.edge_feats.shape == (2, 5, 0)


def test_eval_coalescing_preserves_negatives_and_mixed_optional_inputs():
    from tgengine.engine.eval import _coalesce_pairs

    def batch(n, neg):
        rows = torch.arange(n)
        return RawBatch(rows, rows + 1, rows.double(), neg=rows + neg)

    one, two, three = batch(2, 7), batch(1, 5), batch(1, 4)
    combined, = _coalesce_pairs([one, two, three], 4)
    assert combined.neg.tolist() == [7, 8, 5, 4]
    three.neg_src = three.src
    assert [id(b) for b in _coalesce_pairs([one, two, three], 4)] == [id(one), id(two), id(three)]


@pytest.mark.parametrize("device", devices)
def test_snapshot_restores_both_empty_and_populated_overflow(device):
    graph = TemporalGraph(4, edge_feat_dim=0, device=device)
    src = torch.tensor([0], device=device)
    times = torch.tensor([1.0], dtype=torch.float64, device=device)
    graph.advance(src, src + 1, times)
    initial = graph.snapshot()
    assert initial.overflow_ids is None
    graph.advance(src, src + 2, times + 1)
    updated = graph.snapshot()
    graph.advance(src, src + 3, times + 2)
    for snapshot, expected in [(initial, [1]), (updated, [1, 2]), (initial, [1])]:
        graph.restore(snapshot)
        found = graph.recent(src, times + 5, 4)
        assert found.neighbor_ids[found.mask].tolist() == expected
        assert graph.num_edges == len(expected)


@pytest.mark.parametrize("family", ["tgbl-sample", "tgbseq-sample"])
def test_tabular_projection_keeps_splits_and_fixed_negatives(family, tmp_path):
    import numpy as np
    from tgengine.core.dataset import load_dataset

    folder = tmp_path / family
    folder.mkdir()
    if family.startswith("tgbseq"):
        lines = ["user,item,time,split,attribute"]
        lines.extend(f"{i % 4},{4+i % 4},{i},{min(2, i // 10)},{i+2}" for i in range(23))
        (folder / "sample.csv").write_text("\n".join(lines))
        np.save(folder / "sample_test_ns.npy", np.ones((3, 2), dtype=np.int64))
    else:
        lines = ["source,destination,timestamp,features"]
        lines.extend(f"{i % 4},{4+i % 4},{i},{i+2},{i+3}" for i in range(23))
        (folder / "sample_edgelist.csv").write_text("\n".join(lines))
    full = load_dataset(family, tmp_path)
    thin = load_dataset(family, tmp_path, load_features=False)
    assert full.edge_feat is not None and thin.edge_feat is None
    assert (full.train_end, full.val_end) == (thin.train_end, thin.val_end)
    for name in ("src", "dst", "time"):
        assert torch.equal(getattr(full, name), getattr(thin, name))
    if family.startswith("tgbseq"):
        assert torch.equal(thin.test_neg_candidates, full.test_neg_candidates)


@pytest.mark.parametrize("device", devices)
def test_overflow_batched_wrap_with_negative_timestamps(device):
    graph = TemporalGraph(6, edge_feat_dim=0, overflow_size=2, device=device)
    graph.freeze_csr()
    src = torch.tensor([0, 1, 0, 1, 0, 1], device=device)
    dst = torch.tensor([2, 2, 3, 3, 4, 5], device=device)
    times = torch.arange(-6, 0, device=device, dtype=torch.float64)
    graph.advance(src, dst, times)
    graph.advance(src[:0], dst[:0], times[:0])
    result = graph.recent(torch.tensor([0, 1], device=device), torch.zeros(2, device=device), 3)
    assert result.neighbor_ids.tolist() == [[-1, 3, 4], [-1, 3, 5]]
    assert result.timestamps.tolist() == [[0, -4, -2], [0, -3, -1]]

    same_time = torch.ones(1, device=device, dtype=torch.float64)
    for node in (1, 2, 3):
        graph.advance(src[:1], torch.tensor([node], device=device), same_time)
    tied = graph.recent(src[:1], same_time + 1, 1)
    assert tied.neighbor_ids.item() == 3
