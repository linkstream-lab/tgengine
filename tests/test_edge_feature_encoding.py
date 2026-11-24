import numpy as np
import pytest
import torch

from tgengine.core.dataset import load_dataset
from tgengine.core.mixed_dataset import MixedDataset
from tgengine.core.batch import RawBatch
from tgengine.core.temporal_graph import TemporalGraph
from tgengine.engine import APEval, Engine, TrainConfig
from tgengine.models.graphmixer import GraphMixer
from tgengine.pipeline.negatives import RandomNegative


@pytest.fixture
def base(tmp_path):
    dataset = tmp_path / "tgbl-encoded"
    dataset.mkdir()
    return dataset


def load(base, **kwargs):
    return load_dataset(base.name, base.parent, edge_feature_dtype="int8",
                        edge_feature_scale=0.5, **kwargs)


def test_csv_encodes_physical_values_in_selected_order(base):
    (base / "edgelist.csv").write_text(
        "src,dst,ts,feature_a,feature_b\n0,1,3,63.5,-64\n0,1,1,-1.25,1.25\n0,1,2,0.75,-0.75\n"
    )
    dataset = load(base, edge_columns=["feature_b", "feature_a"])
    expected = torch.tensor([[2, -2], [-2, 2], [-128, 127]], dtype=torch.int8)
    torch.testing.assert_close(dataset.edge_feat, expected)
    assert dataset.edge_feature_scale == 0.5
    batches = dataset.get_batches("train", batch_size=1, device="cpu")
    torch.testing.assert_close(torch.cat([batch.edge_feat for batch in batches]), expected[:2].float() * 0.5)


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("dtype", [np.int8, np.float32])
@pytest.mark.parametrize("width", [128, 513])
def test_npy_features_keep_physical_width_and_follow_original_csv_rows(base, padded, dtype, width):
    (base / "edgelist.csv").write_text("src,dst,ts\n0,1,3\n1,2,1\n2,3,2\n")
    codes = np.zeros((3, width), dtype=np.int8)
    codes[:, -1] = [127, -128, 5]
    features = codes if dtype == np.int8 else codes.astype(dtype) * 0.5
    if padded:
        features = np.pad(features, ((1, 0), (0, 0)))
    np.save(base / "events_edge.npy", features)

    dataset = load(base)

    assert dataset.edge_feature_scale == 0.5
    assert dataset.edge_feat_dim == width
    torch.testing.assert_close(dataset.edge_feat, torch.from_numpy(codes[[1, 2, 0]]))
    torch.testing.assert_close(dataset.src, torch.tensor([1, 2, 0]))
    if dtype == np.float32:
        raw = load_dataset(base.name, base.parent)
        torch.testing.assert_close(raw.time, dataset.time)
        torch.testing.assert_close(raw.edge_feat[:, :width], dataset.edge_feat.float() * 0.5)


def test_encoding_keeps_physical_width_for_implicitly_selected_csv(base):
    (base / "edgelist.csv").write_text("src,dst,ts,amount\n0,1,1,1.5\n0,1,2,2.5\n")

    dataset = load(base)

    torch.testing.assert_close(dataset.edge_feat, torch.tensor([[3], [5]], dtype=torch.int8))


@pytest.mark.parametrize("value", ["64", "-64.5", "inf", "nan"])
def test_csv_rejects_values_outside_encoding(base, value):
    (base / "edgelist.csv").write_text(f"src,dst,ts,amount\n0,1,1,{value}\n")
    with pytest.raises(ValueError, match="non-finite values or exceed"):
        load(base, edge_columns=["amount"])


@pytest.mark.parametrize("scale", [0, -0.5, float("nan"), float("inf"), True, "0.5"])
def test_int8_requires_valid_scale(base, scale):
    with pytest.raises(ValueError, match="edge_feature_scale"):
        load_dataset(base.name, base.parent, edge_feature_dtype="int8", edge_feature_scale=scale)


def test_mixed_dataset_decodes_each_scale_before_padding(base):
    (base / "edgelist.csv").write_text("src,dst,ts,amount\n0,1,1,1.5\n0,1,2,2.5\n")
    first = load(base, edge_columns=["amount"])
    second = load_dataset(base.name, base.parent, edge_columns=["amount"],
                          edge_feature_dtype="int8", edge_feature_scale=0.25)

    mixed = MixedDataset([first, second], d_edge_target=2)

    torch.testing.assert_close(mixed.edge_feat, torch.tensor([[1.5, 0], [1.5, 0], [2.5, 0], [2.5, 0]]))


def test_dyglib_preserves_code_alignment_in_inductive_replay(tmp_path):
    base = tmp_path / "toy"
    base.mkdir()
    times = np.arange(80, 0, -1)
    (base / "ml_toy.csv").write_text("u,i,ts,idx\n" + "".join(
        f"{time % 10},{10 + time % 10},{time},{time}\n" for time in times
    ))
    np.save(base / "ml_toy.npy", np.arange(81, dtype=np.int8)[:, None])

    dataset = load(base)
    raw = load_dataset(base.name, base.parent)

    torch.testing.assert_close(dataset.edge_feat[:, 0], dataset.time.to(torch.int8))
    torch.testing.assert_close(dataset.time, raw.time)
    torch.testing.assert_close(dataset.src, raw.src)
    held = dataset.inductive_edges
    assert held is not None
    assert held["edge_feature_scale"] == 0.5
    torch.testing.assert_close(held["edge_feat"][:, 0], held["time"].to(torch.int8))
    torch.testing.assert_close(held["time"], raw.inductive_edges["time"])
    torch.testing.assert_close(held["src"], raw.inductive_edges["src"])


def test_tgbseq_preserves_preset_splits_with_encoded_csv(tmp_path):
    base = tmp_path / "tgbseq-toy"
    base.mkdir()
    (base / "toy.csv").write_text(
        "user,item,ts,split,amount\n1,2,5,2,2.5\n1,2,3,0,1.5\n1,2,4,1,2\n1,2,1,0,0.5\n"
    )

    dataset = load(base)
    raw = load_dataset(base.name, base.parent)

    assert (dataset.train_size, dataset.val_size, dataset.test_size) == (2, 1, 1)
    torch.testing.assert_close(dataset.time, raw.time)
    torch.testing.assert_close(dataset.edge_feat[:, 0], torch.tensor([3, 1, 4, 5], dtype=torch.int8))
    torch.testing.assert_close(dataset.edge_feat.float() * 0.5, raw.edge_feat)


def test_legacy_engine_decodes_heldout_codes_during_preload():
    train = RawBatch(torch.tensor([0]), torch.tensor([1]), torch.tensor([1.0], dtype=torch.float64),
                     edge_feat=torch.tensor([[1.5]]))
    held = {
        "src": torch.tensor([2]),
        "dst": torch.tensor([3]),
        "time": torch.tensor([2.0], dtype=torch.float64),
        "edge_feat": torch.tensor([[-5]], dtype=torch.int8),
        "edge_feature_scale": 0.5,
    }
    engine = Engine(
        GraphMixer(d_model=4, d_edge=1, d_time=4, K=2),
        TemporalGraph(4, edge_feat_dim=1, device="cpu"), [train], [], [],
        RandomNegative(4), APEval(), TrainConfig(device="cpu"), inductive_edges=held,
    )

    history = engine._eval_graph.recent(torch.tensor([2]), torch.tensor([3.0], dtype=torch.float64), k=2)

    torch.testing.assert_close(history.edge_feats[history.mask], torch.tensor([[-2.5]]))
