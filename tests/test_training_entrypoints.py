import runpy
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tgengine.core.dataset import TemporalDataset
from tgengine.engine import Engine
from tgengine.run import train_from_config
from tgengine.utils import load_config


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def dataset(monkeypatch):
    ds = TemporalDataset(
        src=torch.tensor([0, 0, 0]), dst=torch.tensor([1, 2, 3]),
        time=torch.tensor([1., 3., 4.], dtype=torch.float64),
        edge_feat=torch.ones(3, 4), node_feat=None, num_nodes=5,
        num_edges=3, train_end=1, val_end=2,
        inductive_edges={"src": torch.tensor([0]), "dst": torch.tensor([4]),
                         "time": torch.tensor([2.]), "edge_feat": torch.ones(1, 4)},
    )
    def load(*args, edge_columns=None, **kwargs):
        if edge_columns is None:
            return ds
        return replace(ds, edge_feat=torch.ones(ds.num_edges, len(edge_columns)), inductive_edges=None)

    monkeypatch.setattr("tgengine.core.dataset.load_dataset", load)
    return ds


def test_train_cli_preserves_config_and_history(monkeypatch, dataset, capsys):
    def check(engine):
        assert engine.config.batch_size == 7
        assert engine.config.result_dir == "results"
        assert engine.model.gather_spec.neighbors.k == 5
        nodes = torch.tensor([0])
        times = torch.tensor([3.], dtype=torch.float64)
        for graph, expected in [(engine.graph, [1]), (engine._eval_graph, [1, 4])]:
            neighbors = graph.recent(nodes, times, 5)
            assert neighbors.neighbor_ids[neighbors.mask].tolist() == expected
        return {"ap": 1.0}

    monkeypatch.setattr(Engine, "train", check)
    monkeypatch.setattr(sys, "argv", [
        "tgengine", "train", str(ROOT / "configs/dygformer/reddit.yaml"), "model.K=5",
        "training.batch_size=7", "training.result_dir=results", "training.device=cpu",
    ])
    runpy.run_module("tgengine", run_name="__main__")
    assert "Train and eval:" in capsys.readouterr().out


@pytest.mark.parametrize("field", ["model.num_heads", "training.epohcs", "data.rooot",
                                   "negative_sampling.strategy", "eval.include_aucc"])
def test_unknown_setting_fails_before_loading(field):
    section, key = field.split(".")
    cfg = {"model": {"name": "dygformer"}, "data": {"dataset": "reddit"},
           "training": {"device": "cpu"}}
    cfg.setdefault(section, {})[key] = 2
    with pytest.raises(ValueError, match=field):
        train_from_config(cfg)


def test_invalid_eval_strategy():
    cfg = {"model": {"name": "dygformer"}, "data": {"dataset": "reddit"},
           "training": {"device": "cpu", "eval_strategy": "evry_n"}}
    with pytest.raises(ValueError, match="training.eval_strategy"):
        train_from_config(cfg)


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*/*.yaml")),
                         ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_shipped_configs(monkeypatch, dataset, path):
    cfg = load_config(path)
    cfg.setdefault("training", {})["device"] = "cpu"

    def check(engine):
        assert engine.model.gather_spec.neighbors.k == cfg["model"]["K"]
        return {"ap": 1.0}
    monkeypatch.setattr(Engine, "train", check)
    assert train_from_config(cfg) == {"ap": 1.0}


def test_quickstart_runs_one_batch(monkeypatch, dataset, tmp_path):
    monkeypatch.setattr(sys, "argv", [
        "quickstart.py", "--device", "cpu", "--epochs", "1", "--result_dir", str(tmp_path),
    ])
    runpy.run_path(str(ROOT / "examples/quickstart.py"), run_name="__main__")
    assert (tmp_path / "result.json").is_file()


@pytest.mark.parametrize("name", ["freedyg", "graphmixer"])
def test_yaml_supplies_node_features(name, dataset, monkeypatch):
    dataset.node_feat = torch.arange(dataset.num_nodes * 3).reshape(-1, 3).float()
    cfg = load_config(ROOT / f"configs/{name}/wikipedia.yaml")
    cfg["training"]["device"] = "cpu"

    def check(engine):
        features = engine.model.node_raw_features
        torch.testing.assert_close(features[1:], dataset.node_feat)
        assert not features[0].any()
        return {}

    monkeypatch.setattr(Engine, "train", check)
    train_from_config(cfg)


@pytest.mark.parametrize("placement", ["cpu", "device"])
def test_edge_feature_placement_without_column_selection(dataset, monkeypatch, placement):
    from tgengine.core.indexed_history import IndexedHistory

    dataset.inductive_edges = None
    cfg = {"model": {"name": "graphmixer", "K": 2},
           "data": {"dataset": "custom", "edge_feature_device": placement},
           "training": {"device": "cpu"}}

    def check(engine):
        assert isinstance(engine.graph, IndexedHistory)
        assert engine.graph.table is engine._eval_graph.table
        torch.testing.assert_close(engine.val_batches[0].edge_feat, dataset.edge_feat[1:2])
        return {}

    monkeypatch.setattr(Engine, "train", check)
    train_from_config(cfg)


def test_invalid_edge_feature_device():
    cfg = {"model": {"name": "dygmamba"}, "data": {"dataset": "custom", "edge_feature_device": "disk"}}
    with pytest.raises(ValueError, match="data.edge_feature_device"):
        train_from_config(cfg)
