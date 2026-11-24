import runpy
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tgengine.__main__ import main as cli_main
from tgengine.core.dataset import TemporalDataset
from tgengine.engine import Engine
from tgengine.run import main as legacy_main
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


@pytest.mark.parametrize("main, prefix, override_flag", [
    (cli_main, ["tgengine", "train"], []),
    (cli_main, ["tgengine", "show-config"], []),
    (legacy_main, ["tgengine.run"], ["--override"]),
])
@pytest.mark.parametrize("config, overrides, message", [
    ("missing/preset", [], "See tgengine list-configs for presets"),
    ("dygformer/uci", ["training..epochs=1"], "invalid dotted key"),
    ("dygformer/uci", ["training=1", "training.epochs=2"], "conflicts with another override"),
])
def test_train_cli_reports_invalid_input(monkeypatch, main, prefix, override_flag,
                                         config, overrides, message):
    args = [*prefix, config, *(override_flag if overrides else []), *overrides]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit, match=message):
        main()


def test_show_config_round_trips_discovered_preset(monkeypatch, tmp_path, capsys):
    from tgengine import run

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["tgengine", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        cli_main()
    assert exit_info.value.code == 0
    assert "show-config" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["tgengine", "list-configs"])
    cli_main()
    preset = "dygformer/uci"
    assert preset in capsys.readouterr().out.splitlines()

    training_inputs = []

    def capture_training(config):
        training_inputs.append(config)
        return {}

    monkeypatch.setattr(run, "train_from_config", capture_training)
    overrides = ["training.epochs=1", "training.lr=5e-4"]
    monkeypatch.setattr(sys, "argv", ["tgengine", "show-config", preset, *overrides])
    cli_main()
    assert not training_inputs

    output = tmp_path / "my-run.yaml"
    output.write_text(capsys.readouterr().out)
    expected = load_config(preset)
    expected["training"].update(epochs=1, lr=0.0005)
    assert load_config(output) == expected

    monkeypatch.setattr(sys, "argv", ["tgengine", "show-config", str(output)])
    cli_main()
    assert capsys.readouterr().out == output.read_text()

    monkeypatch.setattr(sys, "argv", ["tgengine", "train", str(output)])
    cli_main()
    assert training_inputs == [expected]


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


@pytest.mark.parametrize("budget", [True, -1, float("nan"), "256"])
def test_invalid_host_cache_size(budget):
    cfg = {"model": {"name": "graphmixer"},
           "data": {"dataset": "custom", "host_feature_cache_mib": budget}}
    with pytest.raises(ValueError, match="data.host_feature_cache_mib"):
        train_from_config(cfg)


def test_host_cache_rejects_dense_transfer():
    cfg = {"model": {"name": "graphmixer"}, "data": {
        "dataset": "custom", "host_feature_transfer": "dense", "host_feature_cache_mib": 1,
    }}
    with pytest.raises(ValueError, match="requires unique"):
        train_from_config(cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("reserve, expect_cache", [(0, True), (1024, False)])
def test_host_yaml_respects_feature_and_capture_memory(dataset, monkeypatch, reserve, expect_cache):
    cfg = {"model": {"name": "graphmixer", "K": 2, "d_model": 8}, "data": {
        "dataset": "custom", "edge_feature_device": "cpu", "edge_feature_dtype": "float32",
        "host_feature_cache_mib": 1, "training_reserve_gib": reserve,
    }, "training": {"device": "cuda", "batch_size": 2}}

    def check(engine):
        assert engine.graph.host_feature_transfer == "unique"
        assert (engine.graph.host_feature_cache_bytes > 0) == expect_cache
        if not expect_cache:
            assert not engine._prepared_replay_batches
        return {}

    monkeypatch.setattr(Engine, "train", check)
    train_from_config(cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("reserve, expected_device", [(0, "cuda"), (1024, "cpu")])
def test_encoded_yaml_auto_placement(tmp_path, monkeypatch, reserve, expected_device):
    import numpy as np

    from tgengine.run import train_from_yaml

    data = tmp_path / "tgbl-fixture"
    data.mkdir()
    (data / "fixture_edgelist.csv").write_text(
        "src,dst,ts\n0,1,1\n0,2,2\n0,3,3\n0,4,4\n0,1,5\n0,2,6\n0,3,7\n0,4,8\n"
    )
    codes = np.tile(np.array([[2, -1]], dtype=np.int8), (8, 1))
    np.save(data / "fixture_edge.npy", codes)
    cfg = tmp_path / "train.yaml"
    cfg.write_text(
        f"data: {{root: '{tmp_path}', dataset: tgbl-fixture, edge_feature_dtype: int8, "
        f"edge_feature_scale: 0.125, training_reserve_gib: {reserve}}}\n"
        "model: {name: dygmamba, K: 128, d_model: 16, d_edge: 2, n_layers: 1}\n"
        "training: {device: cuda, batch_size: 2}\neval: {name: ap}\n"
    )

    def check(engine):
        graph = engine.graph
        assert graph.table is engine._eval_graph.table
        assert graph.table[3].dtype == torch.int8 and graph.table[3].device.type == expected_device
        assert graph.table[3].shape == (8, 2)
        assert (engine.prefetch_schedule is not None) == (expected_device == "cpu")
        assert engine._raw_model.batch_endpoints
        assert engine._amp_dtype == torch.bfloat16
        assert not engine._replay_batches
        raw = engine.train_batches[0]
        assert raw.edge_feat.cpu().tolist() == [[0.25, -0.125]] * 2
        out = graph.recent(raw.src, raw.time, 2)
        torch.testing.assert_close(out.edge_feats[out.mask], raw.edge_feat[:1])
        return {"ap": 1.0}

    if not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16")
    monkeypatch.setattr(Engine, "train", check)
    assert train_from_yaml(cfg, ["training.amp_dtype=bf16"]) == {"ap": 1.0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_host_transfer_policy_preserves_random_state_and_rejects_poor_savings(monkeypatch):
    from types import SimpleNamespace

    from tgengine.core import kernels
    from tgengine.core.gather_spec import NeighborSpec
    from tgengine.core.indexed_history import EventBatches
    from tgengine.engine.feature_placement import auto_host_transfer

    n = 800
    src = torch.arange(n, device="cuda")
    graph = SimpleNamespace(device=src.device, table=(src, src, src.double(), torch.empty(n, 128, dtype=torch.int8)),
                            _offsets=None, rows=None, counts=None)
    batches = EventBatches(graph.table, 0, n, 200, 128)
    spec = NeighborSpec(k=128)
    shape = (600, 128)
    rows = torch.arange(600 * 128, device=src.device).view(shape)
    mask = torch.ones(shape, device=src.device, dtype=torch.bool)
    monkeypatch.setattr(kernels, "HAS_TRITON", True)
    monkeypatch.setattr(kernels, "indexed_recent", lambda *args: (rows, None, mask))
    state = torch.cuda.get_rng_state()
    assert auto_host_transfer(graph, batches, spec, src) == "dense"
    rows.zero_()
    assert auto_host_transfer(graph, batches, spec, src) == "unique"
    assert torch.equal(state, torch.cuda.get_rng_state())
