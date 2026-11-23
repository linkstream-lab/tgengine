from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from tgengine.core.batch import NeighborData, PreparedBatch
from tgengine.engine import Engine
from tgengine.models.dygmamba import DyGMamba
from tgengine.nn.edge_time_projection import project_edge_time
from tgengine.run import train_from_config


def test_compact_projection_preserves_adam_and_full_width_calls():
    torch.manual_seed(11)
    original = torch.nn.Linear(9, 4)
    compact = deepcopy(original)
    opt_original = torch.optim.Adam(original.parameters())
    opt_compact = torch.optim.Adam(compact.parameters())
    populated = torch.randn(7, 9)
    for linear, opt in ((original, opt_original), (compact, opt_compact)):
        linear(populated).square().mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    previous = compact.weight[:, 2:6].detach().clone()

    edges = torch.randn(3, 5, 2)
    full_edges = F.pad(edges, (0, 4))
    original_time = torch.randn(3, 5, 3, requires_grad=True)
    compact_time = original_time.detach().requires_grad_()
    expected = original(torch.cat((full_edges, original_time), dim=-1))
    actual = project_edge_time(compact, edges, compact_time, 2)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        project_edge_time(compact, full_edges, compact_time, 2), expected, atol=0, rtol=0,
    )
    with pytest.raises(ValueError, match="Expected 6 edge columns"):
        project_edge_time(compact, edges, compact_time, None)

    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    actual.backward(upstream)
    torch.testing.assert_close(compact_time.grad, original_time.grad)
    torch.testing.assert_close(compact.weight.grad[:, 2:6], torch.zeros_like(previous), atol=0, rtol=0)
    opt_original.step()
    opt_compact.step()
    assert not torch.equal(compact.weight[:, 2:6], previous)
    for reference, candidate in zip(original.parameters(), compact.parameters(), strict=True):
        torch.testing.assert_close(candidate.grad, reference.grad)
        torch.testing.assert_close(candidate, reference)
        for name, value in opt_original.state[reference].items():
            torch.testing.assert_close(opt_compact.state[candidate][name], value)


@pytest.mark.parametrize("global_hook", [False, True])
def test_compact_projection_hooks_receive_full_width(global_hook):
    linear = torch.nn.Linear(9, 4)
    edges = torch.randn(3, 5, 2)
    time = torch.randn(3, 5, 3)
    full = torch.cat((F.pad(edges, (0, 4)), time), dim=-1)
    expected = linear(full)
    seen = []

    def hooked(module, inputs, output):
        assert module is linear
        seen.append(inputs[0])
        return output + 2

    register = (
        torch.nn.modules.module.register_module_forward_hook if global_hook else linear.register_forward_hook
    )
    with register(hooked):
        actual = project_edge_time(linear, edges, time, 2)
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], full, atol=0, rtol=0)
    torch.testing.assert_close(actual, expected + 2, atol=0, rtol=0)


def test_compact_projection_preserves_custom_linear():
    class CustomLinear(torch.nn.Linear):
        def forward(self, inputs):
            assert inputs.shape[-1] == 9
            return super().forward(inputs) - 1

    linear = CustomLinear(9, 4)
    edges = torch.randn(3, 5, 2)
    time = torch.randn(3, 5, 3)
    full = torch.cat((F.pad(edges, (0, 4)), time), dim=-1)
    torch.testing.assert_close(project_edge_time(linear, edges, time, 2), linear(full), atol=0, rtol=0)


@pytest.fixture
def selected_config(tmp_path):
    dataset = tmp_path / "tgbl-local"
    dataset.mkdir()
    rows = [f"{i % 3},{(i + 1) % 3},{i + 1},{i},{-i}" for i in range(12)]
    (dataset / "edgelist.csv").write_text("src,dst,ts,words,cycle\n" + "\n".join(rows) + "\n")
    return {
        "data": {"dataset": "tgbl-local", "root": str(tmp_path), "edge_columns": ["cycle", "words"]},
        "model": {"d_model": 8, "d_edge": 6, "K": 4},
        "training": {"device": "cpu", "batch_size": 2},
        "eval": {"name": "ap"},
    }


@pytest.mark.parametrize("name", ["dygmamba", "graphmixer"])
def test_selected_columns_use_compact_model_input(name, selected_config, monkeypatch):
    selected_config["model"]["name"] = name

    def inspect(engine):
        raw = engine.train_batches[1]
        raw.neg = raw.src
        batch = engine.pipeline.prepare(raw)
        width = 2 if selected_config["data"].get("compact_edge_features") else 6
        assert engine.graph.edge_feat_dim == raw.edge_feat.shape[-1] == width
        assert batch.src_neighbors.edge_feats.shape[-1] == width
        engine.model.eval()
        with torch.no_grad():
            return engine.model.state_dict(), engine.model(batch)

    monkeypatch.setattr(Engine, "train", inspect)
    full_state, full_output = train_from_config(selected_config)
    selected_config["data"]["compact_edge_features"] = True
    compact_state, compact_output = train_from_config(selected_config)
    assert full_state.keys() == compact_state.keys()
    for key in full_state:
        torch.testing.assert_close(full_state[key], compact_state[key], atol=0, rtol=0)
    for key in ("pos_score", "neg_score", "loss"):
        torch.testing.assert_close(getattr(compact_output, key), getattr(full_output, key))


def test_compact_projection_requires_selected_columns_and_adequate_width(selected_config):
    selected_config["data"]["compact_edge_features"] = True
    selected_config["model"].update(name="dygmamba", d_edge=1)
    with pytest.raises(ValueError, match="must cover every selected edge column"):
        train_from_config(selected_config)
    del selected_config["data"]["edge_columns"]
    with pytest.raises(ValueError, match="requires edge_columns"):
        train_from_config(selected_config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real Mamba CUDA kernels")
@pytest.mark.parametrize("k", [128, 256])
def test_dygmamba_compact_cuda_training(k):
    torch.manual_seed(42)
    batch_size, physical_width, logical_width = 9, 3, 172
    padded_model = DyGMamba(d_model=64, d_edge=logical_width, K=k, batch_endpoints=True).cuda()
    if not padded_model.encoder._has_mamba:
        pytest.skip("Mamba CUDA dependency unavailable")
    compact_model = deepcopy(padded_model)
    compact_model.compact_edge_width = physical_width

    rows = torch.arange(batch_size, device="cuda")
    slots = torch.arange(k, device="cuda")
    query_times = 1 + rows.to(torch.float64) / 32
    histories = []
    for role in range(3):
        mask = slots[None, :] >= (rows[:, None] + role)
        ids = torch.randint(16, (batch_size, k), device="cuda").masked_fill(~mask, -1)
        timestamps = query_times[:, None] - (k - slots).to(torch.float64) / k
        features = torch.randn(batch_size, k, physical_width, device="cuda")
        histories.append(NeighborData(
            ids, timestamps.masked_fill(~mask, 0), features.masked_fill(~mask.unsqueeze(-1), 0), mask,
        ))
    compact_batch = PreparedBatch(rows, rows + 1, rows + 2, query_times, *histories)
    padded_histories = [
        replace(history, edge_feats=F.pad(history.edge_feats, (0, logical_width - physical_width)))
        for history in histories
    ]
    padded_batch = PreparedBatch(rows, rows + 1, rows + 2, query_times, *padded_histories)
    models = (padded_model, compact_model)
    optimizers = [torch.optim.Adam(model.parameters(), lr=1e-4) for model in models]
    tolerance = {"rtol": 2e-4, "atol": 2e-5}

    for _ in range(2):
        expected = padded_model(padded_batch)
        actual = compact_model(compact_batch)
        for field in ("loss", "pos_score", "neg_score"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), **tolerance)
        expected.loss.backward()
        actual.loss.backward()
        for optimizer in optimizers:
            optimizer.step()
        omitted_gradient = compact_model.feat_proj.weight.grad[:, physical_width:logical_width]
        torch.testing.assert_close(omitted_gradient, torch.zeros_like(omitted_gradient), rtol=0, atol=0)
        for (name, reference), (other_name, candidate) in zip(
            padded_model.named_parameters(), compact_model.named_parameters(), strict=True,
        ):
            assert name == other_name
            torch.testing.assert_close(candidate, reference, **tolerance)
            if reference.grad is None:
                assert candidate.grad is None
                continue
            torch.testing.assert_close(candidate.grad, reference.grad, **tolerance)
            reference_state = optimizers[0].state[reference]
            candidate_state = optimizers[1].state[candidate]
            assert candidate_state.keys() == reference_state.keys()
            for name, value in reference_state.items():
                torch.testing.assert_close(candidate_state[name], value, **tolerance)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
