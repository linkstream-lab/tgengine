from dataclasses import replace

import pytest
import torch

from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import IndexedHistory
from tgengine.engine import APEval, Engine, TrainConfig
from tgengine.engine.replay import PreparedBatchReplay
from tgengine.models.graphmixer import GraphMixer
from tgengine.pipeline import DataPipeline
from tgengine.pipeline.negatives import RandomNegative


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")


class TrackingNegative(RandomNegative):
    def __init__(self, num_nodes):
        super().__init__(num_nodes)
        self.events = []

    def sample(self, *args):
        self.events.append("sample")
        return super().sample(*args)

    def update(self, src, dst):
        self.events.append("update")


def make_engine(replay, async_pipeline):
    torch.manual_seed(71)
    rows = torch.arange(49)
    dataset = TemporalDataset(
        rows % 7, (rows + rows // 7 + 1) % 7, rows.double(),
        torch.randn(len(rows), 4), None, 7, len(rows), 41, 45,
    )
    train, full, batches = IndexedHistory.from_dataset(dataset, 4, 4, "cuda", edge_feature_device="cpu")
    model = GraphMixer(d_model=8, d_edge=4, d_time=8, K=3, dropout=0.2)
    return Engine(
        model, train, *batches, TrackingNegative(7), APEval(),
        TrainConfig(device="cuda", batch_size=4, replay_batches=replay, async_pipeline=async_pipeline),
        preloaded_eval_graph=full,
    )


@pytest.mark.parametrize("async_pipeline", [False, True, "auto"])
def test_prepared_replay_matches_eager_and_resumes(tmp_path, monkeypatch, async_pipeline):
    prepare = DataPipeline.prepare

    def prepare_with_optional_field(pipeline, raw):
        prepared = prepare(pipeline, raw)
        if raw.time[0].item() == 8:
            return replace(prepared, node_labels=raw.src)
        return prepared

    monkeypatch.setattr(DataPipeline, "prepare", prepare_with_optional_field)
    replayed = []
    step = PreparedBatchReplay.step

    def track_replay(runner, index, prepared):
        loss = step(runner, index, prepared)
        if runner.gradients_bound:
            replayed.append(index)
        return loss

    monkeypatch.setattr(PreparedBatchReplay, "step", track_replay)
    eager = make_engine(False, async_pipeline)
    replay = make_engine(True, async_pipeline)
    assert replay._prepared_replay_batches
    assert replay._replay_batches
    assert not replay.graph.supports_topology_replay

    def run(engine, seed):
        torch.manual_seed(seed)
        engine.neg_strategy.events.clear()
        loss = engine._train_epoch()
        assert engine.neg_strategy.events == ["sample", "update"] * len(engine.train_batches)
        return loss, torch.cuda.get_rng_state()

    def compare(expected, actual, steps):
        for left, right in zip(expected.model.parameters(), actual.model.parameters(), strict=True):
            torch.testing.assert_close(left, right, rtol=2e-4, atol=2e-5)
            torch.testing.assert_close(left.grad, right.grad, rtol=2e-4, atol=2e-5)
            for key, value in expected.optimizer.state[left].items():
                actual_value = actual.optimizer.state[right][key]
                if key == "step":
                    assert value.item() == actual_value.item() == steps
                else:
                    torch.testing.assert_close(value, actual_value, rtol=2e-4, atol=2e-5)

    loss, rng = run(eager, 52)
    actual_loss, actual_rng = run(replay, 52)
    assert actual_loss == pytest.approx(loss, abs=2e-5)
    assert torch.equal(actual_rng, rng)
    assert replayed == [1, *range(3, 10)]
    compare(eager, replay, 11)

    path = str(tmp_path / "eager.pt")
    eager.save_checkpoint(path)
    restored = make_engine(True, async_pipeline)
    restored.load_checkpoint(path)
    loss, rng = run(eager, 53)
    actual_loss, actual_rng = run(restored, 53)
    assert actual_loss == pytest.approx(loss, abs=2e-5)
    assert torch.equal(actual_rng, rng)
    compare(eager, restored, 22)


def test_prepared_replay_falls_back_for_execution_hooks():
    engine = make_engine(True, False)
    calls = []
    with engine.model.register_forward_hook(lambda *args: calls.append(None)):
        engine._train_epoch()
    assert len(calls) == len(engine.train_batches)


def test_static_allocation_failure_keeps_real_updates(monkeypatch):
    eager = make_engine(False, False)
    replay = make_engine(True, False)

    def unavailable(batch):
        raise torch.cuda.OutOfMemoryError("static input allocation")

    monkeypatch.setattr("tgengine.engine.replay._clone_prepared", unavailable)
    torch.manual_seed(71)
    expected = eager._train_epoch()
    torch.manual_seed(71)
    assert replay._train_epoch() == pytest.approx(expected, abs=2e-5)
    for left, right in zip(eager.model.parameters(), replay.model.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=2e-4, atol=2e-5)
        if left not in eager.optimizer.state:
            assert right not in replay.optimizer.state
        else:
            assert replay.optimizer.state[right]["step"].item() == len(replay.train_batches)
