import pytest
import torch

from tgengine.core import kernels
from tgengine.core.batch import RawBatch
from tgengine.core.temporal_graph import TemporalGraph
from tgengine.engine import APEval, Engine, TrainConfig
from tgengine.models.dygformer import DyGFormer
from tgengine.models.graphmixer import GraphMixer
from tgengine.pipeline.negatives import RandomNegative


@pytest.mark.skipif(not torch.cuda.is_available() or not kernels.HAS_TRITON, reason="CUDA graph replay")
@pytest.mark.parametrize("model_type", [DyGFormer, GraphMixer])
def test_feature_replay_matches_training_with_dropout_and_shape_changes(model_type):
    def make_engine(replay):
        torch.manual_seed(71)
        batches = []
        for i, size in enumerate([6, 6, 6, 3, 6, 6]):
            src = torch.arange(size, device="cuda")
            dst = (src + i + 1) % 9
            times = torch.full((size,), float(i + 1), device="cuda", dtype=torch.float64)
            features = torch.randn(size, 8, device="cuda")
            batches.append(RawBatch(src, dst, times, features))
        model = model_type(d_model=8, d_edge=8, d_time=8, K=5, dropout=0.1)
        return Engine(model, TemporalGraph(9, edge_feat_dim=8, device="cuda"),
                      batches, batches[:1], batches[-1:], RandomNegative(9), APEval(),
                      TrainConfig(device="cuda", replay_batches=replay))

    def run(engine):
        torch.manual_seed(51)
        loss = engine._train_epoch()
        state = torch.cuda.get_rng_state()
        engine.model.eval()
        with torch.no_grad():
            output = engine.model(engine.pipeline.prepare(engine.train_batches[-1]))
        return loss, state, output

    eager, replay = make_engine(False), make_engine(True)
    assert replay._replay_batches
    loss, rng, scores = run(eager)
    actual, replay_rng, replay_scores = run(replay)
    assert actual == pytest.approx(loss, abs=2e-5)
    assert torch.equal(rng, replay_rng)
    for a, b in zip(eager.train_batches, replay.train_batches):
        torch.testing.assert_close(a.neg, b.neg, rtol=0, atol=0)
    for name in ("pos_score", "neg_score"):
        torch.testing.assert_close(getattr(scores, name), getattr(replay_scores, name), rtol=2e-4, atol=2e-5)
    for p, q in zip(eager.model.parameters(), replay.model.parameters()):
        torch.testing.assert_close(p, q, rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=2e-5)
        for key, expected in eager.optimizer.state[p].items():
            actual_state = replay.optimizer.state[q][key]
            if key == "step":
                assert expected.item() == actual_state.item() == len(eager.train_batches)
            else:
                torch.testing.assert_close(actual_state, expected, rtol=2e-4, atol=2e-5)
