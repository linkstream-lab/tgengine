import math

import pytest
import torch

from tgengine.core.batch import RawBatch
from tgengine.core.kernels import HAS_TRITON
from tgengine.core.temporal_graph import TemporalGraph
from tgengine.engine import APEval, Engine, TrainConfig
from tgengine.models.feature_mlp import TemporalFeatureMLP
from tgengine.pipeline.negative_kernels import sample_historical_multi
from tgengine.pipeline.negatives import HistoricalNegative, HistoricalNegPool


def test_multi_historical_uses_only_ingested_history_or_uniform_fallback():
    pool = HistoricalNegPool(12, pool_size=3, device="cpu")
    pool.update(torch.tensor([0, 0, 1]), torch.tensor([5, 6, 7]))
    pool._count[3] = 1
    pool._pool[3, 0] = 12
    sources = torch.tensor([0, 1, 2, 3, -1, 12, 0])
    seen = pool._count.clone()
    history = pool._pool.clone()

    negatives = pool.sample(sources, num_negatives=33)

    assert negatives.shape == (7, 33)
    assert negatives.dtype == torch.long
    assert torch.isin(negatives[[0, 6]], torch.tensor([5, 6])).all()
    assert (negatives[1] == 7).all()
    assert ((negatives >= 0) & (negatives < 12)).all()
    assert pool.sample(sources[:0], num_negatives=3).shape == (0, 3)
    torch.testing.assert_close(pool._count, seen)
    torch.testing.assert_close(pool._pool, history)


def test_single_historical_preserves_rng_and_vector_shape():
    pool = HistoricalNegPool(12, pool_size=3, device="cpu")
    pool.update(torch.tensor([0, 0, 1]), torch.tensor([5, 6, 7]))
    sources = torch.tensor([0, 2, 1, 2, 0])
    with torch.random.fork_rng(devices=[]):
        before = torch.get_rng_state()
        counts = pool._count[sources].clamp(max=3)
        slots = (torch.rand(len(sources)) * counts.float()).long().clamp(max=2)
        expected = pool._pool[sources, slots].long()
        expected[counts == 0] = torch.randint(12, (2,))
        after = torch.get_rng_state()
        torch.set_rng_state(before)

        torch.testing.assert_close(pool.sample(sources, num_negatives=1), expected)
        assert torch.equal(torch.get_rng_state(), after)


@pytest.mark.skipif(not torch.cuda.is_available() or not HAS_TRITON, reason="requires CUDA and Triton")
@pytest.mark.parametrize("num_negatives", [2, 7, 256])
def test_multi_historical_triton_matches_torch_rng_and_noncontiguous_sources(num_negatives):
    pool = HistoricalNegPool(12, pool_size=3, device="cuda")
    pool.update(torch.tensor([0, 0, 1, 1, 1, 1], device="cuda"),
                torch.tensor([5, 6, 7, 8, 9, 10], device="cuda"))
    pool._count[3] = 1
    sources = torch.tensor([0, 0, 2, 0, 3, 0, 1, 0, 12, 0, -1, 0], device="cuda")[::2]
    with torch.random.fork_rng(devices=[sources.device]):
        before = torch.cuda.get_rng_state()
        expected = sample_historical_multi(sources, pool._pool, pool._count, num_negatives, use_triton=False)
        after = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(before)

        torch.testing.assert_close(pool.sample(sources, num_negatives), expected)
        assert torch.equal(torch.cuda.get_rng_state(), after)


@pytest.mark.parametrize("device, async_pipeline", [("cpu", False), ("cuda", True)])
def test_multi_historical_engine_updates_each_batch_once(device, async_pipeline, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    strategy = HistoricalNegative(12, pool_size=4, device=device, num_negatives=3)
    updates = []
    update = strategy.update

    def track_update(src, dst):
        updates.append(src)
        update(src, dst)

    monkeypatch.setattr(strategy, "update", track_update)
    train = [
        RawBatch(torch.tensor([0, 0], device=device), torch.tensor([1, 2], device=device),
                 torch.tensor([float(step), float(step) + 0.5], device=device))
        for step in (1, 2, 3)
    ]
    validation = [RawBatch(torch.tensor([0], device=device), torch.tensor([3], device=device),
                           torch.tensor([4.0], device=device))]
    model = TemporalFeatureMLP(K=2)
    training_shapes = []

    def track_negatives(module, inputs):
        if module.training and torch.is_grad_enabled():
            training_shapes.append(inputs[0].neg.shape)

    model.register_forward_pre_hook(track_negatives)
    engine = Engine(
        model, TemporalGraph(12, edge_feat_dim=0, buffer_size=4, device=device), train, validation, [],
        strategy, APEval(), TrainConfig(device=device, batch_size=2, async_pipeline=async_pipeline),
    )
    assert engine.eval_neg_strategy._pool is strategy._pool
    assert engine.eval_neg_strategy.num_negatives == 1
    assert math.isfinite(engine._train_epoch())
    assert training_shapes == [(2, 3)] * len(train)
    assert len(updates) == len(train)
    assert strategy._pool._count[0].item() == 6
    assert 0 <= engine._evaluate(validation)["ap"] <= 1
    assert len(updates) == len(train)


@pytest.mark.parametrize("options", [{"num_negatives": 0}, {"num_negatives": True}, {"pool_size": 0}])
def test_invalid_historical_configuration(options):
    from tgengine.run import _build_neg_strategy

    with pytest.raises(ValueError, match="positive integer"):
        _build_neg_strategy({"name": "historical", **options}, {"num_nodes": 12}, "cpu")


def test_epoch_restart_discards_later_interactions_for_both_pool_views():
    strategy = HistoricalNegative(8, pool_size=2, device="cpu", num_negatives=3)
    evaluation = strategy.with_num_negatives(1)
    source = torch.tensor([0])
    strategy.update(source, torch.tensor([7]))
    strategy.reset_epoch_state()
    assert evaluation._pool._count[0].item() == 0
    strategy.update(source, torch.tensor([2]))
    assert strategy._pool.sample(source, 32).eq(2).all()
    assert evaluation._pool.sample(source).item() == 2


def test_multi_historical_rejects_invalid_query_metadata():
    pool = HistoricalNegPool(4, pool_size=2, device="cpu")
    for source in (torch.tensor([1.5]), torch.tensor([[1, 2]])):
        with pytest.raises(ValueError, match="reservoir device"):
            pool.sample(source, 2)
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="reservoir device"):
            pool.sample(torch.tensor([0], device="cuda"), 2)
