import pytest
import torch

from tgengine.core.batch import RawBatch
from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import IndexedHistory
from tgengine.engine import APEval, Engine, TrainConfig
from tgengine.models.dygmamba import DyGMamba
from tgengine.pipeline.negatives import RandomNegative

MODES = ("mixed", "full", "empty", "medium", "full", "medium", "mixed", "tail", "full", "medium", "empty")
BATCH_SIZE = 32
TIME_START = 10
ATOL = 2e-5
RTOL = 2e-4


def make_graph(k):
    ids = torch.arange(BATCH_SIZE)
    copies = k // 2
    src = ids.repeat(copies)
    dst = ids.roll(1).repeat(copies)
    ts = torch.arange(-copies, 0, dtype=torch.double).repeat_interleave(BATCH_SIZE)
    generator = torch.Generator().manual_seed(77)
    features = torch.randn(src.numel(), 3, generator=generator)
    ds = TemporalDataset(src, dst, ts, features, None, 2 * BATCH_SIZE,
                         src.numel(), src.numel(), src.numel())
    graph, eval_graph, _ = IndexedHistory.from_dataset(ds, BATCH_SIZE, 3, "cuda")
    return graph, eval_graph


def case_batches():
    ids = torch.arange(BATCH_SIZE, device="cuda")
    batches, negatives = [], {}
    for step, mode in enumerate(MODES):
        n = BATCH_SIZE - 3 if mode == "tail" else BATCH_SIZE
        rows = ids[:n]
        nodes = []
        for role in range(3):
            offset = (2 * step + 3 * role) % BATCH_SIZE
            normal = (rows + offset) % BATCH_SIZE
            if mode in ("mixed", "tail"):
                active = (rows + step + role) % 2 == 0
            elif mode == "medium":
                active = normal < 26
            else:
                active = torch.full((n,), mode == "full", device="cuda")
            nodes.append(normal + (~active) * BATCH_SIZE)
        ts = torch.full((n,), TIME_START + step, device="cuda", dtype=torch.float64)
        batches.append(RawBatch(nodes[0], nodes[1], ts))
        negatives[TIME_START + step] = nodes[2]
    return batches, negatives


def make_trace(engine):
    rollout = {}
    batch_outputs = {
        name: torch.zeros((len(MODES), BATCH_SIZE), device="cuda")
        for name in ("pos_score", "neg_score")
    }
    losses = torch.zeros(len(MODES), device="cuda")
    initial_forward = engine.model.forward
    initial_backward = engine._backward_step
    case_id = None
    parameters = dict(engine.model.named_parameters())

    def save(key, row, value):
        if key not in rollout:
            rollout[key] = torch.zeros((len(MODES), *value.shape),
                                       device=value.device, dtype=value.dtype)
        rollout[key].index_copy_(0, row, value.detach().unsqueeze(0))

    def forward(prepared):
        nonlocal case_id
        case_id = prepared.time[:1].long() - TIME_START
        output = initial_forward(prepared)
        losses.index_copy_(0, case_id, output.loss.detach().reshape(1))
        for name, values in batch_outputs.items():
            score = getattr(output, name).detach()
            values[:, :score.numel()].index_copy_(0, case_id, score.unsqueeze(0))
        return output

    def backward(loss):
        initial_backward(loss)
        for name, param in parameters.items():
            if param.grad is not None:
                save((name, "grad"), case_id, param.grad)
            save((name, "parameter"), case_id, param)
            for key, state in engine.optimizer.state.get(param, {}).items():
                save((name, key), case_id, state)

    engine.model.forward = forward
    engine._backward_step = backward
    return batch_outputs, losses, rollout


def train(k, graph, eval_graph, skip_empty_histories):
    torch.manual_seed(11)
    model = DyGMamba(d_model=64, d_edge=172, K=k, batch_endpoints=True)
    model.compact_edge_width = 3
    if not model.encoder._has_mamba:
        pytest.skip("Mamba CUDA dependency unavailable")
    batches, negatives = case_batches()
    strategy = RandomNegative(2 * BATCH_SIZE)
    sample_random = strategy.sample
    sampled = []

    def sample(src, dst, time, graph, edge_indices):
        genuine_negatives = sample_random(src, dst, time, graph, edge_indices)
        query_time = int(time[0].item())
        sampled.append((query_time, genuine_negatives))
        return negatives[query_time]

    strategy.sample = sample
    engine = Engine(
        model, graph, batches, [], [], strategy, APEval(),
        TrainConfig(device="cuda", replay_batches=True, batch_size=BATCH_SIZE,
                    skip_empty_histories=skip_empty_histories),
        preloaded_eval_graph=eval_graph,
    )
    assert engine._replay_batches
    trace = make_trace(engine)
    encoder_rows = []
    encode_history = model._encode_history

    def record_encoder_rows(timestamps, *args):
        encoder_rows.append(timestamps.shape[0])
        return encode_history(timestamps, *args)

    model._encode_history = record_encoder_rows
    mean_loss = engine._train_epoch()
    torch.cuda.synchronize()
    assert [time for time, _ in sampled] == list(range(TIME_START, TIME_START + len(MODES)))
    return trace, mean_loss, torch.cuda.get_rng_state(), encoder_rows, [x for _, x in sampled]


def assert_close(actual, expected, name, *, exact=False):
    torch.testing.assert_close(actual, expected, atol=0 if exact else ATOL,
                               rtol=0 if exact else RTOL, msg=lambda msg: f"{name}: {msg}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real Mamba CUDA kernels")
@pytest.mark.parametrize("k", [128, 256])
def test_skip_empty_history_replay_preserves_training_and_adam_state(k):
    graph, eval_graph = make_graph(k)
    expected = train(k, graph, eval_graph, skip_empty_histories=False)
    actual = train(k, graph, eval_graph, skip_empty_histories=True)
    expected_trace, expected_mean_loss, expected_rng, expected_rows, expected_samples = expected
    actual_trace, actual_mean_loss, actual_rng, actual_rows, actual_samples = actual
    expected_scores, expected_losses, expected_paths = expected_trace
    actual_scores, actual_losses, actual_paths = actual_trace
    assert set(expected_rows) == {3 * BATCH_SIZE, 3 * (BATCH_SIZE - 3)}
    assert set(actual_rows) == {72, 88, 3 * BATCH_SIZE, 3 * (BATCH_SIZE - 3)}
    for step, (actual_sample, expected_sample) in enumerate(zip(actual_samples, expected_samples, strict=True)):
        assert_close(actual_sample, expected_sample, f"negative sampler step {step}", exact=True)
    for name in expected_scores:
        assert_close(actual_scores[name], expected_scores[name], name)
    assert_close(actual_losses, expected_losses, "per-step losses")
    assert_close(actual_mean_loss, expected_mean_loss, "mean loss")
    assert_close(actual_rng, expected_rng, "CUDA RNG", exact=True)
    assert expected_paths.keys() == actual_paths.keys()
    for key, expected_values in expected_paths.items():
        assert_close(actual_paths[key], expected_values, key, exact=key[1] == "step")
    assert (actual_losses > 0).all()
    empty_step = MODES.index("empty")
    parameter = ("encoder.mamba_layers.0.in_proj.weight", "parameter")
    grad = ("encoder.mamba_layers.0.in_proj.weight", "grad")
    assert torch.count_nonzero(expected_paths[grad][empty_step - 1]) > 0
    assert torch.count_nonzero(actual_paths[grad][empty_step]) == 0
    assert not torch.equal(actual_paths[parameter][empty_step], actual_paths[parameter][empty_step - 1])
    assert len(MODES) == int(actual_paths[(parameter[0], "step")][-1].item())
