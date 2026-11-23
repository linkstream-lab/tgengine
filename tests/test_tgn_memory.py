import torch

from tgengine.core.batch import NeighborData, PreparedBatch
from tgengine.models.tgn import TGN
from tgengine.nn.seq_encoder import GRUSeqEncoder


def test_gru_only_encodes_valid_events_in_order():
    encoder = GRUSeqEncoder(4)
    sequence = torch.randn(4, 4, 4, requires_grad=True)
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1], [0, 0, 0, 0]]).bool()
    result = encoder(sequence, mask)
    for row in range(3):
        _, hidden = encoder.rnn(sequence[row, mask[row]].unsqueeze(0))
        torch.testing.assert_close(result[row], hidden[-1, 0])
    assert not result[-1].any()
    result.sum().backward()
    assert not sequence.grad[~mask].any()


def test_next_batch_loss_trains_tgn_message_and_memory():
    torch.manual_seed(7)
    model = TGN(num_nodes=6, d_model=8, d_edge=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    src, dst, neg = torch.tensor([0, 1]), torch.tensor([2, 0]), torch.tensor([3, 4])
    neighbors = NeighborData(dst[:, None], torch.zeros(2, 1), torch.randn(2, 1, 4),
                             torch.ones(2, 1, dtype=torch.bool))
    params = list(model.msg_fn.parameters()) + list(model.memory.updater.parameters())
    for step in range(3):
        times = torch.arange(2, dtype=torch.float) + 2 * step + 1
        batch = PreparedBatch(src, dst, neg, times, neighbors, neighbors, neighbors)
        optimizer.zero_grad()
        model(batch).loss.backward()
        if step == 2:
            before = [p.detach().clone() for p in params]
            assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
                       for p in params)
        optimizer.step()
        model.evolve(src, dst, times, torch.randn(2, 4))
        assert model.memory.last_times(src[:1]).item() == times[-1]
    assert all(not torch.equal(old, p) for old, p in zip(before, params))
    model.reset_epoch_state()
    assert not model.memory.read(src).any()
    assert not model.memory.read(src).requires_grad
