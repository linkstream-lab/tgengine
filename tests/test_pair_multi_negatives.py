from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from tgengine.core.batch import NeighborData, PreparedBatch
from tgengine.models.dygformer import DyGFormer
from tgengine.models.freedyg import FreeDyG


@pytest.fixture(params=["dygformer", "freedyg"])
def case(request):
    torch.manual_seed(247)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    features = torch.randn(8, 4)
    if request.param == "dygformer":
        model = DyGFormer(d_edge=4, d_time=4, d_channel=4, d_model=4, patch_size=3, K=4,
                          dropout=0., n_layers=1, node_feat=features)
    else:
        model = FreeDyG(d_edge=4, d_time=4, d_nif=4, d_model=4, K=4,
                        dropout=0., num_layers=1, node_raw_features=features)

    def history(rows):
        ids = torch.tensor(rows, dtype=torch.int32, device=device)
        return NeighborData(ids, torch.rand(ids.shape, dtype=torch.float64, device=device),
                            torch.randn(*ids.shape, 4, device=device), ids >= 0)

    left = history([[0, 1, 1, -1], [3, 3, 7, 4]])
    right = history([[0, 2, 5, 5], [1, 2, -1, -1]])
    negatives = history([[0, 0, 1, 2], [1, 1, 7, 6], [2, 3, -1, -1],
                         [3, 7, 7, 4], [1, 5, 5, -1], [2, 2, 7, 7]])
    batch = PreparedBatch(torch.tensor([1, 7], device=device), torch.tensor([2, 2], device=device),
                          torch.tensor([[1, 6, 2], [7, 5, 2]], device=device),
                          torch.tensor([2., 3.], device=device), left, right, negatives)
    return model.to(device), batch


def _single_column(batch, column):
    positions = torch.arange(batch.batch_size, device=batch.device) * batch.neg.size(1) + column
    history = batch.neg_neighbors
    return replace(batch, neg=batch.neg[:, column], neg_neighbors=NeighborData(
        history.neighbor_ids[positions], history.timestamps[positions],
        history.edge_feats[positions], history.mask[positions],
    ))


@pytest.mark.parametrize("different_ids", [False, True])
@pytest.mark.parametrize("different_history", [False, True])
def test_multi_negative_scores_and_gradients_match_separate_pairs(case, different_ids, different_history):
    model, batch = case
    if different_ids:
        batch.neg_src = batch.src.new_tensor([3, 2])
    if different_history:
        batch.neg_src_neighbors = batch.dst_neighbors
    reference = deepcopy(model)
    columns = [reference(_single_column(batch, j)) for j in range(batch.neg.size(1))]
    expected_loss = torch.stack([output.loss for output in columns]).mean()
    expected_loss.backward()

    pair_sizes = []
    counter = model.co_enc if isinstance(model, DyGFormer) else model.nif_enc
    pair_hook = counter.register_forward_pre_hook(lambda module, args: pair_sizes.append(args[0].size(0)))
    projection_sizes = []
    edge_hook = model.proj_edge.register_forward_pre_hook(
        lambda module, args: projection_sizes.append(args[0].size(0))
    )
    actual = model(batch)
    pair_hook.remove()
    edge_hook.remove()

    assert pair_sizes == [batch.batch_size, batch.neg.numel()]
    projected_left_again = different_history or (different_ids and isinstance(model, DyGFormer))
    assert projection_sizes == [batch.batch_size] * (2 + projected_left_again) + [batch.neg.numel()]
    torch.testing.assert_close(actual.pos_score, columns[0].pos_score)
    torch.testing.assert_close(actual.neg_score, torch.stack([output.neg_score for output in columns], dim=1))
    torch.testing.assert_close(actual.loss, expected_loss)
    actual.loss.backward()
    for param, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param.grad, expected.grad, atol=1e-6, rtol=1e-5)


def test_one_negative_column_preserves_existing_scores_and_loss(case):
    model, batch = case
    single = _single_column(batch, 0)
    matrix = replace(single, neg=single.neg.unsqueeze(1))
    expected = model(single)
    actual = model(matrix)
    torch.testing.assert_close(actual.pos_score, expected.pos_score, atol=0, rtol=0)
    torch.testing.assert_close(actual.neg_score, expected.neg_score.unsqueeze(1), atol=0, rtol=0)
    torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)
