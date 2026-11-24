from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from tgengine.core.batch import NeighborData, PreparedBatch
from tgengine.models.dygmamba import DyGMamba
from tgengine.models.graphmixer import GraphMixer
from tgengine.models.tgn import TGN


def _batch(num_negatives, device="cpu"):
    generator = torch.Generator(device=device).manual_seed(23)
    num_nodes, size, k, width = 12, 3, 4, 5

    def nodes(shape):
        return torch.randint(num_nodes, shape, device=device, generator=generator)

    def history(rows):
        mask = torch.rand((rows, k), device=device, generator=generator) > 0.2
        return NeighborData(
            nodes((rows, k)).masked_fill(~mask, -1),
            torch.rand((rows, k), device=device, generator=generator).double() * 9,
            torch.randn((rows, k, width), device=device, generator=generator),
            mask,
        )

    return PreparedBatch(
        nodes((size,)), nodes((size,)), nodes((size, num_negatives)),
        torch.arange(size, device=device, dtype=torch.float64) * 3 + 10,
        history(size), history(size), history(size * num_negatives),
    )


def _one_negative(batch, column):
    rows = torch.arange(batch.batch_size, device=batch.device) * batch.neg.size(1) + column
    history = batch.neg_neighbors
    return replace(
        batch, neg=batch.neg[:, column],
        neg_neighbors=NeighborData(
            history.neighbor_ids[rows], history.timestamps[rows],
            history.edge_feats[rows], history.mask[rows],
        ),
    )


@pytest.mark.parametrize("model_name", ("dygmamba", "graphmixer", "tgn"))
@pytest.mark.parametrize("num_negatives", (1, 3))
def test_multi_negative_scores_loss_and_gradients(model_name, num_negatives, monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    torch.manual_seed(11)
    if model_name == "dygmamba":
        model = DyGMamba(d_model=8, d_edge=5, n_layers=1, K=4)
        encoded = model.encoder
    elif model_name == "graphmixer":
        model = GraphMixer(
            d_model=8, d_edge=5, d_time=4, K=4, dropout=0, node_raw_features=torch.randn(12, 3),
        )
        encoded = model.output_layer
    else:
        model = TGN(num_nodes=12, d_model=8, d_edge=5, K=4)
        model.memory.memory.copy_(torch.randn_like(model.memory.memory))
        encoded = model.encoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    batch = _batch(num_negatives, device)
    encoded_sizes = []
    hook = encoded.register_forward_pre_hook(lambda _, args: encoded_sizes.append(args[0].size(0)))
    try:
        actual = model(batch)
    finally:
        hook.remove()
    assert encoded_sizes == [batch.batch_size, batch.batch_size, batch.neg.numel()]

    singleton = [model(_one_negative(batch, col)) for col in range(num_negatives)]
    positives = singleton[0].pos_score
    negatives = torch.stack([output.neg_score for output in singleton], dim=1)
    torch.testing.assert_close(actual.pos_score, positives)
    torch.testing.assert_close(actual.neg_score, negatives)

    pos_loss = F.softplus(-positives)
    neg_loss = F.softplus(negatives)
    if model_name == "graphmixer":
        loss = (pos_loss.sum() + neg_loss.sum()) / (positives.numel() + negatives.numel())
    else:
        loss = pos_loss.mean() + neg_loss.mean()
    torch.testing.assert_close(actual.loss, loss)

    params = tuple(p for p in model.parameters() if p.requires_grad)
    actual_grad = torch.autograd.grad(actual.loss, params, allow_unused=True)
    expected_grad = torch.autograd.grad(loss, params, allow_unused=True)
    for actual_param, expected_param in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual_param, expected_param)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mamba_batches_positive_and_negative_endpoint_histories():
    model = DyGMamba(d_model=16, d_edge=5, n_layers=1, K=4, batch_endpoints=True).cuda().eval()
    if not model.encoder._has_mamba:
        pytest.skip("requires the Mamba fast path")

    batch = _batch(3, "cuda")
    encoded_sizes = []
    hook = model.encoder.register_forward_pre_hook(lambda _, args: encoded_sizes.append(args[0].size(0)))
    with torch.no_grad():
        try:
            actual = model(batch)
        finally:
            hook.remove()
        assert encoded_sizes == [2 * batch.batch_size + batch.neg.numel()]

        model.batch_endpoints = False
        separate = model(batch)
    torch.testing.assert_close(actual.pos_score, separate.pos_score)
    torch.testing.assert_close(actual.neg_score, separate.neg_score)
    torch.testing.assert_close(actual.loss, separate.loss)


def test_link_prediction_head_pairs_each_negative_source():
    from tgengine.tasks.link_pred import LinkPredHead

    device = "cuda" if torch.cuda.is_available() else "cpu"
    src, dst = torch.randn(2, 4, 3, device=device)
    neg, paired = torch.randn(2, 4, 2, 3, device=device)
    head = LinkPredHead()
    shared = head(src, src_emb=src, dst_emb=dst, neg_emb=neg)
    specific = head(src, src_emb=src, dst_emb=dst, neg_emb=neg, neg_src_emb=paired)
    torch.testing.assert_close(shared.neg_score, (src[:, None] * neg).sum(-1))
    torch.testing.assert_close(specific.neg_score, (paired * neg).sum(-1))
