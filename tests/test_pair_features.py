from collections import Counter
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from tgengine.core import kernels
from tgengine.core.batch import NeighborData, PreparedBatch
from tgengine.models.dygformer import DyGFormer, _CoOccurrenceEncoder
from tgengine.models.freedyg import FreeDyG, _NIFEncoder


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def oracle(left, right, endpoints=None):
    results = [[], []]
    for row, (a, b) in enumerate(zip(left.tolist(), right.tolist())):
        counts_a, counts_b = Counter(a), Counter(b)
        cross_a, cross_b = counts_a.copy(), counts_b.copy()
        if endpoints is not None:
            src, dst = endpoints[0][row].item(), endpoints[1][row].item()
            if src in cross_b:
                cross_a[src] = cross_b[src]
            if dst in cross_a:
                cross_b[dst] = cross_a[dst]
        results[0].append([[counts_a[x], cross_b[x]] if x != -1 else [0, 0] for x in a])
        results[1].append([[cross_a[x], counts_b[x]] if x != -1 else [0, 0] for x in b])
    return tuple(torch.tensor(values, device=left.device, dtype=torch.float32) for values in results)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k,dtype", [(5, torch.int32), (64, torch.int64), (65, torch.int32),
                                     (513, torch.int64)])
def test_per_token_counts(device, k, dtype):
    left = torch.arange(k * 2, device=device, dtype=dtype).view(2, k) % 7
    right = left.flip((1,)) % 4
    if dtype == torch.int64:
        left[:, ::3] += 2**32
    left[:, 2::5] = -1
    right[0, ::3] = -1
    right[1] = -1
    if device == "cuda":
        kernels._ensure_cuda_ext()
    for got, want in zip(kernels.pair_frequencies(left, right), oracle(left, right)):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_counts_for_unequal_and_empty_windows(device):
    a = torch.tensor([[0, 1, 1, -1], [2, 3, 4, 4]], device=device)
    b = torch.tensor([[1, 0], [4, 4]], device=device)
    for got, want in zip(kernels.pair_frequencies(a, b), oracle(a, b)):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
    left, right = kernels.pair_frequencies(a[:, :0], b)
    assert left.shape == (2, 0, 2)
    assert right[..., 0].tolist() == [[0, 0], [0, 0]]
    assert right[..., 1].tolist() == [[1, 1], [2, 2]]


@pytest.mark.parametrize("device", DEVICES)
def test_encoding_rules_for_direct_edges_self_loops_and_padding(device):
    left = torch.tensor([[4, 4, 1, 0, -1], [3, 3, 3, 0, -1], [2, 2, 0, -1, -1]], device=device)
    right = torch.tensor([[0, 1, 1, 1, -1], [3, 0, -1, -1, -1], [0, 0, -1, -1, -1]], device=device)
    src = torch.tensor([1, 3, 2], device=device)
    dst = torch.tensor([4, 3, 2], device=device)
    dyg = _CoOccurrenceEncoder(d_out=3).to(device)
    free = _NIFEncoder(d_out=3).to(device)
    for encoder in (dyg, free):
        with torch.no_grad():
            for parameter in encoder.parameters():
                parameter.fill_(0.5)
        if encoder is free:
            expected = oracle(left, right, (src, dst))
            actual = encoder(left, right, src, dst)
        else:
            expected = oracle(left, right)
            actual = encoder(left, right)
        for ids, counts, value in zip((left, right), expected, actual):
            projected = encoder.proj(counts.unsqueeze(-1)).sum(2)
            if encoder is free:
                projected = projected.masked_fill((ids == -1).unsqueeze(-1), 0)
            torch.testing.assert_close(value, projected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["dygformer", "freedyg"])
@pytest.mark.parametrize("different_src", [False, True])
def test_source_channel_reuse_preserves_gradient(kind, different_src):
    torch.manual_seed(42)
    k = 4

    def history(ids):
        ids = torch.tensor(ids, dtype=torch.int32)
        return NeighborData(ids, torch.rand(2, k).double(), torch.randn(2, k, 4), ids != -1)

    left = history([[3, 2, 0, -1], [5, 3, 0, 1]])
    right = history([[1, 1, 5, 0], [1, 3, -1, -1]])
    other = history([[2, 2, 1, 3], [-1, -1, 1, 2]])
    batch = PreparedBatch(torch.tensor([1, 2]), torch.tensor([2, 3]), torch.tensor([3, 4]),
                          torch.tensor([1., 2.]), left, right, other)
    if different_src:
        batch = replace(batch, neg_src=torch.tensor([2, 5]), neg_src_neighbors=right)
    features = torch.randn(8, 4)
    if kind == "dygformer":
        model = DyGFormer(d_edge=4, d_time=4, d_channel=4, d_model=4, patch_size=3, K=k,
                          dropout=0., n_layers=1, node_feat=features)
    else:
        model = FreeDyG(d_edge=4, d_time=4, d_nif=4, d_model=4, K=k,
                        dropout=0., num_layers=1, node_raw_features=features)
    reference = deepcopy(model)
    neg_left = batch.neg_src_neighbors if different_src else left
    neg_src = batch.neg_src if different_src else batch.src
    if kind == "dygformer":
        def score(l, r, src, dst):
            x, y = reference._encode_pair(reference._endpoint(l, batch.time, src),
                                          reference._endpoint(r, batch.time, dst))
            return reference.decoder(torch.cat((x, y), -1)).squeeze(-1)
    else:
        def score(l, r, src, dst):
            x, y = reference._encode_pair(reference._endpoint(l, batch.time),
                                          reference._endpoint(r, batch.time), src, dst)
            return reference.decoder(x, y)
    pos = score(left, right, batch.src, batch.dst)
    neg = score(neg_left, other, neg_src, batch.neg)
    expected = (F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos))
                + F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg)))
    expected.backward()
    calls = []
    hook = model.proj_edge.register_forward_hook(lambda *args: calls.append(1))
    pairs = []
    counter = model.co_enc if kind == "dygformer" else model.nif_enc
    count_hook = counter.register_forward_pre_hook(lambda module, inputs: pairs.append(inputs))
    output = model(batch)
    hook.remove()
    count_hook.remove()
    assert len(calls) == (4 if different_src else 3)
    for inputs, l, r, src, dst in zip(pairs, (left, neg_left), (right, other),
                                      (batch.src, neg_src), (batch.dst, batch.neg), strict=True):
        if kind == "dygformer":
            assert torch.equal(inputs[0], torch.cat((src[:, None], l.neighbor_ids), 1))
            assert torch.equal(inputs[1], torch.cat((dst[:, None], r.neighbor_ids), 1))
        else:
            for value, wanted in zip(inputs, (l.neighbor_ids, r.neighbor_ids, src, dst), strict=True):
                assert torch.equal(value, wanted)
    output.loss.backward()
    for got, want in ((output.pos_score, pos), (output.neg_score, neg), (output.loss, expected)):
        torch.testing.assert_close(got, want)
    for p, q in zip(model.parameters(), reference.parameters()):
        if p.requires_grad:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5)
