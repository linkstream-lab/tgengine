import pytest
import torch

from tgengine.nn.seq_encoder import MambaSeqEncoder


def test_short_scan_cpu_and_state_dict():
    original = MambaSeqEncoder(64, n_layers=1)
    candidate = MambaSeqEncoder(64, n_layers=1, short_scan=True)
    candidate.load_state_dict(original.state_dict(), strict=True)
    seq = torch.randn(3, 32, 64)
    mask = torch.ones(3, 32, dtype=torch.bool)
    torch.testing.assert_close(candidate(seq, mask), original(seq, mask), rtol=0, atol=0)


@pytest.fixture
def short_scan_cuda():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    module = pytest.importorskip("tgengine.nn.short_scan")
    if not module.available():
        pytest.skip("requires the supported Mamba scan ABI")
    return module


def assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)


def test_short_scan_matches_vendor_outputs(short_scan_cuda):
    batch = 17
    torch.manual_seed(18)

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    u = rand(batch, 128, 32)
    delta = rand(128, batch, 32).transpose(0, 1)
    a = -rand(128, 16).abs()
    b = rand(batch, 1, 16, 32)
    c = rand(batch, 1, 16, 32)
    d = rand(128)
    _, z = rand(256, batch, 32).transpose(0, 1).chunk(2, dim=1)
    bias = rand(128)
    operands = (u, delta, a, b, c, d, z, bias)
    expected = short_scan_cuda.mamba_ops.selective_scan_cuda.fwd(*operands, True)
    actual = short_scan_cuda._scan_forward(*operands)
    for proposal, reference in zip(actual, expected, strict=True):
        assert_close(proposal, reference)


@pytest.mark.parametrize(("batch", "strided_parameters"), [(17, False), (3, True)])
def test_short_scan_layer_gradients_and_adam(short_scan_cuda, batch, strided_parameters, monkeypatch):
    torch.manual_seed(23)
    original = MambaSeqEncoder(64, n_layers=1).cuda()
    candidate = MambaSeqEncoder(64, n_layers=1, short_scan=True).cuda()
    candidate.load_state_dict(original.state_dict(), strict=True)
    layer = candidate.mamba_layers[0]
    assert isinstance(layer, short_scan_cuda.ShortScanMamba)

    if strided_parameters:
        layer.D = torch.nn.Parameter(torch.stack((layer.D, layer.D), dim=1)[:, 0])
        bias = layer.dt_proj.bias
        layer.dt_proj.bias = torch.nn.Parameter(torch.stack((bias, bias), dim=1)[:, 0])
        assert layer.D.stride() == layer.dt_proj.bias.stride() == (2,)

    scan = short_scan_cuda._scan_forward
    scan_batches = []

    def record_scan(u, *operands):
        scan_batches.append(u.shape[0])
        return scan(u, *operands)

    monkeypatch.setattr(short_scan_cuda, "_scan_forward", record_scan)
    seq = torch.randn(batch, 32, 64, device="cuda")
    expected_seq = seq.detach().requires_grad_()
    actual_seq = seq.clone().detach().requires_grad_()
    mask = torch.arange(32, device="cuda") >= torch.arange(batch, device="cuda")[:, None]
    expected = original(expected_seq, mask)
    layer_outputs = []
    handle = layer.register_forward_hook(
        lambda layer, inputs, output: layer_outputs.append(output),
    )
    try:
        actual = candidate(actual_seq, mask)
    finally:
        handle.remove()
    assert scan_batches == [batch]
    assert len(layer_outputs) == 1
    assert_close(actual, expected)

    grad = torch.randn_like(expected)
    expected.backward(grad)
    actual.backward(grad)
    assert_close(actual_seq.grad, expected_seq.grad)
    reference_optimizer = torch.optim.Adam(original.parameters(), lr=1e-4, capturable=True)
    candidate_optimizer = torch.optim.Adam(candidate.parameters(), lr=1e-4, capturable=True)
    reference_optimizer.step()
    candidate_optimizer.step()

    for reference, proposal in zip(original.parameters(), candidate.parameters(), strict=True):
        if reference.grad is None:
            assert proposal.grad is None
            continue
        assert_close(proposal.grad, reference.grad)
        assert_close(proposal, reference)
        for field, state in reference_optimizer.state[reference].items():
            assert_close(candidate_optimizer.state[proposal][field], state)


def test_short_scan_training_fallbacks(short_scan_cuda, monkeypatch):
    def unexpected(*args):
        pytest.fail("unsupported call selected short scan")

    candidate = MambaSeqEncoder(64, n_layers=1, short_scan=True).cuda()
    assert isinstance(candidate.mamba_layers[0], short_scan_cuda.ShortScanMamba)
    monkeypatch.setattr(short_scan_cuda, "_project_and_scan", unexpected)

    seq = torch.randn(2, 32, 64, device="cuda")
    mask = torch.ones(2, 32, device="cuda", dtype=torch.bool)
    candidate.eval()(seq, mask)
    candidate.train()
    with torch.no_grad():
        candidate(seq, mask)
    with torch.autocast("cuda", dtype=torch.float16):
        candidate(seq, mask)
    candidate(seq[:, :16], mask[:, :16])
