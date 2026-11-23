from importlib.metadata import PackageNotFoundError, version

import torch
import triton
import triton.language as tl
from einops import rearrange
from triton.language.extra.cuda import libdevice

from mamba_ssm import Mamba
from mamba_ssm.ops import selective_scan_interface as mamba_ops


def available() -> bool:
    # The extension backward is a private ABI tied to this release.
    try:
        supported_version = version("mamba-ssm") == "2.3.2.post1"
    except PackageNotFoundError:
        return False
    return (
        supported_version
        and torch.version.cuda is not None
        and callable(getattr(mamba_ops, "causal_conv1d_fn", None))
        and callable(getattr(getattr(mamba_ops, "selective_scan_cuda", None), "bwd", None))
    )


@triton.jit
def _compose(left_a, left_h, right_a, right_h):
    return right_a * left_a, right_a * left_h + right_h


@triton.jit
def _scan32(
    U, DELTA, A, B, C, D, Z, BIAS, OUT, X, OUT_Z,
    ub: tl.constexpr, ud: tl.constexpr, db: tl.constexpr, dd: tl.constexpr,
    ab: tl.constexpr, an: tl.constexpr, bb: tl.constexpr, bn: tl.constexpr,
    cb: tl.constexpr, cn: tl.constexpr, zb: tl.constexpr, zd: tl.constexpr,
    ob: tl.constexpr, od: tl.constexpr, ozb: tl.constexpr, ozd: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1)
    t = tl.arange(0, 32)
    n = tl.arange(0, 16)
    dt = tl.load(DELTA + b * db + d * dd + t) + tl.load(BIAS + d)
    dt = tl.where(
        dt > 20.0, dt, tl.maximum(dt, 0.0) + libdevice.log1p(tl.exp(-tl.abs(dt))),
    )
    u = tl.load(U + b * ub + d * ud + t)
    z = tl.load(Z + b * zb + d * zd + t)
    a = tl.load(A + d * ab + n * an)
    b_weight = tl.load(B + b * bb + n[:, None] * bn + t[None, :])
    c_weight = tl.load(C + b * cb + n[:, None] * cn + t[None, :])
    transition = tl.exp(a[:, None] * dt[None, :])
    injection = b_weight * (dt * u)[None, :]
    prefix_a, state = tl.associative_scan((transition, injection), 1, _compose)
    out = tl.sum(state * c_weight, 0) + tl.load(D + d) * u
    tl.store(OUT + b * ob + d * od + t, out)
    tl.store(OUT_Z + b * ozb + d * ozd + t, out * (z / (1.0 + tl.exp(-z))))
    x = X + (b * 128 + d) * 32 + 2 * n[:, None]
    last = t[None, :] == 31
    tl.store(x + tl.zeros((16, 32), tl.int32), prefix_a, last)
    tl.store(x + tl.full((16, 32), 1, tl.int32), state, last)


def _scan_forward(u, delta, a, b, c, d, z, bias):
    batch, dim, _ = u.shape
    out = torch.empty_like(delta)
    states = torch.empty((batch, dim, 1, 32), device=u.device, dtype=u.dtype)
    out_z = torch.empty_like(z)
    with torch.cuda.device(u.device):
        _scan32[(batch, dim)](
            u, delta, a, b, c, d, z, bias, out, states, out_z,
            *u.stride()[:2], *delta.stride()[:2], *a.stride(),
            b.stride(0), b.stride(2), c.stride(0), c.stride(2), *z.stride()[:2],
            *out.stride()[:2], *out_z.stride()[:2],
            num_warps=4,
        )
    return out, states, out_z


class _ShortScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, delta, a, b, c, d, z, bias):
        out, states, out_z = _scan_forward(u, delta, a, b, c, d, z, bias)
        ctx.save_for_backward(u, delta, a, b, c, d, z, bias, states, out)
        return out_z

    @staticmethod
    def backward(ctx, dout):
        u, delta, a, b, c, d, z, bias, states, out = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        with torch.cuda.device(u.device):
            du, ddelta, da, db, dc, dd, dbias, dz = mamba_ops.selective_scan_cuda.bwd(
                u, delta, a, b, c, d, z, bias, dout, states, out, None,
                True,  # delta_softplus
                False,  # recompute_out_z
            )
        return du, ddelta, da, db, dc, dd, dz, dbias


def _project_and_scan(layer, hidden_states):
    xz = rearrange(
        layer.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
        "d (b l) -> b d l", l=32,
    )
    if layer.in_proj.bias is not None:
        xz = xz + layer.in_proj.bias[:, None]
    if xz.stride(-1) != 1:
        xz = xz.contiguous()
    x, z = xz.chunk(2, dim=1)
    u = mamba_ops.causal_conv1d_fn(
        x, layer.conv1d.weight.squeeze(1), layer.conv1d.bias, activation=layer.activation,
    )
    x_dbl = layer.x_proj(rearrange(u, "b d l -> (b l) d"))
    dt, b, c = x_dbl.split((layer.dt_rank, layer.d_state, layer.d_state), dim=-1)
    delta = rearrange(layer.dt_proj.weight @ dt.t(), "d (b l) -> b d l", l=32)
    b = rearrange(b, "(b l) n -> b 1 n l", l=32).contiguous()
    c = rearrange(c, "(b l) n -> b 1 n l", l=32).contiguous()
    out_z = _ShortScan.apply(
        u, delta, -torch.exp(layer.A_log.float()), b, c, layer.D.float().contiguous(),
        z, layer.dt_proj.bias.float().contiguous(),
    )
    return layer.out_proj(rearrange(out_z, "b d l -> b l d"))


class ShortScanMamba(Mamba):
    def forward(self, hidden_states, inference_params=None):
        if (
            inference_params is not None or not self.training or not torch.is_grad_enabled()
            or torch.is_autocast_enabled() or not hidden_states.is_cuda
            or hidden_states.dtype != torch.float32 or hidden_states.shape[1:] != (32, 64)
            or hidden_states.shape[0] == 0 or not self.use_fast_path
            or self.d_inner != 128 or self.d_state != 16 or self.d_conv != 4 or self.dt_rank != 4
            or self.activation not in ("silu", "swish")
            or any(
                param.dtype != torch.float32 or param.device != hidden_states.device
                for param in self.parameters()
            )
        ):
            return super().forward(hidden_states, inference_params=inference_params)
        return _project_and_scan(self, hidden_states)
