import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.modules import module as nn_module


_LINEAR_FORWARD = nn.Linear.forward


def _requires_module_call(linear: nn.Linear) -> bool:
    return (
        type(linear) is not nn.Linear
        or getattr(linear, "_compiled_call_impl", None) is not None
        or getattr(linear.forward, "__func__", None) is not _LINEAR_FORWARD
        or bool(
            linear._forward_pre_hooks or linear._forward_hooks
            or linear._backward_pre_hooks or linear._backward_hooks
            or nn_module._global_forward_pre_hooks or nn_module._global_forward_hooks
            or nn_module._global_backward_pre_hooks or nn_module._global_backward_hooks
        )
    )


def project_edge_time(
    linear: nn.Linear,
    edges: Tensor,
    time: Tensor,
    compact_edge_width: int | None,
) -> Tensor:
    """Project ordered edge columns and time with the original full-width weights."""
    logical_width = linear.in_features - time.shape[-1]
    if edges.shape[-1] == logical_width:
        return linear(torch.cat((edges, time), dim=-1))
    if compact_edge_width is None or edges.shape[-1] != compact_edge_width or not (
        0 < compact_edge_width < logical_width
    ):
        raise ValueError(f"Expected {logical_width} edge columns or trusted compact edge features")
    if _requires_module_call(linear):
        padded = F.pad(edges, (0, logical_width - compact_edge_width))
        return linear(torch.cat((padded, time), dim=-1))

    # The loader's omitted suffix was zero padding. Time weights keep their original offsets.
    weight = torch.cat((linear.weight[:, :compact_edge_width], linear.weight[:, logical_width:]), dim=1)
    return F.linear(torch.cat((edges, time), dim=-1), weight, linear.bias)
