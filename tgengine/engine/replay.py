"""Replay fixed-shape CUDA training steps on a frozen temporal graph."""

from dataclasses import dataclass, replace
from math import ceil

import torch
from torch.optim import optimizer as optimizer_module

from tgengine.core.batch import NeighborData, RawBatch


@dataclass
class _ReplayRoute:
    raw: RawBatch
    signature: dict
    selection: torch.Tensor | None
    graph: torch.cuda.CUDAGraph | None = None
    gradients: tuple = ()


def _sample_negative(engine, raw):
    return engine.neg_strategy.sample(raw.src, raw.dst, raw.time, engine.graph, raw.edge_indices)


def _sample(engine, raw):
    raw.neg = _sample_negative(engine, raw)
    return raw


def _compaction_batches(engine, batches):
    batch_size = engine.config.batch_size
    rows = 3 * batch_size
    aligned = {8 * ceil(rows * fraction / 8) for fraction in (0.75, 0.9)}
    capacities = sorted(capacity for capacity in aligned if 0 < capacity < rows)
    if not capacities:
        for raw in batches:
            yield _sample(engine, raw), None
        return

    for first in range(0, len(batches), 96):
        group = [replace(raw, neg=_sample_negative(engine, raw)) for raw in batches[first:first + 96]]
        full = [
            (index, raw) for index, raw in enumerate(group)
            if raw.batch_size == batch_size and raw.neg_src is None
        ]
        selected = {}
        if full:
            nodes = torch.stack([torch.cat((raw.src, raw.dst, raw.neg)) for _, raw in full])
            times = torch.stack([raw.time.repeat(3) for _, raw in full])
            live = engine.graph.has_history(nodes, times)
            selection = live.to(torch.int32).argsort(dim=1, descending=True, stable=True)
            counts = live.sum(dim=1).tolist()
            for (index, _), count, indices in zip(full, counts, selection.unbind(), strict=True):
                for capacity in capacities:
                    if count <= capacity:
                        selected[index] = indices[:capacity]
                        break
        for index, raw in enumerate(group):
            yield raw, selected.get(index)


def _has_execution_hooks(engine):
    module_hooks = torch.nn.modules.module
    if any(getattr(module_hooks, name, None) for name in (
        "_global_forward_pre_hooks", "_global_forward_hooks",
        "_global_backward_pre_hooks", "_global_backward_hooks",
    )):
        return True
    if any(
        module._forward_pre_hooks or module._forward_hooks
        or module._backward_pre_hooks or module._backward_hooks
        for module in engine.model.modules()
    ):
        return True
    return any(
        getattr(param, "_backward_hooks", None) or getattr(param, "_post_accumulate_grad_hooks", None)
        for param in engine.model.parameters()
    ) or any(
        getattr(owner, name, None)
        for owner, names in (
            (engine.optimizer, ("_optimizer_step_pre_hooks", "_optimizer_step_post_hooks")),
            (optimizer_module, ("_global_optimizer_pre_hooks", "_global_optimizer_post_hooks")),
        )
        for name in names
    )


def _prepared_tensors(batch, prefix=()):
    for name, value in vars(batch).items():
        path = (*prefix, name)
        if isinstance(value, NeighborData):
            yield from _prepared_tensors(value, path)
        elif value is not None:
            yield path, value


def _clone_prepared(batch):
    return replace(batch, **{
        name: _clone_prepared(value) if isinstance(value, NeighborData) else value.clone()
        for name, value in vars(batch).items() if value is not None
    })


class PreparedBatchReplay:
    """Replay one fixed prepared-batch signature, with online sampling outside capture."""

    def __init__(self, engine):
        self.engine = engine
        self.enabled = not _has_execution_hooks(engine)
        self.parameters = tuple(engine.model.parameters())
        self.stream = torch.cuda.Stream(device=engine.graph.device) if self.enabled else None
        self.signature = None
        self.inputs = None
        self.graph = None
        self.loss = None
        self.gradients = ()
        self.gradients_bound = False

    def step(self, index, prepared):
        optimize = self.engine._optimize_batch
        if not self.enabled or prepared.batch_size != self.engine.config.batch_size:
            self.gradients_bound = False
            return optimize(index, prepared)

        tensors = dict(_prepared_tensors(prepared))
        if any(tensor.device != self.stream.device or tensor.requires_grad for tensor in tensors.values()):
            self.gradients_bound = False
            return optimize(index, prepared)
        signature = {
            name: (tensor.shape, tensor.dtype, tensor.stride()) for name, tensor in tensors.items()
        }
        if self.signature is None:
            self.signature = signature
            main = torch.cuda.current_stream(self.stream.device)
            self.stream.wait_stream(main)
            try:
                with torch.cuda.stream(self.stream):
                    loss = optimize(index, prepared)
            finally:
                main.wait_stream(self.stream)
            loss.record_stream(main)
            return loss
        if signature != self.signature:
            self.gradients_bound = False
            return optimize(index, prepared)

        if self.graph is None:
            try:
                static = _clone_prepared(prepared)
            except torch.cuda.OutOfMemoryError:
                self.enabled = False
            if not self.enabled:
                return optimize(index, prepared)
            self.inputs = dict(_prepared_tensors(static))
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.loss = optimize(index, static).detach()
            self.gradients = tuple(param.grad for param in self.parameters)
        else:
            for name, tensor in tensors.items():
                self.inputs[name].copy_(tensor)
            if not self.gradients_bound:
                # The captured optimizer reads the buffers allocated by captured backward.
                for param, gradient in zip(self.parameters, self.gradients, strict=True):
                    param.grad = gradient
        self.graph.replay()
        self.gradients_bound = True
        return self.loss


def train_epoch_replay(engine, batches: list[RawBatch]) -> float:
    device = engine.graph.device
    compact = engine._skip_empty_histories and not _has_execution_hooks(engine)
    parameters = tuple(engine.model.parameters()) if compact else ()
    routes: dict[int | None, _ReplayRoute] = {}
    active = None

    def train_batch(raw, selection=None):
        prepared = engine.pipeline.prepare(raw)
        prepared.history_selection = selection
        engine.optimizer.zero_grad(set_to_none=True)
        loss = engine.model(prepared).loss
        engine._backward_step(loss)
        total.add_(loss.detach())

    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device)
        main = torch.cuda.current_stream()
        total = torch.zeros((), dtype=torch.float64, device=device)
        routed_batches = (
            _compaction_batches(engine, batches) if compact
            else ((_sample(engine, raw), None) for raw in batches)
        )
        for raw, selection in routed_batches:
            key = selection.numel() if selection is not None else None
            route = routes.get(key)
            tensors = {k: t for k, t in vars(raw).items() if t is not None}
            signature = {k: (t.shape, t.dtype, t.device) for k, t in tensors.items()}

            if compact and raw.batch_size != engine.config.batch_size:
                train_batch(raw)
                active = None
            elif route is None:
                static = replace(raw, **{k: t.clone() for k, t in tensors.items()})
                route = routes[key] = _ReplayRoute(
                    static, signature, selection.clone() if selection is not None else None,
                )
                stream.wait_stream(main)
                with torch.cuda.stream(stream):
                    train_batch(route.raw, route.selection)
                main.wait_stream(stream)
                active = None
            elif route.signature != signature:
                if not compact:
                    route.graph = None
                train_batch(raw)
                active = None
            else:
                for name, tensor in tensors.items():
                    getattr(route.raw, name).copy_(tensor)
                if route.selection is not None:
                    route.selection.copy_(selection)
                if route.graph is None:
                    route.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(route.graph, stream=stream):
                        train_batch(route.raw, route.selection)
                    route.gradients = tuple(param.grad for param in parameters)
                elif route is not active:
                    # Each capture owns the gradients read by its captured optimizer step.
                    for param, gradient in zip(parameters, route.gradients, strict=True):
                        param.grad = gradient
                route.graph.replay()
                active = route
            engine._raw_model.evolve(raw.src, raw.dst, raw.time, raw.edge_feat)
            if hasattr(engine.neg_strategy, "update"):
                engine.neg_strategy.update(raw.src, raw.dst)
        return total.item()
