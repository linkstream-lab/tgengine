"""Replay fixed-shape CUDA training steps on a frozen temporal graph."""

from dataclasses import replace

import torch

from tgengine.core.batch import RawBatch


def train_epoch_replay(engine, batches: list[RawBatch]) -> float:
    device = engine.graph.device
    stream = torch.cuda.Stream(device=device)
    total = torch.zeros((), dtype=torch.float64, device=device)
    graph = None
    static = None

    def train_batch(raw):
        prepared = engine.pipeline.prepare(raw)
        engine.optimizer.zero_grad(set_to_none=True)
        loss = engine.model(prepared).loss
        engine._backward_step(loss)
        total.add_(loss.detach())

    with torch.cuda.device(device):
        main = torch.cuda.current_stream()
        for raw in batches:
            raw.neg = engine.neg_strategy.sample(raw.src, raw.dst, raw.time, engine.graph, raw.edge_indices)
            tensors = {k: t for k, t in vars(raw).items() if t is not None}
            if static is None:
                buffers = {k: t.clone() for k, t in tensors.items()}
                static = replace(raw, **buffers)
                signature = {k: (t.shape, t.dtype, t.device) for k, t in buffers.items()}
                # The first real step initializes optimizer state and library handles on the capture stream.
                stream.wait_stream(main)
                with torch.cuda.stream(stream):
                    train_batch(static)
                main.wait_stream(stream)
            elif signature == {k: (t.shape, t.dtype, t.device) for k, t in tensors.items()}:
                for k, t in tensors.items():
                    buffers[k].copy_(t)
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        train_batch(static)
                graph.replay()
            else:
                # An eager backward replaces parameter.grad buffers referenced by the capture.
                graph = None
                train_batch(raw)
            engine._raw_model.evolve(raw.src, raw.dst, raw.time, raw.edge_feat)
            if hasattr(engine.neg_strategy, "update"):
                engine.neg_strategy.update(raw.src, raw.dst)
    return total.item()
