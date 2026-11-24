"""Run bounded CUDA training and validation with a host-resident edge table."""

import argparse
import json
import math
import resource
from time import perf_counter

import torch

from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import IndexedHistory
from tgengine.engine import APEval, Engine, TrainConfig
from tgengine.models.graphmixer import GraphMixer
from tgengine.pipeline.negatives import RandomNegative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", type=int, default=36_000_000)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--neighbors", type=int, default=128)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--async-pipeline", action="store_true")
    parser.add_argument("--require-over-vram", action="store_true")
    args = parser.parse_args()

    edge_bytes = args.edges * args.width * 4
    eval_edges = args.batch_size * args.eval_batches
    train_end = args.edges - 2 * eval_edges
    sizes = (args.width, args.batch_size, args.neighbors, args.steps, args.eval_batches)
    if min(sizes) < 1 or train_end < args.batch_size * (args.steps + 2):
        parser.error("Need positive sizes and enough events for training, validation, and test windows")
    _, total_vram = torch.cuda.mem_get_info()
    if args.require_over_vram and edge_bytes <= total_vram:
        parser.error("The requested edge table must exceed the GPU's total VRAM")

    num_nodes = 4096
    torch.manual_seed(42)
    src = torch.randint(num_nodes, (args.edges,), dtype=torch.int32)
    dst = torch.randint(num_nodes, (args.edges,), dtype=torch.int32)
    times = torch.arange(args.edges, dtype=torch.float64)
    features = torch.full((args.edges, args.width), 0.125)
    features[:, 0].copy_(src)
    ds = TemporalDataset(src, dst, times, features, None, num_nodes, args.edges,
                         train_end, args.edges - eval_edges)

    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    graph, full, batches = IndexedHistory.from_dataset(ds, args.batch_size, args.width, "cuda",
                                                       edge_feature_device="cpu")
    assert graph.table[3] is full.table[3] is features and graph.rows.is_cuda
    torch.cuda.synchronize()
    graph_seconds = perf_counter() - start
    model = GraphMixer(d_model=32, d_edge=args.width, d_time=16, K=args.neighbors, num_layers=1, dropout=0.)
    train = batches[0][-(args.steps + 2):]
    engine = Engine(model, graph, train[:2], batches[1], batches[2], RandomNegative(num_nodes), APEval(),
                    TrainConfig(device="cuda", batch_size=args.batch_size, async_pipeline=args.async_pipeline),
                    preloaded_eval_graph=full)
    engine._train_epoch()
    engine.train_batches = train[2:]
    torch.cuda.synchronize()
    start = perf_counter()
    loss = engine._train_epoch()
    torch.cuda.synchronize()
    train_seconds = perf_counter() - start
    validation = engine._evaluate(engine.val_batches)
    test = engine._evaluate(engine.test_batches)
    if not all(map(math.isfinite, (loss, *validation.values(), *test.values()))):
        raise RuntimeError("Training or evaluation returned a nonfinite result")
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(),
        "edge_feature_rows": args.edges,
        "edge_feature_width": args.width,
        "edge_feature_bytes": edge_bytes,
        "gpu_total_bytes": total_vram,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "host_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "graph_seconds": graph_seconds,
        "async_pipeline": args.async_pipeline,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "neighbors": args.neighbors,
        "training_ms_per_step": train_seconds * 1000 / args.steps,
        "training_loss": loss,
        "validation": validation,
        "test": test,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
