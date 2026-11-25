"""Compare temporal index placement with identical queries and complete CUDA steps."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from tgengine.core.dataset import load_dataset
from tgengine.core.storage.host_history import HostIndexedHistory
from tgengine.core.storage.indexed_history import IndexedHistory
from tgengine.core.storage.persistent_index import PersistentIndex, write_index
from tgengine.models.graphmixer import GraphMixer
from tgengine.pipeline import DataPipeline
from tgengine.pipeline.async_pipeline import AsyncDataPipeline
from tgengine.pipeline.negatives import NegativeStrategy


class MatchedNegatives(NegativeStrategy):
    def __init__(self, destinations):
        self.destinations = destinations

    def sample(self, src, dst, time, graph, edge_indices=None):
        position = (src.long() * 1_000_003 + dst.long() * 31).remainder(self.destinations.numel())
        return self.destinations[position]


def read_bytes():
    if not Path("/proc/self/io").exists():
        return None
    return int(next(line.split()[1] for line in Path("/proc/self/io").read_text().splitlines()
                    if line.startswith("read_bytes:")))


def request_cold_pages(index):
    if not hasattr(os, "posix_fadvise"):
        raise ValueError("Cold measurement requires posix_fadvise")
    for path in Path(index).glob("*.npy"):
        with path.open("rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def run(args, mode, history, start, destinations):
    cold = args.cold
    if cold:
        request_cold_pages(args.index)
    initial_read = read_bytes()
    begin = perf_counter()
    index = PersistentIndex(args.index, negatives=False, io_advice=args.io_advice)
    data = index.dataset
    device = torch.device("cuda")
    available_at_start, _ = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(11)
    model = GraphMixer(d_edge=data.edge_feat_dim, d_model=64, d_time=16, K=history,
                       num_layers=1, dropout=0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    resident = mode in ("resident", "resident-prefetch")
    cls = IndexedHistory if resident else HostIndexedHistory
    extra = {} if resident else {"block_times": index.block_times}
    if mode == "unblocked":
        extra["block_times"] = lambda _: np.empty(0)
    graph, _, batches = cls.from_dataset(data, args.batch, data.edge_feat_dim, device,
                                         stored_index=index.layout, edge_feature_device="cpu",
                                         host_feature_transfer="unique", **extra)
    if mode in ("fixed", "joint"):
        graph.configure_extent_cache(args.cache_mib * 2**20, mode)
    batches = batches[0].without_current_edge_features()
    torch.cuda.synchronize(device)
    setup = perf_counter() - begin
    setup_read = read_bytes()
    subset = batches[start:start + args.warmup + args.steps]
    if len(subset) != args.warmup + args.steps:
        raise ValueError("Index has too few training batches for the selected window")
    negatives = MatchedNegatives(destinations.to(device))
    pipe = DataPipeline(model.gather_spec, graph)
    worker = AsyncDataPipeline(model.gather_spec, graph, negatives) if mode in ("resident-prefetch", "prefetch", "fixed", "joint") else None
    stream = torch.cuda.current_stream(device)
    steps, waits = [], []
    steady_read = None
    steady_cache_stats = {}
    try:
        for i in range(len(subset)):
            if i == args.warmup:
                steady_read = read_bytes()
                if graph.uses_host_topology and graph.extent_cache is not None:
                    steady_cache_stats = dict(graph.extent_cache.stats)
            started = perf_counter()
            if worker is None:
                raw = subset[i]
                raw.neg = negatives.sample(raw.src, raw.dst, raw.time, graph)
                batch = pipe.prepare(raw)
            else:
                if i == 0:
                    worker.start_batch_prefetch(subset, i, wait_for_main=True)
                _, batch = worker.get()
                if i + 1 < len(subset):
                    worker.start_batch_prefetch(subset, i + 1, wait_for_main=False)
            after_prepare = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            output.loss.backward()
            optimizer.step()
            stream.synchronize()
            if i >= args.warmup:
                steps.append(1000 * (perf_counter() - started))
                waits.append(1000 * (after_prepare - started))
    finally:
        if worker is not None:
            worker.finish_prefetch()
    end_read = read_bytes()
    cache_stats = {}
    if graph.uses_host_topology and graph.extent_cache is not None:
        cache_stats = {field: val if field.startswith("peak") else val - steady_cache_stats.get(field, 0)
                       for field, val in graph.extent_cache.stats.items()}
    peak_allocated_bytes = torch.cuda.max_memory_allocated(device)
    useful_bytes = None
    if graph.uses_host_topology:
        # Count useful rows with an untimed replay of the same queries.
        graph.read_metrics = {"resolved_topology_bytes": 0, "resolved_feature_bytes": 0}
        with torch.no_grad():
            for i in range(args.warmup, len(subset)):
                raw = subset[i]
                raw.neg = negatives.sample(raw.src, raw.dst, raw.time, graph)
                pipe.prepare(raw)
            stream.synchronize()
        useful_bytes = dict(graph.read_metrics)
    return dict(mode=mode, cache_stats=cache_stats, useful_topology_and_feature_bytes=useful_bytes, history=history, setup_seconds=setup, cold_requested=cold,
                peak_allocated_bytes=peak_allocated_bytes, device_free_bytes_at_start=available_at_start,
                p50_ms=median(steps), p95_ms=float(np.percentile(steps, 95)),
                p50_prepare_or_wait_ms=median(waits), steps_ms=steps, waits_ms=waits,
                storage_bytes_during_setup=None if initial_read is None else setup_read - initial_read,
                storage_bytes_during_timing=None if steady_read is None else end_read - steady_read)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prepare-dataset")
    p.add_argument("--data-root", default="datasets")
    p.add_argument("--edge-columns", nargs="+")
    p.add_argument("--batch", type=int, default=200)
    p.add_argument("--history", type=int, nargs="+", default=[128, 256])
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--modes", nargs="+", default=("resident", "demand", "prefetch"),
                   choices=("resident", "resident-prefetch", "unblocked", "demand", "prefetch", "fixed", "joint"))
    p.add_argument("--cache-mib", type=int, default=32)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--io-advice", choices=("normal", "random"), default="normal")
    p.add_argument("--gpu-budget-mib", type=int, help="Optional PyTorch allocator cap for capacity checks")
    args = p.parse_args()
    if min(args.batch, args.steps, args.reps, *args.history) <= 0 or args.warmup < 0:
        p.error("Batch, history, steps, and repetitions must be positive, and warmup nonnegative")
    if args.gpu_budget_mib is not None:
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = args.gpu_budget_mib * 2**20 / total
        if not 0 < fraction <= 1:
            p.error("GPU budget must be positive and no larger than total GPU memory")
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
    if args.prepare_dataset:
        dataset = load_dataset(args.prepare_dataset, args.data_root, load_eval_negatives=False,
                               edge_columns=args.edge_columns)
        write_index(args.index, dataset, args.batch, name=args.prepare_dataset)
        del dataset

    index = PersistentIndex(args.index, negatives=False)
    destinations = index.dataset.dst[:index.dataset.train_end:1024].contiguous()
    start = max(0, index.dataset.train_end // (2 * args.batch))
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, batch=args.batch,
                  warmup=args.warmup, timed_steps=args.steps, total_events=index.dataset.num_edges,
                  io_advice=args.io_advice,
                  train_events=index.dataset.train_end, edge_width=index.dataset.edge_feat_dim,
                  gpu_budget_mib=args.gpu_budget_mib,
                  edge_dtype=str(index.dataset.edge_feat.dtype), index_bytes=sum(
                      path.stat().st_size for path in args.index.glob("*.npy")), runs=[])
    del index
    for history in args.history:
        for rep in range(args.reps):
            modes = args.modes if rep % 2 == 0 else reversed(args.modes)
            for mode in modes:
                torch.cuda.empty_cache()
                try:
                    result = run(args, mode, history, start, destinations)
                except torch.cuda.OutOfMemoryError:
                    if args.gpu_budget_mib is None:
                        raise
                    result = dict(mode=mode, history=history, out_of_memory=True)
                report["runs"].append(dict(rep=rep + 1, **result))
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                timing = "allocator limit exceeded" if result.get("out_of_memory") else f"{result['p50_ms']:.3f} ms"
                print(history, rep + 1, mode, timing, flush=True)


if __name__ == "__main__":
    main()
