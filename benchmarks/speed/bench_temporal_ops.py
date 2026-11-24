"""Measure window queries, streaming history and historical negatives on an NVIDIA GPU."""

import argparse
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch

from tgengine import DataPipeline, HistoricalNegPool, IndexedHistory, TemporalFeatureMLP, TemporalGraph, load_dataset
from tgengine.core import kernels, time_windows
from tgengine.core.batch import RawBatch
from tgengine.pipeline.negative_kernels import sample_historical_multi


def measure(make_step, steps, warmup, repeats):
    output = []
    for repetition in range(repeats):
        order = ("before", "after") if repetition % 2 == 0 else ("after", "before")
        row = {}
        for mode in order:
            torch.manual_seed(42)
            step = make_step(mode)
            for i in range(warmup):
                step(i)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            for i in range(warmup, warmup + steps):
                result = step(i)
            torch.cuda.synchronize()
            row[mode] = dict(ms=(perf_counter() - start) * 1000 / steps,
                             peak_mib=torch.cuda.max_memory_allocated() / 2**20)
            if isinstance(result, torch.Tensor) and result.ndim == 0:
                row[mode]["last_value"] = result.item()
            del result, step
        if "last_value" in row["before"]:
            before = row["before"]["last_value"]
            after = row["after"]["last_value"]
            if not math.isfinite(before) or not math.isclose(before, after, rel_tol=1e-5, abs_tol=1e-6):
                raise RuntimeError(f"Paired losses differ: {before}, {after}")
        output.append(row)
    return {"paired": output, "median_ms": {
        mode: median(r[mode]["ms"] for r in output) for mode in order}}


def load_previous_graph(source):
    name = "tgengine.core._previous_temporal_graph"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.TemporalGraph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset", default="reddit")
    parser.add_argument("--windows-only", action="store_true", help="Measure just window operations and feature training")
    parser.add_argument("--widths", nargs=3, type=float, default=[3600., 86400., 604800.],
                        help="Three feature windows in dataset time units; sampling uses the middle window")
    parser.add_argument("--previous-graph", type=Path,
                        help="temporal_graph.py from the baseline commit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA device required")
    if not args.windows_only and not args.previous_graph:
        parser.error("--previous-graph is needed for the streaming comparison")
    torch.manual_seed(42)
    ds = load_dataset(args.dataset, args.data_root, load_features=False, load_eval_negatives=False)
    graph, _, batches = IndexedHistory.from_dataset(ds, 200, 0, "cuda")
    start = len(batches[0]) // 2
    targets = torch.unique(ds.dst[:ds.train_end]).cuda()
    raw = [replace(b, neg=targets[torch.randint(targets.numel(), b.src.shape, device="cuda")])
           for b in batches[0][start:start + args.steps + args.warmup]]
    widths = tuple(args.widths)
    all_time = float(ds.time.max() - ds.time.min()) + 1.
    runs = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), dataset=args.dataset,
                widths=widths, steps=args.steps, warmup=args.warmup, batches_start=start,
                events=ds.num_edges, batch_size=200, repeats=args.repeats, results={})
    results = runs["results"]

    def record(name, make_step):
        results[name] = measure(make_step, args.steps, args.warmup, args.repeats)
        args.output.write_text(json.dumps(runs, indent=2) + "\n")
        print(name, results[name]["median_ms"], flush=True)

    def aggregates_per_width(nodes, times, windows, *, partners):
        parts = [aggregate(nodes, times, (w,), partners=partners) for w in windows]
        return time_windows.WindowAggregates(*(torch.cat([getattr(p, key) for p in parts], dim=1)
                                              for key in ("counts", "latest_age", "partner_counts")))

    aggregate = graph.window_aggregates

    def feature_training(mode):
        graph.window_aggregates = aggregate if mode == "after" else aggregates_per_width
        model = TemporalFeatureMLP(time_windows=widths).cuda()
        pipeline = DataPipeline(model.gather_spec, graph)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

        def step(i):
            optimizer.zero_grad(set_to_none=True)
            loss = model(pipeline.prepare(raw[i])).loss
            loss.backward()
            optimizer.step()
            return loss.detach()
        return step

    def backend_step(mode):
        def step(i):
            b = raw[i]
            nodes, partners = torch.cat((b.src, b.dst)), torch.cat((b.dst, b.src))
            times = b.time.repeat(2)
            if mode == "before":
                return time_windows._aggregate_triton(graph, nodes, times, widths, partners)
            values = kernels.indexed_window_aggregates(graph, nodes, times, widths, partners)
            if values is None:
                raise RuntimeError("native window aggregate extension required for backend comparison")
            return values
        return step

    record("window_aggregate_triton_vs_native", backend_step)
    record("multiwindow_feature_mlp", feature_training)
    graph.window_aggregates = aggregate

    def window_step(mode, k, strategy):
        def step(i):
            b = raw[i]
            if mode == "after":
                return graph.sample_window(b.src, b.time, widths[1], k, strategy=strategy)
            if strategy == "recent":
                rows, timestamps, mask = kernels.indexed_recent(
                    graph._offsets, graph.rows, graph.table[2], graph.counts, b.src, b.time, k)
                return rows.long().masked_fill(~mask | (timestamps < b.time[:, None] - widths[1]), -1)
            sizes = graph.window_aggregates(b.src, b.time, (all_time, widths[1])).counts
            counts = sizes[:, 1]
            lower = (graph._offsets[b.src] + sizes[:, 0] - counts)[:, None]
            length = max(k, counts.max().item())
            slot = torch.arange(length, device="cuda").expand(len(counts), -1)
            keys = torch.rand(slot.shape, dtype=torch.float64, device="cuda")
            chosen = keys.masked_fill(slot >= counts[:, None], -1).topk(k).indices
            chosen = chosen.masked_fill(chosen >= counts[:, None], -1).sort().values
            rows = graph.rows[(lower + chosen).clamp_min(0)].long()
            return rows.masked_fill(chosen < 0, -1)
        return step

    for k in (128, 256):
        for strategy in ("recent", "uniform"):
            record(f"window_{strategy}_k{k}", lambda mode: window_step(mode, k, strategy))

    if args.windows_only:
        return

    def negatives_step(mode, training=False):
        pool = HistoricalNegPool(int(ds.num_nodes), pool_size=512, device="cuda")
        for b in batches[0][start - 16:start]:
            pool.update(b.src, b.dst)
        model = TemporalFeatureMLP(K=64).cuda()
        pipeline = DataPipeline(model.gather_spec, graph)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

        def step(i):
            b = raw[i]
            neg = sample_historical_multi(b.src, pool._pool, pool._count, 8, use_triton=mode == "after")
            if not training:
                return neg
            optimizer.zero_grad(set_to_none=True)
            loss = model(pipeline.prepare(replace(b, neg=neg))).loss
            loss.backward()
            optimizer.step()
            pool.update(b.src, b.dst)
            return loss.detach()
        return step

    record("historical_draw_k8", negatives_step)
    record("historical_train_k8", lambda mode: negatives_step(mode, training=True))

    previous = load_previous_graph(args.previous_graph)
    width = 128
    def wide(b):
        return replace(b, edge_feat=torch.sin(b.time.float()[:, None] + torch.arange(width, device="cuda")))
    updates = [wide(b) for b in raw]
    prefix = [wide(b) for b in batches[0][start - 32:start]]

    def stream_step(mode, k):
        graph_cls = TemporalGraph if mode == "after" else previous
        live = graph_cls(int(ds.num_nodes), edge_feat_dim=width, overflow_size=64, device="cuda")
        live.preload(prefix)

        def step(i):
            b = updates[i]
            live.recent(b.src, b.time, k)
            live.advance(b.src, b.dst, b.time, b.edge_feat)
        return step

    for k in (128, 256):
        record(f"stream_read_and_write_k{k}", lambda mode: stream_step(mode, k))


if __name__ == "__main__":
    main()
