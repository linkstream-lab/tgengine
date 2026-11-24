"""Measure prepared replay and partial GPU feature caching on full tgbl-comment."""

import argparse
import gc
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.speed.bench_full_host_mamba import array
from benchmarks.speed.bench_resident_mamba import updates
from tgengine.core import indexed_history
from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import IndexedHistory
from tgengine.engine import APEval, Engine, TrainConfig
from tgengine.engine.replay import PreparedBatchReplay
from tgengine.models.dygmamba import DyGMamba
from tgengine.models.graphmixer import GraphMixer
from tgengine.pipeline.negatives import RandomNegative
from tgengine.utils import seed_everything


WORKLOADS = {"dygmamba-128": 128, "dygmamba-256": 256, "graphmixer-128": 128}
DEFAULT_WORKLOADS = tuple(WORKLOADS)
WORKLOADS.update({"dygmamba-small-128": 128, "dygmamba-small-256": 256})
SEED = 42
BATCH_SIZE = 200
WIDTH = 128
MIB = 2**20


def emit(label, record):
    print(label, json.dumps(record, allow_nan=False), flush=True)


def load(root):
    src, dst, ts, features = (array(root, name) for name in ("src", "dst", "ts", "int8"))
    if features.shape != (44_314_507, WIDTH) or features.dtype != torch.int8:
        raise ValueError("Expected the full tgbl-comment INT8 feature array")
    dataset = TemporalDataset(
        src, dst, ts, features, None, 62_402_060, len(ts), 31_020_155, 37_667_331
    )
    graph, eval_graph, batches = IndexedHistory.from_dataset(
        dataset,
        BATCH_SIZE,
        WIDTH,
        "cuda",
        edge_feature_device="cpu",
        edge_feature_scale=1 / 127,
        host_feature_transfer="unique",
    )
    pool = torch.unique(dst[:dataset.train_end]).cuda()
    return graph, eval_graph, batches, pool


def build_engine(workload, replay, graph, eval_graph, batches, pool, *, prefetch="auto"):
    seed_everything(SEED)
    k = WORKLOADS[workload]
    if workload.startswith("dygmamba"):
        width, layers = (16, 1) if "-small-" in workload else (64, 2)
        model = DyGMamba(d_model=width, d_edge=WIDTH, n_layers=layers, K=k, batch_endpoints=True)
        if not model.encoder._has_mamba:
            raise RuntimeError("DyGMamba requires the Mamba fast path")
    else:
        model = GraphMixer(d_model=64, d_edge=WIDTH, K=k, dropout=0)
    config = TrainConfig(
        device="cuda", batch_size=BATCH_SIZE, async_pipeline=prefetch,
        use_amp=False, replay_batches=replay,
    )
    engine = Engine(
        model, graph, *batches, RandomNegative(graph.num_nodes, pool), APEval(), config,
        preloaded_eval_graph=eval_graph,
    )
    if (prefetch == "auto" and engine.prefetch_schedule is None) or engine._prepared_replay_batches != replay:
        raise RuntimeError("Requested host execution path is unavailable")
    return engine


def measure(engine, train, train_fn, *, timed):
    engine.train_batches = train
    before = updates(engine)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter() if timed else None
    loss = train_fn()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start if timed else None
    count = updates(engine) - before
    if count != len(train) or not math.isfinite(loss):
        raise RuntimeError(f"Expected {len(train)} Adam updates, saw {count}; loss={loss}")
    return {
        "batches": len(train),
        "updates": count,
        "loss": loss,
        "elapsed_s": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def train_case(workload, replay, budget, inputs, warm, steady, phase, prefetch="auto"):
    graph, eval_graph, batches, pool = inputs
    gc.collect()
    graph.configure_host_feature_cache(0)
    torch.cuda.empty_cache()
    if budget:
        graph.configure_host_feature_cache(budget * MIB)
        if not graph.host_feature_cache_bytes:
            raise RuntimeError(f"Could not allocate a {budget} MiB feature cache")
    engine = build_engine(workload, replay, graph, eval_graph, batches, pool, prefetch=prefetch)
    runner = PreparedBatchReplay(engine) if replay else None
    with patch("tgengine.engine.replay.PreparedBatchReplay", return_value=runner):
        return _run_windows(engine, graph, batches, warm, steady, phase, runner)


def _run_windows(engine, graph, batches, warm, steady, phase, runner):
    timed = phase == "timing"
    warm_result = measure(engine, warm, engine._train_epoch, timed=timed)
    warm_result["schedule"] = engine.prefetch_schedule.summary() if engine.prefetch_schedule else None
    if runner is not None and runner.graph is None:
        raise RuntimeError("Prepared replay did not capture during warmup")
    warm_result["refill_bytes"] = graph.host_feature_cache_refill_bytes
    if timed:
        steady_result = measure(engine, steady, engine._train_epoch, timed=True)
    elif phase == "trace":
        mode = "cache" if graph.host_feature_cache_bytes else ("replay" if runner is not None else "eager")

        def trace_window():
            torch.cuda.cudart().cudaProfilerStart()
            try:
                with torch.cuda.nvtx.range(f"steady_{mode}"):
                    loss = engine._train_epoch()
                    torch.cuda.synchronize()
            finally:
                torch.cuda.cudart().cudaProfilerStop()
            return loss

        steady_result = measure(engine, steady, trace_window, timed=False)
    else:
        steady_result = diagnose_cache(engine, steady)
    steady_result["schedule"] = engine.prefetch_schedule.summary() if engine.prefetch_schedule else None
    seed_everything(SEED)
    ap = engine._evaluate(batches[1][:8])["ap"]
    if not math.isfinite(ap):
        raise RuntimeError("Non-finite validation AP")
    return {
        "warm": warm_result,
        "steady": steady_result,
        "val_ap": ap,
        "cache_allocated_bytes": graph.host_feature_cache_bytes,
    }


def diagnose_cache(engine, batches):
    transfer = indexed_history._transfer_feature_rows
    uploaded_rows = 0
    uploaded_bytes = 0

    def count_transfer(features, rows, device):
        nonlocal uploaded_rows, uploaded_bytes
        uploaded_rows += rows.numel()
        uploaded_bytes += rows.numel() * features.size(1) * features.element_size()
        return transfer(features, rows, device)

    graph = engine.graph
    before_refill = graph.host_feature_cache_refill_bytes
    before_hits, before_misses = graph.host_feature_cache_stats
    with patch.object(indexed_history, "_transfer_feature_rows", count_transfer):
        result = measure(engine, batches, engine._train_epoch, timed=False)
    hits, misses = graph.host_feature_cache_stats
    hits -= before_hits
    misses -= before_misses
    if graph.host_feature_cache_bytes and misses != uploaded_rows:
        raise RuntimeError(f"Cache counted {misses} misses but uploaded {uploaded_rows} rows")
    requested = hits + uploaded_rows
    result["cache"] = {
        "hit_rows": hits,
        "miss_rows": uploaded_rows,
        "hit_fraction": hits / requested if requested else None,
        "uploaded_miss_bytes": uploaded_bytes,
        "refill_bytes": graph.host_feature_cache_refill_bytes - before_refill,
        "uploaded_feature_bytes": uploaded_bytes + graph.host_feature_cache_refill_bytes - before_refill,
        "bytes_without_hits": requested * graph.table[3].size(1) * graph.table[3].element_size(),
    }
    return result


def ideal_case(workload, replay, inputs, train, warm_count):
    graph, eval_graph, batches, pool = inputs
    gc.collect()
    graph.configure_host_feature_cache(0)
    torch.cuda.empty_cache()
    engine = build_engine(workload, replay, graph, eval_graph, batches, pool)
    prepared = []
    for raw in train:
        raw.neg = engine.neg_strategy.sample(raw.src, raw.dst, raw.time, graph, raw.edge_indices)
        prepared.append(engine.pipeline.prepare(raw))

    engine.model.train()
    runner = PreparedBatchReplay(engine) if replay else None
    optimize = runner.step if runner is not None else engine._optimize_batch

    def run(first, stop):
        total = torch.zeros((), dtype=torch.float64, device=graph.device)
        for step in range(first, stop):
            total.add_(optimize(step, prepared[step]).detach())
        return total.item() / (stop - first)

    warm = measure(engine, train[:warm_count], lambda: run(0, warm_count), timed=False)
    if runner is not None and runner.graph is None:
        raise RuntimeError("The prepared-only replay route did not capture during warmup")
    return {
        "warm": warm,
        "steady": measure(
            engine, train[warm_count:], lambda: run(warm_count, len(train)), timed=True
        ),
    }


def ordered_cases(cases, rep):
    count = len(cases)
    order = [0]
    for idx in range(1, count):
        order.append((idx + 1) // 2 if idx % 2 else count - idx // 2)
    if count % 2 and rep // count % 2:
        order.reverse()
    return [cases[(idx + rep) % count] for idx in order]


def pair_results(results):
    eager, replay = results["eager"], results["replay"]
    return {
        mode: {
            "speedup_vs_eager": eager["steady"]["elapsed_s"] / result["steady"]["elapsed_s"],
            "speedup_vs_replay": replay["steady"]["elapsed_s"] / result["steady"]["elapsed_s"],
            "loss_delta_vs_eager": result["steady"]["loss"] - eager["steady"]["loss"],
            "val_ap_delta_vs_eager": result["val_ap"] - eager["val_ap"],
        }
        for mode, result in results.items() if mode != "eager"
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workload", action="append", choices=WORKLOADS)
    parser.add_argument("--reps", type=int)
    parser.add_argument("--preparation", choices=("auto", "sync", "prefetch"), default="auto")
    parser.add_argument("--warm-batches", type=int, default=48)
    parser.add_argument("--steady-batches", type=int, default=64)
    parser.add_argument("--cache-mib", type=int, nargs="+", default=(64, 256))
    parser.add_argument("--phase", choices=("timing", "diag", "ideal", "trace"), default="timing")
    parser.add_argument("--ideal-warm-batches", type=int, default=4)
    parser.add_argument("--ideal-steady-batches", type=int, default=8)
    args = parser.parse_args()
    default_reps = 4 if args.phase == "timing" else 1
    reps = args.reps if args.reps is not None else default_reps
    if min(reps, args.warm_batches, args.steady_batches, args.ideal_warm_batches,
           args.ideal_steady_batches, *args.cache_mib) < 1:
        parser.error("Repetitions, batch counts, and cache budgets must be positive")
    if len(set(args.cache_mib)) != len(args.cache_mib):
        parser.error("Cache budgets must be distinct")
    if args.ideal_warm_batches < 2:
        parser.error("Prepared-only replay requires at least two warmup batches")

    inputs = load(args.root)
    train = inputs[2][0]
    first = len(train) // 2
    warm = train[first:first + args.warm_batches]
    steady_start = first + args.warm_batches
    steady = train[steady_start:steady_start + args.steady_batches]
    if len(warm) != args.warm_batches or len(steady) != args.steady_batches:
        raise ValueError("The training split is too short for the requested windows")
    workloads = args.workload or DEFAULT_WORKLOADS
    prefetch = {"auto": "auto", "sync": False, "prefetch": True}[args.preparation]
    emit("RUN", {
        "phase": args.phase, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "seed": SEED, "precision": "fp32", "graphmixer_dropout": 0, "batch_size": BATCH_SIZE,
        "first_batch": first, "steady_start": steady_start,
        "val_batches": 8, "workloads": list(workloads), "reps": reps, "preparation": args.preparation,
    })
    if args.phase == "ideal":
        stop = args.ideal_warm_batches + args.ideal_steady_batches
        ideal = train[steady_start:steady_start + stop]
        if len(ideal) != stop:
            raise ValueError("The training split is too short for the ideal window")
        for workload in workloads:
            for rep in range(reps):
                elapsed = {}
                for replay in ordered_cases((False, True), rep):
                    record = {"workload": workload, "rep": rep, "replay": replay}
                    emit("CASE", record)
                    result = ideal_case(workload, replay, inputs, ideal, args.ideal_warm_batches)
                    elapsed[replay] = result["steady"]["elapsed_s"]
                    emit("IDEAL", record | result)
                emit("IDEAL_PAIR", {
                    "workload": workload, "rep": rep,
                    "speedup_vs_eager": elapsed[False] / elapsed[True],
                })
        return

    cases = [("eager", False, 0), ("replay", True, 0)]
    cases.extend((f"replay-cache-{mib}", True, mib) for mib in args.cache_mib)
    for workload in workloads:
        for rep in range(reps):
            results = {}
            for mode, replay, budget in ordered_cases(cases, rep):
                record = {
                    "workload": workload, "rep": rep, "mode": mode, "cache_mib": budget,
                    "steady_includes_replay_capture": False,
                }
                emit("CASE", record)
                result = train_case(workload, replay, budget, inputs, warm, steady, args.phase, prefetch=prefetch)
                emit("RESULT", record | result)
                results[mode] = result
            if args.phase == "timing":
                emit("PAIR", {"workload": workload, "rep": rep, "modes": pair_results(results)})


if __name__ == "__main__":
    main()
