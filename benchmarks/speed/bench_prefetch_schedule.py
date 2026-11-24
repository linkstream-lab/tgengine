"""Compare eager, prefetch and automatic scheduling on full tgbl-comment."""

import argparse
import gc
import json
import math
import time
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.speed.bench_full_host_mamba import array
from benchmarks.speed.bench_resident_mamba import updates
from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import EventBatches, IndexedHistory
from tgengine.engine import APEval, Engine, TrainConfig
from tgengine.models.dygmamba import DyGMamba
from tgengine.pipeline import DataPipeline
from tgengine.pipeline.async_pipeline import AsyncDataPipeline
from tgengine.pipeline.negatives import RandomNegative
from tgengine.utils import seed_everything


MODES = {"eager": False, "prefetch": True, "auto": "auto"}
WARMUP_BATCHES = 12
CALIBRATION_BATCHES = 64
SEED = 42


def nvtx(fn, name):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        with torch.cuda.nvtx.range(name):
            return fn(*args, **kwargs)

    return wrapped


def capture_steady(engine, batches, label):
    with ExitStack() as stack:
        for obj, method, operation in (
            (type(batches), "__getitem__", "load_batch"),
            (DataPipeline, "prepare", "prepare_batch"),
            (engine, "_step", "model_forward_and_loss"),
            (torch.autograd, "backward", "model_backward"),
            (AsyncDataPipeline, "get", "get_prefetched_batch"),
        ):
            stack.enter_context(patch.object(obj, method, nvtx(getattr(obj, method), operation)))
        stack.enter_context(torch.cuda.profiler.profile())
        stack.enter_context(torch.cuda.nvtx.range(label))
        try:
            return engine._train_epoch()
        finally:
            torch.cuda.synchronize()


def measure_window(engine, batches, *, timed, capture=None):
    engine.train_batches = batches
    before = updates(engine)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter() if timed else None
    loss = capture_steady(engine, batches, capture) if capture else engine._train_epoch()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start if timed else None
    if not math.isfinite(loss):
        raise RuntimeError(f"Non-finite training loss after {before} updates")
    count = updates(engine) - before
    if count != len(batches):
        raise RuntimeError(f"Expected {len(batches)} Adam updates, observed {count}")
    schedule = engine.prefetch_schedule
    return {
        "batches": len(batches),
        "updates": count,
        "elapsed_s": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "loss": loss,
        "schedule": schedule.summary() if schedule is not None else None,
    }


def measure(graph, ev, batches, pool, k, mode, steady_batches, trace):
    gc.collect()
    torch.cuda.empty_cache()
    seed_everything(SEED)
    model = DyGMamba(d_model=64, d_edge=128, n_layers=2, K=k, batch_endpoints=True)
    if not model.encoder._has_mamba or any(p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("The benchmark requires the Mamba fast path and FP32 parameters")
    first = len(batches[0]) // 2
    steady_start = WARMUP_BATCHES + CALIBRATION_BATCHES
    end = first + steady_start + steady_batches
    if end > len(batches[0]):
        raise ValueError("The training split is too short for the requested windows")

    train_batches = batches[0][first:end]
    engine = Engine(
        model,
        graph,
        train_batches,
        batches[1],
        batches[2],
        RandomNegative(graph.num_nodes, pool),
        APEval(),
        TrainConfig(device="cuda", batch_size=200, async_pipeline=MODES[mode]),
        preloaded_eval_graph=ev,
    )
    warmup = measure_window(engine, train_batches[:WARMUP_BATCHES], timed=not trace)
    calibration = measure_window(
        engine, train_batches[WARMUP_BATCHES:steady_start], timed=not trace
    )
    steady = measure_window(
        engine, train_batches[steady_start:], timed=not trace, capture=f"steady_{k}_{mode}" if trace else None
    )
    seed_everything(SEED)
    ap = engine._evaluate(batches[1][:8])["ap"]
    if not math.isfinite(ap):
        raise RuntimeError("Non-finite validation AP")
    return {
        "first_batch": first,
        "warmup": warmup,
        "calibration": calibration,
        "warmup_and_calibration_elapsed_s": (
            None if trace else warmup["elapsed_s"] + calibration["elapsed_s"]
        ),
        "steady": steady,
        "val_ap": ap,
    }


def measure_batch_size_change(graph, ev, batches, pool):
    seed_everything(SEED)
    train = batches[0]
    first = train.start + len(train) // 2 * train.size
    split = first + 72 * 50
    small = EventBatches(train.table, first, split, 50, train.width, edge_feature_scale=train.edge_feature_scale)
    large = EventBatches(train.table, split, split + 96 * 200, 200, train.width,
                         edge_feature_scale=train.edge_feature_scale)
    engine = Engine(
        DyGMamba(d_model=64, d_edge=128, n_layers=2, K=256, batch_endpoints=True),
        graph, small, batches[1], batches[2], RandomNegative(graph.num_nodes, pool), APEval(),
        TrainConfig(device="cuda", batch_size=50), preloaded_eval_graph=ev,
    )
    before = measure_window(engine, small, timed=True)
    engine.config.batch_size = large.size
    after = measure_window(engine, large, timed=True)
    print("DRIFT", json.dumps({"first_event": first, "batch_50": before, "batch_200": after}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--k", choices=(128, 256), type=int)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--reps", type=int, help="Default is 4 for timing and 1 for trace")
    parser.add_argument("--steady-batches", type=int, help="Default is 96 for timing and 16 for trace")
    parser.add_argument("--trace", action="store_true", help="Capture only the steady window with Nsight Systems")
    parser.add_argument("--batch-size-change", action="store_true",
                        help="Test early re-calibration on one model when batch size increases from 50 to 200")
    args = parser.parse_args()
    reps = args.reps if args.reps is not None else (1 if args.trace else 4)
    steady_batches = args.steady_batches if args.steady_batches is not None else (16 if args.trace else 96)
    if reps < 1 or steady_batches < 1:
        parser.error("--reps and --steady-batches must be positive")
    if args.trace and reps != 1:
        parser.error("--trace requires one repetition")

    src, dst, ts, feat = (array(args.root, name) for name in ("src", "dst", "ts", "int8"))
    if feat.shape != (44_314_507, 128) or feat.dtype != torch.int8:
        raise ValueError("Expected the full tgbl-comment INT8 feature array")
    ds = TemporalDataset(
        src, dst, ts, feat, None, 62_402_060, len(ts), 31_020_155, 37_667_331
    )
    graph, ev, batches = IndexedHistory.from_dataset(
        ds, 200, 128, "cuda",
        edge_feature_device="cpu",
        edge_feature_scale=1 / 127,
        host_feature_transfer="unique",
    )
    assert graph.uses_host_edge_features and ev.uses_host_edge_features
    pool = torch.unique(dst[: ds.train_end]).cuda()
    if args.batch_size_change:
        measure_batch_size_change(graph, ev, batches, pool)
        return
    cases = [
        (k, mode)
        for k in ((args.k,) if args.k is not None else (128, 256))
        for mode in ((args.mode,) if args.mode is not None else MODES)
    ]
    for rep in range(reps):
        offset = (rep // 2) * (len(cases) // 2) % len(cases)
        order = cases[offset:] + cases[:offset]
        validation = {}
        for k, mode in reversed(order) if rep % 2 else order:
            case = {"k": k, "mode": mode, "async_pipeline": MODES[mode], "rep": rep}
            print("CASE", json.dumps(case), flush=True)
            result = measure(graph, ev, batches, pool, k, mode, steady_batches, args.trace)
            print("RESULT", json.dumps(case | result, allow_nan=False), flush=True)
            validation.setdefault(k, {})[mode] = result["val_ap"]
        for k, by_mode in validation.items():
            if "eager" in by_mode and len(by_mode) > 1:
                deltas = {mode: ap - by_mode["eager"] for mode, ap in by_mode.items()}
                print("AP_DELTA", json.dumps({"k": k, "rep": rep, "vs_eager": deltas}), flush=True)


if __name__ == "__main__":
    main()
