"""Measure real data preparation and bounded training/evaluation windows from a YAML workload."""

import argparse
import json
import math
import resource
from copy import copy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from tgengine.core.indexed_history import EventBatches
from tgengine.engine import Engine
from tgengine.run import train_from_config
from tgengine.utils import load_config


def io_counts():
    counters = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    return {key: int(counters[key]) for key in ("read_bytes", "rchar")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--mode", choices=["eager", "replay"], required=True)
    parser.add_argument("--window-steps", type=int, default=96, help="Training steps per window or segment")
    parser.add_argument("--start-fraction", type=float, default=0.5, help="Starting fraction within each segment")
    parser.add_argument("--segments", type=int, default=1,
                        help="Sample this many equal chronological segments in a single timed replay loop")
    args = parser.parse_args()
    if min(args.window_steps, args.segments) < 1 or not 0 <= args.start_fraction < 1:
        parser.error("Expected positive window/segment counts and 0 <= --start-fraction < 1")
    cfg = load_config(args.config)
    cfg["data"]["root"] = args.data_root
    cfg["training"].update(seed=42, use_amp=False, replay_batches=args.mode == "replay")
    before = io_counts()
    start = perf_counter()

    def run(engine):
        torch.cuda.synchronize()
        report = dict(setup_s=perf_counter() - start, setup_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                      train_events=engine.graph.num_edges, all_events=engine._eval_graph.num_edges)
        if engine._replay_batches != (args.mode == "replay"):
            raise RuntimeError("Requested training mode unavailable")
        if cfg["model"]["name"] == "dygmamba" and not engine.model.encoder._has_mamba:
            raise RuntimeError("Expected CUDA Mamba")
        original = engine.train_batches
        offset = int(len(original) * args.start_fraction)
        sizes = (1, 32, args.window_steps, args.window_steps, args.window_steps)
        report.update(start_batch=offset, windows=[])
        if args.segments > 1:
            if not isinstance(original, EventBatches):
                raise ValueError("Stratified windows require indexed event batches")
            length = len(original)
            starts = [int((i + args.start_fraction) * length / args.segments) for i in range(args.segments)]
            if starts[0] < 33 or any(batch_start + args.window_steps > (i + 1) * length // args.segments
                                     for i, batch_start in enumerate(starts)):
                raise ValueError("Insufficient training batches in the chosen segments")
            indices = list(original.indices[starts[0] - 33:starts[0]])
            for batch_start in starts:
                indices.extend(original.indices[batch_start:batch_start + args.window_steps])
            original = copy(original)
            original.indices = indices
            offset = 0
            sizes = (1, 32, args.segments * args.window_steps)
            report.update(start_batch=starts[0] - 33, segment_starts=starts)
        torch.cuda.reset_peak_memory_stats()
        for size in sizes:
            window = original[offset:offset + size]
            if len(window) != size:
                raise ValueError("Insufficient training batches")
            begin = perf_counter()
            with patch.object(engine, "train_batches", window):
                loss = engine._train_epoch()
            torch.cuda.synchronize()
            end = perf_counter()
            if not math.isfinite(loss):
                raise ValueError(f"Non-finite training loss at batch {offset}")
            if not report["windows"]:
                report["first_step_s"] = end - start
            report["windows"].append(dict(steps=size, ms_per_step=(end-begin)*1000/size, loss=loss))
            offset += size
        report["train_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        report["train_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        torch.cuda.reset_peak_memory_stats()
        report["val"] = engine._evaluate(engine.val_batches[:8])
        if not all(math.isfinite(v) for v in report["val"].values()):
            raise ValueError("Non-finite validation metric")
        report["eval_8batch_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        report["io_bytes"] = {k: v-before[k] for k, v in io_counts().items()}
        print("MEASUREMENT " + json.dumps(report, allow_nan=False), flush=True)
        return report["val"]

    with patch.object(Engine, "train", run):
        train_from_config(cfg)


if __name__ == "__main__":
    main()
