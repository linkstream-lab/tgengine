"""Measure real data preparation and bounded training/evaluation windows from a YAML workload."""

import argparse
import json
import math
import resource
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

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
    args = parser.parse_args()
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
        offset = len(original) // 2
        report.update(start_batch=offset, windows=[])
        torch.cuda.reset_peak_memory_stats()
        for size in (1, 32, 96, 96, 96):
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
            if size == 1:
                report["first_step_s"] = end - start
            report["windows"].append(dict(steps=size, ms_per_step=(end-begin)*1000/size, loss=loss))
            offset += size
        report["train_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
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
