"""Profile a warm window of synchronous single-GPU training with PyTorch or Nsight."""

import argparse
from contextlib import ExitStack, nullcontext
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from tgengine.engine import Engine
from tgengine.run import train_from_config
from tgengine.utils import load_config


def label(fn, name, trace_range):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        with trace_range(name):
            return fn(*args, **kwargs)

    return wrapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--replay", action="store_true", help="require CUDA Graph batch replay")
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--trace", type=Path, help="PyTorch Chrome trace (.json or .json.gz)")
    backend.add_argument("--nsight", action="store_true", help="Nsight Systems cudaProfilerApi capture")
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--start-fraction", type=float, default=0, help="Start within the training split")
    args = parser.parse_args()
    if not 0 <= args.start_fraction < 1:
        parser.error("Expected 0 <= --start-fraction < 1")
    if args.warmup < 1 or args.steps < 1:
        parser.error("warmup and steps must be positive")
    if args.trace and args.trace.exists():
        parser.error("choose an unused trace path")
    cfg = load_config(args.config)
    cfg["data"]["root"] = args.data_root

    if args.replay:
        cfg.setdefault("training", {})["replay_batches"] = True

    def capture(engine):
        if engine._distributed or engine.async_pipeline:
            raise ValueError("This capture requires synchronous single-GPU training")
        if args.replay and not engine._replay_batches:
            raise ValueError("Batch replay is unavailable for this configuration")
        if torch.device(engine.config.device).type != "cuda":
            raise ValueError("CUDA training is required")
        first = int(len(engine.train_batches) * args.start_fraction)
        if len(engine.train_batches) - first < args.warmup + args.steps:
            raise ValueError("Not enough batches for the requested window")
        trace_range = torch.cuda.nvtx.range if args.nsight else record_function

        trace_graph_creation = args.nsight and engine._replay_batches

        def batches(items):
            for index in range(args.warmup):
                yield items[index]
            torch.cuda.synchronize()
            if trace_graph_creation:
                capture_window = nullcontext()
            elif args.nsight:
                capture_window = torch.cuda.profiler.profile()
            else:
                capture_window = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            with capture_window as prof:
                for index in range(args.warmup, args.warmup + args.steps):
                    with trace_range("train_batch"):
                        yield items[index]
                torch.cuda.synchronize()
            if args.trace:
                args.trace.parent.mkdir(parents=True, exist_ok=True)
                prof.export_chrome_trace(str(args.trace))

        class ProfiledBatches(list):
            def __iter__(self):
                return batches(self)

        with ExitStack() as stack:
            # Nsight needs graph creation metadata to trace subsequent replay submissions.
            if trace_graph_creation:
                stack.enter_context(torch.cuda.profiler.profile())
            for obj, method, name in [
                (engine.neg_strategy, "sample", "negative_sampling"),
                (engine.pipeline, "prepare", "prepare_batch"),
                (engine.graph, "recent", "recent_history"),
                (engine, "_step", "model_forward_and_loss"),
                (engine, "_backward_step", "backward_and_update"),
            ]:
                stack.enter_context(patch.object(obj, method, label(getattr(obj, method), name, trace_range)))
            window = ProfiledBatches(engine.train_batches[first:first + args.warmup + args.steps])
            stack.enter_context(patch.object(engine, "train_batches", window))
            engine._train_epoch()

        return {}

    with patch.object(Engine, "train", capture):
        train_from_config(cfg)


if __name__ == "__main__":
    main()
