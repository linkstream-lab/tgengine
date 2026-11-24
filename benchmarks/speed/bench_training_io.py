"""Compare whole-batch and pipelined host feature uploads in real training steps."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.speed.bench_host_execution import emit, load, ordered_cases, train_case
from tgengine.core import indexed_history


def whole_transfer(features, rows, device):
    if features.requires_grad:
        packed = torch.index_select(features, 0, rows)
    else:
        packed = torch.empty((rows.numel(), features.size(1)), dtype=features.dtype,
                             device="cpu", pin_memory=True)
        torch.index_select(features, 0, rows, out=packed)
    return packed.to(device, non_blocking=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--k", type=int, nargs="+", choices=(128, 256), default=[128, 256])
    parser.add_argument("--small", action="store_true", help="Use one Mamba layer with width 16")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--mode", choices=("sync", "prefetch", "auto", "both"), default="both")
    parser.add_argument("--compare", choices=("transfer", "current", "combined"), default="combined",
                        help="Vary uploads, current-event loading, or both")
    args = parser.parse_args()
    if min(args.reps, args.steps, args.warmup) <= 0:
        parser.error("Window sizes and repetitions must be positive")
    inputs = load(args.root)
    train = inputs[2][0]
    first = len(train) // 2
    warm = train[first:first + args.warmup]
    steady = train[first + args.warmup:first + args.warmup + args.steps]
    modes = ("sync", "prefetch") if args.mode == "both" else (args.mode,)
    cases = [(mode, impl) for mode in modes for impl in ("whole", "pipeline")]
    index_select = torch.index_select

    def trace_select(source, dim, indices, **kwargs):
        out = kwargs.get("out")
        if out is not None and out.device.type == "cpu" and out.is_pinned():
            with torch.cuda.nvtx.range("gather_pinned_feature_rows"):
                return index_select(source, dim, indices, **kwargs)
        return index_select(source, dim, indices, **kwargs)

    transfer = indexed_history._transfer_feature_rows
    for k in args.k:
        workload = f"dygmamba-small-{k}" if args.small else f"dygmamba-{k}"
        for rep in range(args.reps):
            for mode, impl in ordered_cases(cases, rep):
                old = impl == "whole"
                selected = whole_transfer if old and args.compare != "current" else transfer
                force_current = old or args.compare == "transfer"
                current = (patch.object(indexed_history.EventBatches, "without_current_edge_features",
                                        lambda batches: batches) if force_current else nullcontext())
                prefetch = {"sync": False, "prefetch": True, "auto": "auto"}[mode]
                mark = patch.object(torch, "index_select", trace_select) if args.trace else nullcontext()
                with mark, current, patch.object(indexed_history, "_transfer_feature_rows", selected):
                    result = train_case(workload, True, 0, inputs, warm, steady,
                                        "trace" if args.trace else "timing", prefetch=prefetch)
                emit("IO", dict(k=k, workload=workload, repetition=rep, mode=mode, variant=impl, compare=args.compare, **result))


if __name__ == "__main__":
    main()
