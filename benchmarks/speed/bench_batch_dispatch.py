"""Measure eager, compiled or CUDA Graph execution on consecutive training batches."""

import argparse
import json
from time import perf_counter
from unittest.mock import patch

import torch

from tgengine.engine import Engine
from tgengine.run import train_from_config
from tgengine.utils import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset", help="override the dataset in the model configuration")
    parser.add_argument("--mode", choices=("eager", "compile", "replay"), required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg["data"]["root"] = args.data_root
    if args.dataset:
        cfg["data"]["dataset"] = args.dataset
    cfg.setdefault("training", {}).update(
        seed=42, device="cuda", use_amp=False,
        compile_model=args.mode == "compile", replay_batches=args.mode == "replay",
    )

    def measure(engine):
        if engine._replay_batches != (args.mode == "replay"):
            raise ValueError("Batch replay is unavailable for this configuration")
        batches = engine.train_batches
        sizes = (32, 96, 96, 96)
        if len(batches) < sum(sizes):
            raise ValueError(f"Benchmark requires at least {sum(sizes)} training batches")
        start = 0
        for size in sizes:
            with patch.object(engine, "train_batches", batches[start:start + size]):
                torch.cuda.synchronize()
                begin = perf_counter()
                loss = engine._train_epoch()
                torch.cuda.synchronize()
                elapsed = perf_counter() - begin
            print(json.dumps(dict(start=start, steps=size, ms_per_step=elapsed * 1000 / size,
                                  loss=loss, peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)))
            start += size
        return {}

    with patch.object(Engine, "train", measure):
        train_from_config(cfg)


if __name__ == "__main__":
    main()
