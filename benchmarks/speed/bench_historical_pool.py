"""Compare the current GPU historical pool with a previous negatives.py on fixed windows."""

import argparse
import importlib.util
import json
import time
from unittest.mock import patch

import torch

from tgengine.engine import Engine
from tgengine.pipeline import negatives
from tgengine.run import train_from_yaml


def measure(step, repetitions):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(repetitions):
        step()
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) / repetitions


def trials(reference):
    versions = [("before", reference), ("after", negatives.HistoricalNegPool)]
    for rep in range(4):
        for name, cls in versions if rep % 2 == 0 else reversed(versions):
            yield rep, name, cls


def sampling(reference):
    nodes, capacity = 8192, 512
    torch.manual_seed(401)
    for size in (200, 4096):
        full = torch.arange(nodes // 2, device="cuda")
        query = torch.randint(nodes, (size,), device="cuda")
        sources = query % (nodes // 2)
        targets = torch.randint(nodes, (size,), device="cuda")
        for rep, name, cls in trials(reference):
            pool = cls(nodes, capacity, "cuda")
            pool._count[full] = capacity
            pool._pool[full] = full[:, None].int()
            for workload in ("sample", "sample_update"):
                torch.manual_seed(15)

                def step():
                    pool.sample(query)
                    if workload == "sample_update":
                        pool.update(sources, targets)

                for _ in range(16):
                    step()
                us = 1e6 * measure(step, 96)
                print("SAMPLE", json.dumps([size, rep, name, workload, us]), flush=True)


def training(reference, args):
    for rep, name, cls in trials(reference):
        def window(engine):
            batches = engine.train_batches
            start = len(batches) // 3
            split, end = start + args.warmup, start + args.warmup + args.steps
            if end > len(batches):
                raise ValueError("Training split is too short for this window")
            engine.train_batches = batches[start:split]
            engine._train_epoch()
            engine.train_batches = batches[split:end]
            torch.cuda.synchronize()
            begin = time.perf_counter()
            loss = engine._train_epoch()
            torch.cuda.synchronize()
            print("TRAIN", json.dumps([rep, name, args.steps, time.perf_counter() - begin, loss]), flush=True)
            return {}

        with patch.object(negatives, "HistoricalNegPool", cls), patch.object(Engine, "train", window):
            train_from_yaml(args.config, [*args.set, "negative_sampling.name=historical",
                                          "negative_sampling.pool_size=512"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="Previous tgengine/pipeline/negatives.py")
    parser.add_argument("--config", help="Training YAML. Omit for the isolated sampler benchmark.")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--steps", type=int, default=96)
    args = parser.parse_args()
    if min(args.warmup, args.steps) < 1:
        parser.error("Window sizes must be positive")
    spec = importlib.util.spec_from_file_location("reference_negatives", args.reference)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if args.config:
        training(module.HistoricalNegPool, args)
    else:
        sampling(module.HistoricalNegPool)


if __name__ == "__main__":
    main()
