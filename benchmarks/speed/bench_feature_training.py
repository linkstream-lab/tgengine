"""Compare the same temporal feature MLP on two TGEngine checkouts."""

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

import torch


ROOT = Path(__file__).resolve().parents[2]


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def reference_model(runner):
    features = load_source("tgengine.nn.temporal_features", ROOT / "tgengine/nn/temporal_features.py")
    features.HAS_TRITON = False
    model = load_source("tgengine.models.feature_mlp", ROOT / "tgengine/models/feature_mlp.py")

    class ReferenceMLP(model.TemporalFeatureMLP):
        uses_raw_features = True
        supports_batch_replay = False

        def __init__(self, K=64, hidden_dim=32, d_edge=None):
            super().__init__(K, hidden_dim)
            self.gather_spec.neighbors.include_edge_feat = True
            self.eval_block_size = 0

    runner._model_class = lambda name: ReferenceMLP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset", default="reddit")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--reference-root", type=Path, help="Checkout of ea8302c to use as the baseline")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    engine_root = (args.reference_root or ROOT).resolve()
    sys.path.insert(0, str(engine_root))
    from tgengine import run
    from tgengine.engine import Engine
    from tgengine.utils import load_config

    if Path(run.__file__).resolve().parents[1] != engine_root:
        raise RuntimeError(f"Run in a fresh interpreter to import TGEngine from {engine_root}")
    cfg = load_config(ROOT / "configs/feature_mlp/reddit.yaml")
    cfg["data"].update(root=args.data_root, dataset=args.dataset)
    if args.reference_root:
        reference_model(run)
        cfg["training"].pop("replay_batches")
    cfg["training"].update(epochs=args.epochs, seed=42, device="cuda", eval_strategy="all")
    measurements = {"train_s": [], "eval_s": [], "ap": []}
    train, epoch, evaluate = Engine.train, Engine._train_epoch, Engine._evaluate

    def time_train(engine):
        torch.cuda.synchronize()
        measurements["setup_s"] = perf_counter() - start
        return train(engine)

    def time_epoch(engine):
        torch.cuda.synchronize()
        begin = perf_counter()
        loss = epoch(engine)
        torch.cuda.synchronize()
        measurements["train_s"].append(perf_counter() - begin)
        return loss

    def time_eval(engine, batches):
        torch.cuda.synchronize()
        begin = perf_counter()
        metrics = evaluate(engine, batches)
        torch.cuda.synchronize()
        measurements["eval_s"].append(perf_counter() - begin)
        measurements["ap"].append(metrics["ap"])
        return metrics

    Engine.train, Engine._train_epoch, Engine._evaluate = time_train, time_epoch, time_eval
    torch.cuda.synchronize()
    start = perf_counter()
    try:
        run.train_from_config(cfg)
    finally:
        Engine.train, Engine._train_epoch, Engine._evaluate = train, epoch, evaluate
    measurements["total_s"] = perf_counter() - start
    measurements["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    if len(measurements["train_s"]) > 1:
        measurements["steady_epoch_s"] = statistics.median(measurements["train_s"][1:])
    output = json.dumps(measurements, indent=2)
    print(output)
    if args.output:
        args.output.write_text(output + "\n")


if __name__ == "__main__":
    main()
