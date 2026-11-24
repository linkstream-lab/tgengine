"""YAML-driven training runner.

Usage:
    python -m tgengine.run configs/dygformer/uci.yaml
    python -m tgengine.run configs/dygformer/uci.yaml --override training.lr=5e-4
    python -m tgengine.run configs/dygformer/uci.yaml --override training.use_amp=true
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from tgengine.utils import load_config, merge_config, seed_everything
from tgengine.utils.logging import check_gpu_memory, validate_config


def _check_keys(section: str, options: dict, allowed) -> None:
    if not isinstance(options, dict):
        raise ValueError(f"{section} must be a mapping")
    for key in options:
        if key not in allowed:
            raise ValueError(f"Unknown setting: {section}.{key}")


def _model_class(name):
    from tgengine.models.dygformer import DyGFormer
    from tgengine.models.dygmamba import DyGMamba
    from tgengine.models.feature_mlp import TemporalFeatureMLP
    from tgengine.models.freedyg import FreeDyG
    from tgengine.models.graphmixer import GraphMixer
    from tgengine.models.tgn import TGN

    registry = {
        "dygformer": DyGFormer,
        "graphmixer": GraphMixer,
        "dygmamba": DyGMamba,
        "freedyg": FreeDyG,
        "feature_mlp": TemporalFeatureMLP,
        "tgn": TGN,
    }
    if name not in registry:
        raise ValueError(f"Unknown model: {name}. Available: {list(registry)}")

    return registry[name]


def _build_neg_strategy(cfg: dict, dataset_info: dict, device: str):
    """Instantiate a negative sampling strategy from config."""
    from tgengine.pipeline.negatives import (
        HistoricalNegative, InBatchNegative, RandomNegative,
    )

    name = cfg.get("name", "random")
    num_nodes = dataset_info["num_nodes"]

    valid_dst = dataset_info.get("valid_dst_nodes")
    if valid_dst is not None and (name == "random" or cfg.get("mix_random", 0.0)):
        valid_dst = valid_dst.to(device)
    if name == "random":
        return RandomNegative(num_nodes, valid_dst_nodes=valid_dst)
    elif name == "in_batch":
        mix_random = cfg.get("mix_random", 0.0)
        return InBatchNegative(num_nodes, mix_random=mix_random,
                               valid_dst_nodes=valid_dst)
    elif name == "historical":
        pool_size = cfg.get("pool_size", 512)
        return HistoricalNegative(num_nodes, pool_size=pool_size, device=device)
    else:
        raise ValueError(f"Unknown neg strategy: {name}")


# ---------------------------------------------------------------------------
# Eval protocol registry
# ---------------------------------------------------------------------------

def _build_eval_protocol(cfg: dict, dataset_info: dict, device: str):
    """Instantiate an eval protocol from config."""
    from tgengine.engine import APEval, MRREval, ThreeWayEval

    name = cfg.get("name", "ap")

    if name == "ap":
        return APEval(include_auc=cfg.get("include_auc", False))
    elif name == "three_way":
        inductive_nodes = dataset_info.get("inductive_nodes",
                                           torch.empty(0, dtype=torch.long))
        return ThreeWayEval(dataset_info["num_nodes"], inductive_nodes, device=device)
    elif name == "mrr":
        neg_lists = dataset_info.get("neg_lists")
        if neg_lists is None:
            raise ValueError("MRREval requires neg_lists in dataset_info")
        return MRREval(neg_lists)
    else:
        raise ValueError(f"Unknown eval protocol: {name}")


def train_from_config(cfg: dict) -> dict[str, float]:
    """Train from the same configuration mapping accepted by the YAML CLI."""
    from tgengine.core.dataset import PAD_FEAT_DIM, load_dataset
    from tgengine.core.temporal_graph import TemporalGraph
    from tgengine.engine import Engine, TrainConfig

    _check_keys("config", cfg, {"data", "model", "training", "negative_sampling", "eval"})
    for section, options in cfg.items():
        if not isinstance(options, dict):
            raise ValueError(f"{section} must be a mapping")
    data_cfg = cfg.get("data", {})
    _check_keys("data", data_cfg, {"root", "dataset", "edge_columns", "compact_edge_features", "edge_feature_device"})
    if not data_cfg.get("dataset"):
        raise ValueError("Missing data.dataset")

    model_cfg = dict(cfg.get("model", {}))
    name = model_cfg.pop("name", None)
    if not name:
        raise ValueError("Missing model.name")
    cls = _model_class(name)
    _check_keys("model", model_cfg, inspect.signature(cls).parameters)
    if "K" in model_cfg and (type(model_cfg["K"]) is not int or model_cfg["K"] < 1):
        raise ValueError("model.K must be a positive integer")
    columns = data_cfg.get("edge_columns")
    feature_device = data_cfg.get("edge_feature_device", "device")
    if feature_device not in ("device", "cpu"):
        raise ValueError("data.edge_feature_device must be 'device' or 'cpu'")
    compact = data_cfg.get("compact_edge_features", False)
    if type(compact) is not bool:
        raise ValueError("data.compact_edge_features must be a boolean")
    if compact and (columns is None or not cls.supports_compact_edge_features):
        raise ValueError("data.compact_edge_features requires edge_columns and a supporting model")

    train_cfg = cfg.get("training", {})
    _check_keys("training", train_cfg, inspect.signature(TrainConfig).parameters)
    config = TrainConfig(**train_cfg)
    validate_config(config)
    device = config.device
    batch_size = config.batch_size

    neg_cfg = cfg.get("negative_sampling", {})
    neg_name = neg_cfg.get("name", "random")
    neg_options = {"random": (), "historical": ("pool_size",), "in_batch": ("mix_random",)}
    if neg_name not in neg_options:
        raise ValueError(f"Unknown negative_sampling.name: {neg_name}")
    _check_keys("negative_sampling", neg_cfg, ("name", *neg_options[neg_name]))
    eval_cfg = cfg.get("eval", {})
    eval_options = {"ap": ("include_auc",), "three_way": (), "mrr": ()}
    eval_name = eval_cfg.get("name", "ap")
    if eval_name not in eval_options:
        raise ValueError(f"Unknown eval.name: {eval_name}")
    _check_keys("eval", eval_cfg, ("name", *eval_options[eval_name]))

    seed_everything(config.seed)
    using_cuda = torch.device(device).type == "cuda"
    if using_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    options = {"load_eval_negatives": "eval" not in cfg or eval_name == "mrr"}
    if columns is not None:
        options["edge_columns"] = columns
    ds = load_dataset(data_cfg["dataset"], data_cfg.get("root", "."), load_features=cls.uses_raw_features, **options)
    width = ds.edge_feat_dim if columns is None else max(PAD_FEAT_DIM, ds.edge_feat_dim)
    if columns is not None and cls.supports_compact_edge_features:
        width = model_cfg.get("d_edge", width)
        if type(width) is not int or width < ds.edge_feat_dim:
            raise ValueError("model.d_edge must cover every selected edge column")
    train_dst = ds.dst[:ds.train_end]
    valid_dst_nodes = torch.unique(train_dst)
    dataset_info: dict[str, Any] = {
        "num_nodes": ds.num_nodes,
        "valid_dst_nodes": valid_dst_nodes,
    }

    # Auto-detect fixed neg samples → default to MRR eval
    if ds.test_neg_candidates is not None:
        dataset_info["neg_lists"] = ds.test_neg_candidates
        if "eval" not in cfg:
            eval_cfg = {"name": "mrr"}
            print("  Auto-selected MRR eval (fixed negative candidates detected)")

    if "d_edge" in inspect.signature(cls).parameters:
        model_cfg.setdefault("d_edge", width)
    if name in ("dygformer", "tgn"):
        model_cfg.setdefault("num_nodes", ds.num_nodes)
    if name == "dygformer":
        model_cfg.setdefault("node_feat", ds.node_feat)
    if "node_raw_features" in inspect.signature(cls).parameters:
        model_cfg.setdefault("node_raw_features", ds.node_feat)
    model = cls(**model_cfg)
    if compact and ds.edge_feat_dim < width:
        model.compact_edge_width = ds.edge_feat_dim
    k = model.gather_spec.neighbors.k
    print(f"Model: {name}, K={k}, parameters={sum(p.numel() for p in model.parameters()):,}")
    eval_graph = None
    if columns is None and "edge_feature_device" not in data_cfg:
        warning = check_gpu_memory(ds.num_nodes, k, ds.edge_feat_dim, device)
        if warning:
            print(warning)
        graph = TemporalGraph(ds.num_nodes, edge_feat_dim=ds.edge_feat_dim, device=device)
        batches = [ds.get_batches(split, batch_size, device) for split in ("train", "val", "test")]
    else:
        from tgengine.core.indexed_history import IndexedHistory
        graph_width = ds.edge_feat_dim if compact else width
        graph, eval_graph, batches = IndexedHistory.from_dataset(
            ds, batch_size, graph_width, device, edge_feature_device=feature_device,
        )
        if using_cuda and feature_device == "cpu" and config.replay_batches:
            print("Host-backed edge features use eager training for CPU row lookup.")
    neg_strategy = _build_neg_strategy(neg_cfg, dataset_info, device)
    eval_protocol = _build_eval_protocol(eval_cfg, dataset_info, device)

    engine = Engine(
        model=model,
        graph=graph,
        train_batches=batches[0],
        val_batches=batches[1],
        test_batches=batches[2],
        neg_strategy=neg_strategy,
        eval_protocol=eval_protocol,
        config=config,
        inductive_edges=ds.inductive_edges,
        preloaded_eval_graph=eval_graph,
    )
    del train_dst, ds
    engine.logger.dataset_name = data_cfg['dataset']

    if using_cuda:
        torch.cuda.synchronize(device)
    ready = perf_counter()
    best = engine.train()
    if using_cuda:
        torch.cuda.synchronize(device)
    print(f"Setup: {ready - start:.2f}s | Train and eval: {perf_counter() - ready:.2f}s")
    if using_cuda:
        print(f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB")
    return best


def _parse_overrides(override_strs: list[str]) -> dict:
    """Parse 'a.b.c=value' overrides into nested dict."""
    result: dict = {}
    for s in override_strs:
        if "=" not in s:
            raise ValueError(f"Override must be key=value, got: {s}")
        key, val = s.split("=", 1)
        # Auto-cast value
        parsed_val: Any
        if val.lower() in ("true", "yes"):
            parsed_val = True
        elif val.lower() in ("false", "no"):
            parsed_val = False
        elif val.lower() in ("null", "none"):
            parsed_val = None
        else:
            try:
                parsed_val = int(val)
            except ValueError:
                try:
                    parsed_val = float(val)
                except ValueError:
                    parsed_val = val

        # Build nested dict from dotted key
        parts = key.split(".")
        d = result
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = parsed_val

    return result


def train_from_yaml(path: str | Path, overrides=()) -> dict[str, float]:
    cfg = merge_config(load_config(path), _parse_overrides(overrides))
    return train_from_config(cfg)


def main():
    parser = argparse.ArgumentParser(description="TGEngine YAML-driven trainer")
    parser.add_argument("config", type=str, help="Path to YAML config file")
    parser.add_argument("--override", "-o", nargs="*", default=[],
                        help="Override config values: key.path=value")
    args = parser.parse_args()

    train_from_yaml(args.config, args.override)


if __name__ == "__main__":
    main()
