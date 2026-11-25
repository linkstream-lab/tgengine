"""YAML-driven training runner.

Usage:
    python -m tgengine.run configs/dygformer/uci.yaml
    python -m tgengine.run configs/dygformer/uci.yaml --override training.lr=5e-4
    python -m tgengine.run configs/dygformer/uci.yaml --override training.use_amp=true
"""

from __future__ import annotations

import argparse
import inspect
import math
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
import yaml

from tgengine.utils import load_config, merge_config, seed_everything
from tgengine.utils.logging import check_gpu_memory, validate_config


def _check_keys(section: str, options: dict, allowed) -> None:
    if not isinstance(options, dict):
        raise ValueError(f"{section} must be a mapping")
    for key in options:
        if key not in allowed:
            raise ValueError(f"Unknown setting: {section}.{key}")


def trainable_models():
    from tgengine.models.dygformer import DyGFormer
    from tgengine.models.dygmamba import DyGMamba
    from tgengine.models.feature_mlp import TemporalFeatureMLP
    from tgengine.models.freedyg import FreeDyG
    from tgengine.models.graphmixer import GraphMixer
    from tgengine.models.tgn import TGN

    return {
        "dygformer": DyGFormer,
        "graphmixer": GraphMixer,
        "dygmamba": DyGMamba,
        "freedyg": FreeDyG,
        "feature_mlp": TemporalFeatureMLP,
        "tgn": TGN,
    }


def _model_class(name):
    registry = trainable_models()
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
        return HistoricalNegative(
            num_nodes, pool_size=cfg.get("pool_size", 512), device=device,
            num_negatives=cfg.get("num_negatives", 1),
        )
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


def _dataset_options(data, evaluation):
    options = {key: data[key] for key in ("edge_columns", "node_feature_dtype", "edge_feature_dtype",
                                          "edge_feature_scale") if key in data}
    options["load_eval_negatives"] = evaluation is None or evaluation.get("name") == "mrr"
    return options


def build_index_from_config(config, output, overrides=()):
    from tgengine.core.dataset import load_dataset
    from tgengine.core.storage.persistent_index import write_index

    cfg = _resolve_config(config, overrides)
    data = cfg["data"]
    training = cfg.get("training", {})
    seed_everything(training.get("seed", 42))
    model = _model_class(cfg["model"]["name"])
    options = _dataset_options(data, cfg.get("eval"))
    dataset = load_dataset(data["dataset"], data.get("root", "."), load_features=model.uses_raw_features, **options)
    write_index(output, dataset, training.get("batch_size", 200), name=data["dataset"], data_options=options,
                index_layout=data.get("index_layout", "flat"))
    print(f"Wrote temporal index: {dataset.num_edges:,} events, {dataset.num_nodes:,} nodes")


def train_from_config(cfg: dict) -> dict[str, float]:
    """Train from the same configuration mapping accepted by the YAML CLI."""
    from tgengine.core.dataset import PAD_FEAT_DIM, load_dataset
    from tgengine.core.storage.edge_encoding import validate_edge_feature_encoding
    from tgengine.core.storage.temporal_graph import TemporalGraph
    from tgengine.engine import Engine, TrainConfig
    from tgengine.engine.feature_placement import (
        auto_host_transfer, configure_feature_cache, topology_fits_cuda, training_reserve,
    )

    _check_keys("config", cfg, {"data", "model", "training", "negative_sampling", "sampling", "eval"})
    for section, options in cfg.items():
        if not isinstance(options, dict):
            raise ValueError(f"{section} must be a mapping")
    data_cfg = cfg.get("data", {})
    _check_keys("data", data_cfg, {"root", "dataset", "edge_columns", "compact_edge_features",
                                    "edge_feature_device", "node_feature_dtype", "edge_feature_dtype", "edge_feature_scale",
                                    "training_reserve_gib", "host_feature_transfer", "host_feature_cache_mib",
                                    "index_path", "topology_device", "storage_cache_mib", "storage_cache_policy",
                                    "index_io_advice", "index_layout"})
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
    scale = validate_edge_feature_encoding(data_cfg.get("edge_feature_dtype"), data_cfg.get("edge_feature_scale"))
    stored = data_cfg.get("index_path")
    if "index_io_advice" in data_cfg and stored is None:
        raise ValueError("data.index_io_advice requires data.index_path")
    topology_device = data_cfg.get("topology_device", "auto")
    if topology_device not in ("auto", "device", "cpu"):
        raise ValueError("data.topology_device must be auto, device or cpu")
    storage_mib = data_cfg.get("storage_cache_mib", 0)
    storage_policy = data_cfg.get("storage_cache_policy", "joint")
    if type(storage_mib) not in (int, float) or not math.isfinite(storage_mib) or storage_mib < 0:
        raise ValueError("data.storage_cache_mib must be a finite nonnegative number")
    if storage_policy not in ("fixed", "joint"):
        raise ValueError("data.storage_cache_policy must be fixed or joint")
    if storage_mib and topology_device == "device":
        raise ValueError("data.storage_cache_mib requires host topology")
    if storage_mib:
        topology_device = "cpu"
    feature_device = data_cfg.get("edge_feature_device", "auto")
    if feature_device not in ("auto", "device", "cpu"):
        raise ValueError("data.edge_feature_device must be 'auto', 'device' or 'cpu'")
    transfer = data_cfg.get("host_feature_transfer", "auto")
    if transfer not in ("auto", "dense", "unique"):
        raise ValueError("data.host_feature_transfer must be 'auto', 'dense' or 'unique'")
    cache_mib = data_cfg.get("host_feature_cache_mib", "auto")
    if cache_mib != "auto" and (type(cache_mib) not in (int, float)
                                or not math.isfinite(cache_mib) or cache_mib < 0):
        raise ValueError("data.host_feature_cache_mib must be auto or a nonnegative size in MiB")
    if transfer == "dense" and cache_mib != "auto" and cache_mib > 0:
        raise ValueError("A positive host feature cache requires unique or auto host feature transfer")
    reserve = data_cfg.get("training_reserve_gib")
    if reserve is not None and (type(reserve) not in (int, float) or not math.isfinite(reserve) or reserve < 0):
        raise ValueError("data.training_reserve_gib must be a finite nonnegative number")
    compact_supported = cls.supports_compact_edge_features and (columns is not None or scale is not None)

    sampling = cfg.get("sampling", {})
    _check_keys("sampling", sampling, {"window", "strategy"})

    train_cfg = cfg.get("training", {})
    _check_keys("training", train_cfg, inspect.signature(TrainConfig).parameters)
    config = TrainConfig(**train_cfg)
    validate_config(config)
    device = config.device
    batch_size = config.batch_size

    neg_cfg = cfg.get("negative_sampling", {})
    neg_name = neg_cfg.get("name", "random")
    neg_options = {
        "random": (), "historical": ("pool_size", "num_negatives"), "in_batch": ("mix_random",),
    }
    if neg_name not in neg_options:
        raise ValueError(f"Unknown negative_sampling.name: {neg_name}")
    _check_keys("negative_sampling", neg_cfg, ("name", *neg_options[neg_name]))
    num_negatives = neg_cfg.get("num_negatives", 1)
    if type(num_negatives) is not int or num_negatives < 1:
        raise ValueError("negative_sampling.num_negatives must be a positive integer")
    eval_cfg = cfg.get("eval", {})
    eval_options = {"ap": ("include_auc",), "three_way": (), "mrr": ()}
    eval_name = eval_cfg.get("name", "ap")
    if eval_name not in eval_options:
        raise ValueError(f"Unknown eval.name: {eval_name}")
    _check_keys("eval", eval_cfg, ("name", *eval_options[eval_name]))

    seed_everything(config.seed)
    using_cuda = torch.device(device).type == "cuda"
    if storage_mib and not using_cuda:
        raise ValueError("The shared storage cache requires CUDA training")
    compact = data_cfg.get("compact_edge_features", compact_supported and using_cuda)
    if type(compact) is not bool or (compact and not compact_supported):
        raise ValueError("data.compact_edge_features requires edge_columns or an encoded table and a supporting model")
    if using_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    options = _dataset_options(data_cfg, cfg.get("eval"))
    if stored is not None:
        from tgengine.core.storage.persistent_index import PersistentIndex
        stored = PersistentIndex(stored, expected_dataset=data_cfg["dataset"],
                                 features=cls.uses_raw_features, negatives=options["load_eval_negatives"],
                                 io_advice=data_cfg.get("index_io_advice", "normal"))
        if data_cfg.get("index_layout", stored.index_layout) != stored.index_layout:
            raise ValueError("data.index_layout does not match the snapshot layout")
        stored.check_options(options)
        ds = stored.dataset
    else:
        ds = load_dataset(data_cfg["dataset"], data_cfg.get("root", "."), load_features=cls.uses_raw_features, **options)
    scale = ds.edge_feature_scale
    if ds.edge_feat is not None:
        encoding = f"INT8, scale={scale:.9g}" if scale is not None else "FP32"
        print(f"Edge feature storage: {encoding}")
    width = ds.edge_feat_dim if columns is None else max(PAD_FEAT_DIM, ds.edge_feat_dim)
    if scale is not None and data_cfg["dataset"].startswith("tgbl-"):
        width = max(PAD_FEAT_DIM, ds.edge_feat_dim)
    if (columns is not None or scale is not None) and "d_edge" in inspect.signature(cls).parameters:
        width = model_cfg.get("d_edge", width)
        if type(width) is not int or width < ds.edge_feat_dim:
            raise ValueError("model.d_edge must cover every selected edge column")
    train_dst = ds.dst[:ds.train_end]
    valid_dst_nodes = None if stored is None else stored.arrays.get("training_destinations")
    if valid_dst_nodes is None:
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
        model_cfg.setdefault("node_feat", ds.decoded_node_features())
    if "node_raw_features" in inspect.signature(cls).parameters:
        model_cfg.setdefault("node_raw_features", ds.decoded_node_features())
    if using_cuda and name == "dygmamba":
        model_cfg.setdefault("batch_endpoints", True)
    model = cls(**model_cfg)
    if sampling:
        if model.gather_spec.time_windows and not model.gather_spec.neighbors.for_nodes:
            raise ValueError("sampling controls neighbor sequences; this model uses only model.time_windows")
        neighbors = replace(model.gather_spec.neighbors, **sampling)
        model.gather_spec = replace(model.gather_spec, neighbors=neighbors)
    neg_strategy = _build_neg_strategy(neg_cfg, dataset_info, device)
    if compact and ds.edge_feat_dim < width:
        model.compact_edge_width = ds.edge_feat_dim
    k = model.gather_spec.neighbors.k
    print(f"Model: {name}, K={k}, parameters={sum(p.numel() for p in model.parameters()):,}")
    eval_graph = None
    cache_trial = None
    indexable = ds.num_edges > 0 and ds.node_labels is None and ds.edge_labels is None
    needs_window_index = bool(model.gather_spec.time_windows or model.gather_spec.neighbors.window is not None)
    indexed = (stored is not None or topology_device == "cpu" or needs_window_index or columns is not None or feature_device != "auto" or
               (indexable and ds.edge_feat is not None and
                (using_cuda or scale is not None or "edge_feature_device" in data_cfg)))
    if not indexed:
        if scale is not None and feature_device == "auto":
            print("This split uses decoded event batches and the standard history graph.")
        warning = check_gpu_memory(ds.num_nodes, k, ds.edge_feat_dim, device)
        if warning:
            print(warning)
        graph = TemporalGraph(ds.num_nodes, edge_feat_dim=ds.edge_feat_dim, device=device)
        batches = [ds.get_batches(split, batch_size, device) for split in ("train", "val", "test")]
    else:
        from tgengine.core.storage.indexed_history import IndexedHistory, build_index_arrays

        graph_width = ds.edge_feat_dim if compact else width
        model.to(device)
        auto_topology = using_cuda and topology_device == "auto" and indexable
        needs_reserve = using_cuda and (feature_device != "device" or auto_topology)
        reserve_bytes = training_reserve(model, model_cfg, config, graph_width, reserve) if needs_reserve else 0
        layout = stored.layout if stored is not None else None
        if auto_topology:
            if layout is None:
                layout = build_index_arrays(ds, batch_size, scale)
            topology_device = "device" if topology_fits_cuda(layout, ds, device, reserve_bytes, feature_device) else "cpu"

        history_args = dict(edge_feature_device=feature_device, edge_feature_scale=scale,
                            training_reserve_bytes=reserve_bytes, stored_index=layout,
                            host_feature_transfer="dense" if transfer == "auto" else transfer)
        if topology_device != "cpu":
            try:
                graph, eval_graph, batches = IndexedHistory.from_dataset(ds, batch_size, graph_width, device, **history_args)
            except torch.OutOfMemoryError:
                if not auto_topology:
                    raise
                topology_device = "cpu"
        if topology_device == "cpu":
            from tgengine.core.storage.host_history import HostIndexedHistory

            if stored is not None:
                history_args.update(block_times=stored.block_times, adjacency_pages=stored.adjacency_pages)
            graph, eval_graph, batches = HostIndexedHistory.from_dataset(ds, batch_size, graph_width, device, **history_args)
        if using_cuda:
            on_host = graph.uses_host_edge_features
            pool = neg_strategy.valid_dst_nodes if neg_name == "random" else None
            if on_host and transfer == "auto":
                host_transfer = ("unique" if cache_mib != "auto" and cache_mib > 0
                                 else ("unique" if graph.uses_host_topology else
                                       auto_host_transfer(graph, batches[0], model.gather_spec.neighbors, pool)))
                graph.host_feature_transfer = eval_graph.host_feature_transfer = host_transfer
            if storage_mib:
                if cache_mib not in (0, "auto"):
                    raise ValueError("Select one of data.storage_cache_mib and data.host_feature_cache_mib")
                free, _ = torch.cuda.mem_get_info(graph.device)
                budget = min(int(storage_mib * 2**20), max(0, free - reserve_bytes))
                graph.configure_extent_cache(budget, storage_policy)
                eval_graph.extent_cache = graph.extent_cache
                print(f"Storage cache: {budget / 2**20:.1f} MiB ({storage_policy})")
            elif on_host and host_transfer == "unique" and (not config.distributed or cache_mib != "auto"):
                cache_trial = configure_feature_cache(
                    graph, batches[0], model.gather_spec.neighbors, pool, cache_mib, reserve_bytes
                )
            if "replay_batches" not in train_cfg:
                config.replay_batches = model.supports_batch_replay and neg_name == "random"
                if config.replay_batches and on_host:
                    free, _ = torch.cuda.mem_get_info(graph.device)
                    # Capture retains static inputs and its own backward workspace.
                    estimated = training_reserve(model, model_cfg, config, graph_width, None)
                    config.replay_batches = free >= max(reserve_bytes, 2 * estimated)
            if "skip_empty_histories" not in train_cfg:
                config.skip_empty_histories = config.replay_batches and model.supports_empty_history_compaction
            print(f"Topology index: {graph.rows.device}")
            print(f"Edge table: {graph.table[3].dtype} on {graph.table[3].device}, "
                  f"{graph.table[3].nbytes / 2**30:.3f} GiB; training reserve {reserve_bytes / 2**30:.2f} GiB")
            if on_host:
                print(f"Host feature transfer: {host_transfer}, cache={graph.host_feature_cache_bytes / 2**20:.1f} MiB, "
                      f"prefetch={config.async_pipeline}")
                if cache_trial is not None:
                    print(f"Host cache trial budget: {cache_trial.budget / 2**20:.1f} MiB")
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
        inductive_edges=ds.inductive_edges if eval_graph is None else None,
        preloaded_eval_graph=eval_graph,
    )
    if indexed and using_cuda:
        engine.host_cache_trial = cache_trial
        print(f"Batch replay={engine._replay_batches}, prepared replay={engine._prepared_replay_batches}, "
              f"skip empty histories={engine._skip_empty_histories}")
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


def _parse_overrides(override_strs: Iterable[str]) -> dict:
    """Parse 'a.b.c=value' overrides into nested dict."""
    result: dict = {}
    for s in override_strs:
        if "=" not in s:
            raise ValueError(f"Override must be key=value, got: {s}")
        key, val = s.split("=", 1)
        parts = key.split(".")
        if not all(part and part == part.strip() for part in parts):
            raise ValueError(f"Override has an invalid dotted key: {key!r}")

        parsed_val: Any
        if val.lower() in ("true", "yes"):
            parsed_val = True
        elif val.lower() in ("false", "no"):
            parsed_val = False
        elif val.startswith("[") and val.endswith("]"):
            parsed_val = yaml.safe_load(val)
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

        d = result
        for part in parts[:-1]:
            d = d.setdefault(part, {})
            if not isinstance(d, dict):
                raise ValueError(f"Override {key!r} conflicts with another override")
        if isinstance(d.get(parts[-1]), dict):
            raise ValueError(f"Override {key!r} conflicts with another override")
        d[parts[-1]] = parsed_val

    return result


def _resolve_config(path: str | Path, overrides: Iterable[str]) -> dict:
    cfg = load_config(path)
    if not isinstance(cfg, dict):
        raise ValueError(f"Training configuration {path} must contain a YAML mapping")
    return merge_config(cfg, _parse_overrides(overrides))


def train_from_yaml(path: str | Path, overrides=()) -> dict[str, float]:
    return train_from_config(_resolve_config(path, overrides))


def _run_config_cli(config: str, overrides: Iterable[str], *, show_config: bool = False) -> None:
    try:
        cfg = _resolve_config(config, overrides)
    except (FileNotFoundError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(f"Error: {exc}") from None
    if show_config:
        print(yaml.safe_dump(cfg, sort_keys=False), end="")
    else:
        train_from_config(cfg)


def main():
    parser = argparse.ArgumentParser(
        description="TGEngine YAML-driven trainer",
        epilog="Run 'tgengine list-configs' to see bundled preset IDs.",
    )
    parser.add_argument("config", help="YAML file path or bundled preset ID")
    parser.add_argument("--override", "-o", metavar="KEY=VALUE", nargs="*", default=[],
                        help="Override a YAML setting by its dotted key")
    args = parser.parse_args()

    _run_config_cli(args.config, args.override)


if __name__ == "__main__":
    main()
