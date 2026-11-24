"""Paired GPU timings for materialization, shared neighbors and historical pool updates."""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import torch

from benchmarks.speed.bench_temporal_ops import measure
from tgengine import DataPipeline, HistoricalNegPool, IndexedHistory, TemporalFeatureMLP, load_dataset
from tgengine.core import kernels, row_materialization
from tgengine.core.edge_encoding import decode_features
from tgengine.core.shared_neighbors import count_shared_neighbors
from tgengine.models.dygmamba import DyGMamba


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset", choices=("reddit", "tgbl-comment"), default="reddit")
    parser.add_argument("--suite", choices=("batch", "recent", "long", "all"), default="batch",
                        help="Use recent for INT8 decoding, long for K=512/1024 membership, all for recent and batch")
    parser.add_argument("--edge-scale", type=float, help="Use the same explicit INT8 encoding on both sides")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.repeats) <= 0 or not torch.cuda.is_available():
        parser.error("Positive window lengths and a CUDA device are required")
    full = args.dataset == "tgbl-comment"
    feature_options = dict(edge_columns=["words", "day_sin", "day_cos"],
                           edge_feature_dtype="int8", edge_feature_scale=0.125) if full else {}
    if args.edge_scale is not None:
        feature_options.update(edge_feature_dtype="int8", edge_feature_scale=args.edge_scale)
    ds = load_dataset(args.dataset, args.data_root, load_eval_negatives=False, **feature_options)
    graph, _, batches = IndexedHistory.from_dataset(ds, 200, ds.edge_feat_dim, "cuda")
    start = len(batches[0]) // 2
    torch.manual_seed(123)
    targets = torch.unique(ds.dst[:ds.train_end]).cuda()
    raw = [replace(b, neg=targets[torch.randint(len(targets), b.src.shape, device="cuda")])
           for b in batches[0][start:start + args.warmup + args.steps]]
    window = 7.0 if full else 86400.0
    results = {}
    report = dict(dataset=args.dataset, events=int(ds.num_edges), nodes=int(ds.num_nodes), device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), steps=args.steps, warmup=args.warmup, repeats=args.repeats,
                  batch_size=200, start_batch=start, window=window, width=ds.edge_feat_dim,
                  storage=str(graph.table[3].dtype), scale=graph.edge_feature_scale, results=results)
    materializer = row_materialization.try_materialize
    indexed_recent = kernels.indexed_recent_features

    def record(name, factory):
        try:
            result = measure(factory, args.steps, args.warmup, args.repeats)
        finally:
            row_materialization.try_materialize = materializer
            kernels.indexed_recent_features = indexed_recent
        results[name] = result
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(name, result["median_ms"], flush=True)

    def select_materializer(mode):
        row_materialization.try_materialize = materializer if mode == "after" else lambda *args: None

    def record_mamba(name, k, sampling_window, select):
        torch.manual_seed(42)
        model = DyGMamba(d_model=64, d_edge=ds.edge_feat_dim, K=k, batch_endpoints=True).cuda()
        if not model.encoder._has_mamba:
            raise RuntimeError("Mamba fast path required")
        model.gather_spec.neighbors.window = sampling_window
        pipeline = DataPipeline(model.gather_spec, graph)
        optimizer = torch.optim.Adam(model.parameters())

        def train_step(model, optimizer, batch):
            optimizer.zero_grad(set_to_none=True)
            loss = model(batch).loss
            loss.backward()
            optimizer.step()
            return loss.detach()

        snapshots = []
        for b in raw:
            select("before")
            baseline = pipeline.prepare(b)
            select("after")
            candidate = pipeline.prepare(b)
            for field in ("src_neighbors", "dst_neighbors", "neg_neighbors"):
                for attr in ("neighbor_ids", "timestamps", "edge_feats", "mask"):
                    torch.testing.assert_close(getattr(getattr(baseline, field), attr),
                                               getattr(getattr(candidate, field), attr), atol=0, rtol=0)
            optimizer.zero_grad(set_to_none=True)
            snapshots.append(deepcopy((model, optimizer)))
            train_step(model, optimizer, baseline)
        del baseline, candidate

        def factory(mode):
            select(mode)
            states = deepcopy(snapshots)
            return lambda i: train_step(*states[i], pipeline.prepare(raw[i]))

        record(name, factory)

    if args.suite in ("recent", "all"):
        if graph.edge_feature_scale is None:
            raise ValueError("This comparison requires INT8 edge features")

        def separate_decode(*args, scale=None):
            ids, times, values, mask = indexed_recent(*args)
            return ids, times, decode_features(values, scale), mask

        def select_recent(mode):
            kernels.indexed_recent_features = indexed_recent if mode == "after" else separate_decode

        nodes = [torch.cat((b.src, b.dst, b.neg)) for b in raw]
        cutoffs = [b.time.repeat(3) for b in raw]
        for k in (128, 256):
            def recent(mode):
                select_recent(mode)
                return lambda i: graph.recent(nodes[i], cutoffs[i], k)
            record(f"recent_k{k}", recent)
            if full:
                record_mamba(f"recent_mamba_train_k{k}", k, None, select_recent)
        if args.suite == "recent":
            return

    for k in ((512, 1024) if args.suite == "long" else (32, 128, 256)):
        queries = [torch.cat((b.src, b.dst)) for b in raw]
        rows = [graph.sample_window(nodes, b.time.repeat(2), window, k) for nodes, b in zip(queries, raw)]
        histories = [graph.neighbors_from_rows(nodes, row, include_edge_feat=False)
                     for nodes, row in zip(queries, rows)]

        def shared(mode):
            def step(i):
                h = histories[i]
                left, right = h.neighbor_ids.chunk(2)
                lm, rm = h.mask.chunk(2)
                return count_shared_neighbors(left, right, lm, rm, use_triton=mode == "after")
            return step

        record(f"shared_k{k}", shared)
        if k == 32 or args.suite == "long":
            continue

        def materialize(mode):
            select_materializer(mode)
            return lambda i: graph.neighbors_from_rows(queries[i], rows[i])

        record(f"materialize_k{k}", materialize)
        if full:
            record_mamba(f"window_mamba_train_k{k}", k, window, select_materializer)

    if full or args.suite == "long":
        return

    def historical(mode, train):
        pool = HistoricalNegPool(ds.num_nodes, pool_size=512)
        update = pool.update if mode == "after" else pool._update_torch
        for b in batches[0][start - 16:start]:
            update(b.src, b.dst)
        if train:
            model = TemporalFeatureMLP(K=64).cuda()
            pipeline = DataPipeline(model.gather_spec, graph)
            optimizer = torch.optim.Adam(model.parameters())

        def step(i):
            b = raw[i]
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss = model(pipeline.prepare(replace(b, neg=pool.sample(b.src, 8)))).loss
                loss.backward()
                optimizer.step()
            update(b.src, b.dst)
            if train:
                return loss.detach()
        return step

    record("reservoir_update", lambda mode: historical(mode, False))
    record("reservoir_train", lambda mode: historical(mode, True))


if __name__ == "__main__":
    main()
