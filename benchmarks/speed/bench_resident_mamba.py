"""Compare host and CUDA INT8 history with the full-host benchmark's training window."""

import argparse
import gc
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.speed.bench_full_host_mamba import array, decode_int8_history
from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import IndexedHistory
from tgengine.engine import APEval, Engine, TrainConfig
from tgengine.models.dygmamba import DyGMamba
from tgengine.pipeline.negatives import RandomNegative
from tgengine.utils import seed_everything


def updates(engine):
    return max(
        (int(s["step"]) for s in engine.optimizer.state.values() if "step" in s),
        default=0,
    )


def measure(graph, ev, batches, pool, k, mode):
    gc.collect()
    torch.cuda.empty_cache()
    seed_everything(42)
    model = DyGMamba(d_model=64, d_edge=128, n_layers=2, K=k, batch_endpoints=True)
    config = TrainConfig(
        device="cuda",
        batch_size=200,
        async_pipeline=mode == "prefetch",
        amp_dtype={"amp": "fp16", "bf16": "bf16"}.get(mode),
        replay_batches=mode in ("replay", "compact"),
        skip_empty_histories=mode == "compact",
    )
    first = len(batches[0]) // 2
    engine = Engine(
        model,
        graph,
        batches[0][first : first + 12],
        batches[1],
        batches[2],
        RandomNegative(graph.num_nodes, pool),
        APEval(),
        config,
        preloaded_eval_graph=ev,
    )
    if mode == "bf16":
        # The original precision comparison used the same loss scaler in both AMP arms.
        engine.scaler = torch.amp.GradScaler("cuda")
    assert engine.model.encoder._has_mamba and all(
        p.dtype == torch.float32 for p in model.parameters()
    )
    assert (
        bool(engine.async_pipeline) == config.async_pipeline
        and engine._replay_batches == config.replay_batches
    )
    assert engine._skip_empty_histories == config.skip_empty_histories
    warm_loss = engine._train_epoch()
    warm_updates = updates(engine)
    engine.train_batches = batches[0][first + 12 : first + 108]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    loss = engine._train_epoch()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    allocated, reserved = (
        torch.cuda.max_memory_allocated(),
        torch.cuda.max_memory_reserved(),
    )
    timed_updates = updates(engine) - warm_updates
    with patch.object(engine, "_amp_dtype", None):
        ap = engine._evaluate(batches[1][:8])["ap"]
    finite = all(map(math.isfinite, (warm_loss, loss, ap)))
    if not config.use_amp:
        assert finite and warm_updates == 12 and timed_updates == 96
    return dict(
        elapsed_s=elapsed,
        peak_allocated_bytes=allocated,
        peak_reserved_bytes=reserved,
        warm_loss=warm_loss if math.isfinite(warm_loss) else None,
        loss=loss if math.isfinite(loss) else None,
        finite=finite,
        warm_updates=warm_updates,
        timed_updates=timed_updates,
        val_ap=ap if math.isfinite(ap) else None,
        final_loss_scale=engine.scaler.get_scale(),
    )


def sample_history(graph, batches):
    raw = batches[0][len(batches[0]) // 2 + 12]
    nodes = torch.cat((raw.src[:16], raw.dst[:16]))
    sample = []
    for k in (128, 256):
        out = graph.recent(nodes, raw.time[:16].repeat(2), k)
        assert out.mask.any()
        sample.extend(
            t.cpu()
            for t in (out.neighbor_ids, out.timestamps, out.edge_feats, out.mask)
        )
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--placement-comparison",
        action="store_true",
        help="Repeat only the two host baselines and their resident FP32 controls",
    )
    group.add_argument(
        "--amp-comparison",
        action="store_true",
        help="Run resident eager FP32, FP16 AMP and BF16 AMP only",
    )
    args = parser.parse_args()
    src, dst, ts, feat = (array(args.root, n) for n in ("src", "dst", "ts", "int8"))
    assert feat.shape == (44_314_507, 128) and feat.dtype == torch.int8
    ds = TemporalDataset(
        src, dst, ts, feat, None, 62_402_060, len(ts), 31_020_155, 37_667_331
    )
    graph, ev, batches = IndexedHistory.from_dataset(
        ds, 200, 128, "cuda", edge_feature_device="cpu"
    )
    pool = torch.unique(dst[: ds.train_end]).cuda()
    host = graph.table
    for view in (ev, graph):
        view.recent = decode_int8_history(view.recent)
    sample = sample_history(graph, batches)
    host_cases = [(128, "eager"), (256, "prefetch")]
    modes = ("eager", "amp", "replay", "compact")
    if args.amp_comparison:
        modes = ("eager", "amp", "bf16")
    elif args.placement_comparison:
        modes = ("eager",)
    gpu_cases = [(k, mode) for mode in modes for k in (128, 256)]
    for rep in range(4 if args.placement_comparison else 2):
        placements = ("host", "cuda") if rep % 2 == 0 else ("cuda", "host")
        if args.amp_comparison:
            placements = ("cuda",)
        for placement in placements:
            table = host if placement == "host" else (*host[:3], feat.cuda())
            for reader in (graph, ev, *batches):
                reader.table = table
            if placement == "cuda":
                assert all(
                    torch.equal(a, b)
                    for a, b in zip(sample, sample_history(graph, batches), strict=True)
                )
            cases = host_cases if placement == "host" else gpu_cases
            if rep % 2:
                cases = reversed(cases)
            for k, mode in cases:
                case = dict(placement=placement, k=k, mode=mode, rep=rep)
                print("CASE", json.dumps(case), flush=True)
                metrics = measure(graph, ev, batches, pool, k, mode)
                print("RESULT", json.dumps(case | metrics), flush=True)
            for reader in (graph, ev, *batches):
                reader.table = host
            del table


if __name__ == "__main__":
    main()
