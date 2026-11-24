"""Measure dense and distinct host feature transfers on the complete tgbl-comment index."""

import argparse
import json
from contextlib import nullcontext
from unittest.mock import patch
from pathlib import Path

import torch

from benchmarks.speed.bench_full_host_mamba import array
from benchmarks.speed.bench_resident_mamba import measure, sample_history
from tgengine.core import kernels
from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import IndexedHistory
from tgengine.pipeline.negatives import RandomNegative
from tgengine.utils import seed_everything


def payload(graph, batches, pool, k):
    seed_everything(42)
    sampler = RandomNegative(graph.num_nodes, pool)
    start = len(batches[0]) // 2
    slots = valid = distinct = 0
    for i, raw in enumerate(batches[0][start : start + 108]):
        neg = sampler.sample(raw.src, raw.dst, raw.time, graph)
        if i < 12:
            continue
        ids, _, mask = kernels.indexed_recent(
            graph._offsets,
            graph.rows,
            graph.table[2],
            graph.counts,
            torch.cat((raw.src, raw.dst, neg)),
            raw.time.repeat(3),
            k,
        )
        live = ids[mask]
        slots += mask.numel()
        valid += live.numel()
        distinct += torch.unique(live).numel()
    return dict(
        k=k,
        slots=slots,
        valid=valid,
        distinct=distinct,
        dense_feature_bytes=slots * 128,
        unique_feature_bytes=distinct * 128,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--compare-unfused",
        action="store_true",
        help="Include unique transfer with eager GPU reconstruction",
    )
    args = p.parse_args()
    src, dst, ts, feat = (
        array(args.root, name) for name in ("src", "dst", "ts", "int8")
    )
    assert feat.dtype == torch.int8 and feat.shape == (44_314_507, 128)
    ds = TemporalDataset(
        src, dst, ts, feat, None, 62_402_060, len(ts), 31_020_155, 37_667_331
    )
    graph, ev, batches = IndexedHistory.from_dataset(
        ds,
        200,
        128,
        "cuda",
        edge_feature_device="auto",
        edge_feature_scale=1 / 127,
        training_reserve_bytes=torch.cuda.get_device_properties(0).total_memory,
    )
    assert graph.uses_host_edge_features
    pool = torch.unique(dst[: ds.train_end]).cuda()
    reference = sample_history(graph, batches)
    for k in (128, 256):
        print("PAYLOAD", json.dumps(payload(graph, batches, pool, k)), flush=True)
    transfers = (
        ("dense", "unique", "unfused") if args.compare_unfused else ("dense", "unique")
    )
    cases = [
        (k, mode, transfer)
        for k in (128, 256)
        for mode in ("eager", "prefetch")
        for transfer in transfers
    ]
    for rep in range(4):
        rotation = (rep // 2) * (len(cases) // 2)
        ordered = cases[rotation:] + cases[:rotation]
        for k, mode, transfer in reversed(ordered) if rep % 2 else ordered:
            graph.host_feature_transfer = ev.host_feature_transfer = (
                "dense" if transfer == "dense" else "unique"
            )
            if rep == 0 and transfer == "unique":
                assert all(
                    torch.equal(a, b)
                    for a, b in zip(
                        reference, sample_history(graph, batches), strict=True
                    )
                )
            with (
                patch.object(kernels, "unpack_int8_host_features", None)
                if transfer == "unfused"
                else nullcontext()
            ):
                metrics = measure(graph, ev, batches, pool, k, mode)
            assert metrics["finite"] and metrics["timed_updates"] == 96
            print(
                "RESULT",
                json.dumps(dict(k=k, mode=mode, transfer=transfer, rep=rep, **metrics)),
                flush=True,
            )


if __name__ == "__main__":
    main()
