"""Measure full tgbl-comment Mamba training with 128 host-resident edge features."""

import argparse
import ctypes as C
import gc
import json
import math
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import IndexedHistory
from tgengine.engine import APEval, Engine, TrainConfig
from tgengine.models.dygmamba import DyGMamba
from tgengine.pipeline.async_pipeline import AsyncDataPipeline
from tgengine.pipeline.negatives import RandomNegative
from tgengine.utils import seed_everything


class Sample(C.Structure):
    _fields_ = [("timestamp", C.c_ulonglong), ("value", C.c_ulonglong)]


def samples(start, end):
    lib = C.CDLL("libnvidia-ml.so.1")
    assert lib.nvmlInit_v2() == 0
    handle = C.c_void_p()
    driver = C.CDLL("libcuda.so.1")
    address = C.create_string_buffer(32)
    assert driver.cuDeviceGetPCIBusId(address, 32, torch.cuda.current_device()) == 0
    assert lib.nvmlDeviceGetHandleByPciBusId_v2(address, C.byref(handle)) == 0
    results = {}
    for typ, name in [(1, "kernel_busy"), (2, "memory_busy")]:
        buf = (Sample * 512)()
        count, fmt = C.c_uint(512), C.c_int()
        rc = lib.nvmlDeviceGetSamples(
            handle, typ, C.c_ulonglong(start), C.byref(fmt), C.byref(count), buf
        )
        vals = (
            [
                int(x.value & 0xFFFFFFFF)
                for x in buf[: count.value]
                if start < x.timestamp <= end
            ]
            if rc == 0
            else []
        )
        results[name] = dict(rc=rc, values=vals[1:])
    lib.nvmlShutdown()
    return results


def array(root, name):
    return torch.from_numpy(np.load(root / (name + ".npy")))


def decode_int8_history(old):
    def get(*args, **kwargs):
        out = old(*args, **kwargs)
        out.edge_feats = out.edge_feats.float().mul_(1 / 127)
        return out

    return get


def prepare(csv, output):
    import pandas as pd

    output.mkdir(parents=True, exist_ok=True)
    if any(
        (output / (name + ".npy")).exists()
        for name in ("src", "dst", "ts", "fp32", "int8")
    ):
        raise FileExistsError("Choose a fresh output directory for the feature tables")
    data = (
        pd.read_csv(csv, usecols=["src", "dst", "ts", "words"])
        .sort_values("ts")
        .reset_index(drop=True)
    )
    n = len(data)
    assert n == 44_314_507
    for col in ("src", "dst", "ts"):
        np.save(output / (col + ".npy"), np.ascontiguousarray(data[col]))
    features = np.lib.format.open_memmap(
        output / "fp32.npy", mode="w+", shape=(n, 128), dtype="f4"
    )
    codes = np.lib.format.open_memmap(
        output / "int8.npy", mode="w+", shape=(n, 128), dtype="i1"
    )
    hz = np.arange(1, 33, dtype=np.float64)
    squared = 0.0
    worst = 0.0
    checked = 0
    for start in range(0, n, 65536):
        sl = slice(start, min(start + 65536, n))
        x = features[sl]
        for offset, phase in [
            (0, data.ts.values[sl] % 1 * (2 * np.pi)),
            (64, data.words.values[sl]),
        ]:
            angles = phase[:, None] * hz
            x[:, offset : offset + 32] = np.sin(angles)
            x[:, offset + 32 : offset + 64] = np.cos(angles)
        codes[sl] = np.rint(x * 127).astype(np.int8)
        if start >= 31020155:
            error = codes[sl].astype(np.float32) / 127 - x
            squared += np.sum(error * error, dtype=np.float64)
            worst = max(worst, float(np.abs(error).max()))
            checked += error.size
    features.flush()
    codes.flush()
    print(
        json.dumps(
            dict(
                events=n,
                values_checked=checked,
                rmse=(squared / checked) ** 0.5,
                max_abs=worst,
            )
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=["prepare", "timing", "trace"])
    p.add_argument(
        "--csv",
        type=Path,
        help="Chronological full three-column projection from prepare_comment.py",
    )
    p.add_argument(
        "--repeat-fp32",
        action="store_true",
        help="Repeat FP32 timing with the opposite initial order",
    )
    args = p.parse_args()
    if args.mode == "prepare":
        if args.csv is None:
            p.error("--csv is required for prepare")
        return prepare(args.csv, args.root)
    prof = args.mode == "trace"
    root = args.root
    src, dst, ts = (array(root, n) for n in ("src", "dst", "ts"))
    feat = array(root, "fp32")
    ds = TemporalDataset(
        src, dst, ts, feat, None, 62402060, len(ts), 31020155, 37667331
    )
    graph, ev, batches = IndexedHistory.from_dataset(
        ds, 200, 128, "cuda", edge_feature_device="cpu"
    )
    assert (
        graph.uses_host_edge_features
        and graph.table[3] is feat
        and feat.shape == (44314507, 128)
    )
    original = graph.table
    pool = torch.unique(dst[: ds.train_end]).cuda()
    first = len(batches[0]) // 2

    recent = [g.recent for g in [graph, ev]]
    index_select = torch.index_select

    def trace_select(x, *args, **kwargs):
        if x.device.type == "cpu" and x is graph.table[3]:
            with torch.cuda.nvtx.range("host_gather_rows"):
                return index_select(x, *args, **kwargs)
        return index_select(x, *args, **kwargs)

    def with_range(fn, name):
        def wrapped(*args, **kwargs):
            with torch.cuda.nvtx.range(name):
                return fn(*args, **kwargs)

        return wrapped

    if prof:
        torch.cuda.profiler.start()
    replay_rng = {}
    for dtype in ["fp32"] if prof or args.repeat_fp32 else ["fp32", "int8"]:
        if dtype == "int8":
            table = (*original[:3], array(root, "int8"))
            for view, old in zip([graph, ev], recent):
                view.table = table
                view.recent = decode_int8_history(old)
            for b in batches:
                b.table = table
        cases = [(128, False), (128, True), (256, True), (256, False)]
        if args.repeat_fp32:
            cases.reverse()
        for rep, order in enumerate([cases] if prof else [cases, cases[::-1]]):
            for k, prefetch in order:
                gc.collect()
                torch.cuda.empty_cache()
                seed_everything(42)
                model = DyGMamba(
                    d_model=64, d_edge=128, n_layers=2, K=k, batch_endpoints=True
                )
                config = TrainConfig(
                    device="cuda", batch_size=200, async_pipeline=prefetch
                )
                engine = Engine(
                    model,
                    graph,
                    batches[0][first : first + 12],
                    batches[1],
                    batches[2],
                    RandomNegative(ds.num_nodes, pool),
                    APEval(),
                    config,
                    preloaded_eval_graph=ev,
                )
                assert (
                    engine.model.encoder._has_mamba
                    and bool(engine.async_pipeline) == prefetch
                )
                warm = engine._train_epoch()
                torch.cuda.synchronize()
                if prof and not prefetch:
                    replay_rng[k] = torch.cuda.get_rng_state()
                torch.cuda.reset_peak_memory_stats()
                ws = 12 if prof else 96
                engine.train_batches = batches[0][first + 12 : first + 12 + ws]
                label = f"window_{dtype}_{k}_{int(prefetch)}"
                stamp = time.time_ns() // 1000
                with torch.cuda.nvtx.range(label) if prof else nullcontext():
                    with ExitStack() as stack:
                        if prof:
                            stack.enter_context(
                                patch.object(torch, "index_select", trace_select)
                            )
                            for obj, method, label_name in [
                                (engine, "_step", "forward_loss"),
                                (engine, "_backward_step", "backward_update"),
                                (AsyncDataPipeline, "get", "wait_for_prefetch"),
                                (graph, "recent", "history_lookup"),
                            ]:
                                stack.enter_context(
                                    patch.object(
                                        obj,
                                        method,
                                        with_range(getattr(obj, method), label_name),
                                    )
                                )
                        before = time.perf_counter()
                        loss = engine._train_epoch()
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - before
                end = time.time_ns() // 1000
                record = dict(
                    dtype=dtype,
                    k=k,
                    prefetch=prefetch,
                    rep=rep,
                    steps=ws,
                    warmup_loss=warm,
                    loss=loss,
                    elapsed_s=elapsed,
                    allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                )
                if not prof:
                    record["nvml"] = samples(stamp, end)
                    record["val"] = engine._evaluate(batches[1][:8])
                assert math.isfinite(loss)
                print("RESULT " + json.dumps(record), flush=True)
                del engine, model
    if prof:
        torch.cuda.profiler.stop()
        from tgengine.core import kernels

        stats = {}
        for k, state in replay_rng.items():
            torch.cuda.set_rng_state(state)
            sampler = RandomNegative(ds.num_nodes, pool)
            slots = valid = distinct = 0
            for raw in batches[0][first + 12 : first + 24]:
                neg = sampler.sample(raw.src, raw.dst, raw.time, graph)
                nodes = torch.cat((raw.src, raw.dst, neg))
                ids, _, mask = kernels.indexed_recent(
                    graph._offsets,
                    graph.rows,
                    original[2],
                    graph.counts,
                    nodes,
                    raw.time.repeat(3),
                    k,
                )
                event_ids = ids[mask]
                slots += ids.numel()
                valid += event_ids.numel()
                distinct += torch.unique(event_ids).numel()
            stats[k] = dict(slots=slots, valid=valid, distinct_per_batch_sum=distinct)
        (root / "distinct.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    main()
