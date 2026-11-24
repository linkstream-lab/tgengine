"""Summarize a single-GPU bench_prefetch_schedule Nsight Systems SQLite export."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def union_ns(spans):
    total = 0
    right = 0
    for start, end in sorted(spans):
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def summarize(db):
    (start, end, label), = db.execute(
        "SELECT start, end, text FROM NVTX_EVENTS WHERE text GLOB 'steady_*'"
    )
    ranges = list(db.execute(
        "SELECT text, start, end, globalTid FROM NVTX_EVENTS "
        "WHERE text IN ('model_forward_and_loss', 'model_backward') AND start >= ? AND end <= ?",
        (start, end),
    ))
    kernels = list(db.execute(
        "SELECT k.start, k.end, k.streamId, r.start, r.globalTid "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r "
        "ON k.correlationId = r.correlationId WHERE k.start >= ? AND k.end <= ?",
        (start, end),
    ))
    forwards = [(s, e, tid) for op, s, e, tid in ranges if op == "model_forward_and_loss"]
    backwards = [(s, e) for op, s, e, _ in ranges if op == "model_backward"]
    if not forwards or len(forwards) != len(backwards):
        raise ValueError(f"Incomplete forward/backward ranges in {label}")
    forward_spans = []
    streams = set()
    for s, e, stream, launch, thread in kernels:
        if any(tid == thread and launch is not None and a <= launch < b for a, b, tid in forwards):
            streams.add(stream)
            forward_spans.append((s, e))
    # Autograd can launch backward kernels from another host thread on the model stream.
    backward_spans = [
        (s, e) for s, e, stream, launch, _ in kernels
        if stream in streams and launch is not None and any(a <= launch < b for a, b in backwards)
    ]
    if not forward_spans or not backward_spans:
        raise ValueError(f"Missing correlated model kernels in {label}")
    copies = list(db.execute(
        "SELECT start, end, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start >= ? AND end <= ?",
        (start, end),
    ))
    sets = list(db.execute(
        "SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE start >= ? AND end <= ?",
        (start, end),
    ))
    device_kernels = [(s, e) for s, e, *_ in kernels]
    model = forward_spans + backward_spans
    h2d = [(s, e) for s, e, kind in copies if kind == 1]
    preparation = list(db.execute(
        "SELECT start, end FROM NVTX_EVENTS WHERE text IN ('load_batch', 'prepare_batch') "
        "AND start >= ? AND end <= ?", (start, end),
    ))
    wall = end - start
    overlap = union_ns(h2d) + union_ns(model) - union_ns(h2d + model)
    return {
        "window": label, "steps": len(forwards), "wall_ms": wall / 1e6,
        "model_kernel_pct": 100 * union_ns(model) / wall,
        "all_kernel_pct": 100 * union_ns(device_kernels) / wall,
        "device_active_pct": 100 * union_ns(device_kernels + [(s, e) for s, e, _ in copies] + sets) / wall,
        "h2d_ms": union_ns(h2d) / 1e6, "h2d_overlapping_model_ms": overlap / 1e6,
        "host_preparation_ms": union_ns(preparation) / 1e6,
        "host_preparation_overlapping_model_ms": (
            union_ns(preparation) + union_ns(model) - union_ns(preparation + model)
        ) / 1e6,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    results = []
    for path in parser.parse_args().files:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            results.append(summarize(db))
    print(json.dumps(results, indent=2))
