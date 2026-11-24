"""Summarize CPU feature gathers, H2D copies and training graph kernels in Nsight SQLite exports."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from benchmarks.speed.analyze_prefetch_trace import union_ns


def overlap_ms(first, second):
    return (union_ns(first) + union_ns(second) - union_ns(first + second)) / 1e6


def summarize(db):
    (start, end), = db.execute("SELECT start, end FROM NVTX_EVENTS WHERE text GLOB 'steady_*'")
    bounds = (start, end)
    gather = list(db.execute("SELECT start, end FROM NVTX_EVENTS WHERE text='gather_pinned_feature_rows'"
                             " AND start>=? AND end<=?", bounds))
    replay = list(db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphNodeId>0"
                             " AND start>=? AND end<=?", bounds))
    copies = list(db.execute("SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1"
                             " AND start>=? AND end<=?", bounds))
    if not gather or not replay or not copies:
        raise ValueError("Need CPU gather ranges, graph node kernels and H2D copies in the steady window")
    h2d = [(s, e) for s, e, _ in copies]
    return dict(wall_ms=(end - start) / 1e6, h2d_bytes=sum(n for _, _, n in copies), copies=len(h2d),
                h2d_ms=union_ns(h2d) / 1e6, host_gather_ms=union_ns(gather) / 1e6,
                replay_kernel_ms=union_ns(replay) / 1e6, h2d_during_gather_ms=overlap_ms(h2d, gather),
                h2d_during_training_ms=overlap_ms(h2d, replay),
                gather_during_training_ms=overlap_ms(gather, replay))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for path in parser.parse_args().files:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            print(json.dumps(dict(file=path.name, **summarize(db))))
