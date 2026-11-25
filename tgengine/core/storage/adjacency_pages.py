"""File-backed adjacency records with page-local timestamps and neighbors."""

import mmap

import numpy as np


PAGE_BYTES = 4096
_BUILD_ROWS = 1 << 18


def _id_dtype(count):
    return np.int32 if count <= np.iinfo(np.int32).max else np.int64


def record_dtype(time_dtype, num_events, num_nodes):
    fields = [("time", time_dtype), ("row", _id_dtype(num_events)), ("neighbor", _id_dtype(num_nodes))]
    layout = np.dtype(fields, align=True)
    return np.dtype(dict(names=layout.names, formats=[layout[key] for key in layout.names],
                         offsets=[layout.fields[key][1] for key in layout.names],
                         itemsize=1 << (layout.itemsize - 1).bit_length()))


def lower_bound(start, stop, cutoffs, read):
    lo, hi = np.broadcast_arrays(start, stop, cutoffs)[:2]
    lo, hi = lo.copy(), hi.copy()
    cutoffs = np.broadcast_to(cutoffs, lo.shape)
    while (active := lo < hi).any():
        mid = lo[active] + (hi[active] - lo[active]) // 2
        below = read(mid) < cutoffs[active]
        lo[active] = np.where(below, mid + 1, lo[active])
        hi[active] = np.where(below, hi[active], mid)
    return lo


def cutoff_rank(start, stop, cutoff, block_times, block_rows, read):
    if block_times.size:
        first = (start + block_rows - 1) // block_rows
        last = stop // block_rows
        rank = lower_bound(first, last, cutoff, block_times.__getitem__)
        start = np.where(rank > first, rank * block_rows, start)
        stop = np.where(rank < last, (rank + 1) * block_rows, stop)
    return lower_bound(start, stop, cutoff, read)


def write_pages(path, table, offsets, rows):
    src, dst, times = (column.numpy() for column in table[:3])
    offsets, rows = offsets.numpy(), rows.numpy()
    dtype = record_dtype(times.dtype, len(times), len(offsets) - 1)
    block_rows = PAGE_BYTES // dtype.itemsize
    size = max(PAGE_BYTES, ((len(rows) + block_rows - 1) // block_rows) * PAGE_BYTES)
    with path.open("wb") as handle:
        handle.truncate(size)
    records = np.memmap(path, mode="r+", dtype=dtype, shape=(size // dtype.itemsize,))[:len(rows)]
    for start in range(0, len(rows), _BUILD_ROWS):
        stop = min(start + _BUILD_ROWS, len(rows))
        lo = np.searchsorted(offsets, start, side="right") - 1
        hi = np.searchsorted(offsets, stop, side="left")
        counts = np.minimum(offsets[lo + 1:hi + 1], stop) - np.maximum(offsets[lo:hi], start)
        nodes = np.repeat(np.arange(lo, hi), counts)
        selected = rows[start:stop]
        part = records[start:stop]
        part["row"] = selected
        part["time"] = times[selected]
        part["neighbor"] = np.where(src[selected] == nodes, dst[selected], src[selected])
    records.flush()
    np.save(path.with_suffix(".npy"), records["time"][block_rows - 1::block_rows], allow_pickle=False)


class AdjacencyPages:
    def __init__(self, path, dtype, count, io_advice):
        self.block_rows = PAGE_BYTES // dtype.itemsize
        size = max(PAGE_BYTES, ((count + self.block_rows - 1) // self.block_rows) * PAGE_BYTES)
        if path.stat().st_size != size:
            raise ValueError("Invalid adjacency page file size")
        mapped = np.memmap(path, mode="c", dtype=dtype, shape=(size // dtype.itemsize,))
        if io_advice == "random":
            mapped.base.madvise(mmap.MADV_RANDOM)
        self.records = mapped[:count]
        self.block_times = np.load(path.with_suffix(".npy"), mmap_mode="r", allow_pickle=False)
        if self.block_times.shape != (count // self.block_rows,) or self.block_times.dtype != dtype["time"]:
            raise ValueError("Invalid adjacency page time directory")
