"""Chronological scans and graph views over a LinkStream snapshot."""

from typing import NamedTuple

import numpy as np
import torch

from .adjacency_pages import cutoff_rank


class Events(NamedTuple):
    rows: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    time: np.ndarray


def _ordered_dtype(columns):
    return np.dtype([("rows", np.int64), *((name, col.dtype) for name, col in zip(
        Events._fields[1:], columns, strict=True))])


def write_event_order(directory, table, *, paged):
    columns = tuple(column.numpy() for column in table[:3])
    time = columns[2]
    if np.all(time[:-1] <= time[1:]):
        return "row"
    if not paged:
        return None
    order = np.argsort(time, kind="stable")
    events = np.lib.format.open_memmap(directory / "ordered_events.npy", mode="w+", dtype=_ordered_dtype(columns),
                                       shape=time.shape)
    for start in range(0, len(order), 65536):
        rows = order[start:start + 65536]
        batch = events[start:start + len(rows)]
        for key, values in zip(Events._fields, (rows, *(col[rows] for col in columns)), strict=True):
            batch[key] = values
    events.flush()
    return "time"


class EventScan:
    def __init__(self, path, columns, train_end, order):
        self.columns = tuple(column.numpy() for column in columns)
        self.train_end = train_end
        self.order = order
        self.directory = path
        self.ordered = None
        self.permutation = None
        self.sorted_time = None

    def iter_events(self, training, start, stop, batch_size):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        src, dst, time = self.columns
        end = self.train_end if training else len(time)
        if self.order is None:
            if np.all(time[:-1] <= time[1:]):
                self.order = "row"
            else:
                self.order = "permutation"
                self.permutation = np.argsort(time, kind="stable")
                self.sorted_time = time[self.permutation]
        if self.order == "row":
            lo = 0 if start is None else np.searchsorted(time[:end], start)
            hi = end if stop is None else np.searchsorted(time[:end], stop)
            for pos in range(lo, hi, batch_size):
                tail = min(pos + batch_size, hi)
                yield Events(np.arange(pos, tail), src[pos:tail], dst[pos:tail], time[pos:tail])
            return
        if self.order == "time" and self.ordered is None:
            self.ordered = np.load(self.directory / "ordered_events.npy", mmap_mode="r", allow_pickle=False)
            if self.ordered.shape != time.shape or self.ordered.dtype != _ordered_dtype(self.columns):
                raise ValueError("Invalid ordered event file")
            self.sorted_time = self.ordered["time"]
        lo = 0 if start is None else np.searchsorted(self.sorted_time, start)
        hi = len(time) if stop is None else np.searchsorted(self.sorted_time, stop)
        for pos in range(lo, hi, batch_size):
            block = slice(pos, min(pos + batch_size, hi))
            rows = self.ordered["rows"][block] if self.ordered is not None else self.permutation[block]
            selected = rows < end if training else slice(None)
            if training and not selected.any():
                continue
            rows = rows[selected]
            if self.ordered is None:
                yield Events(rows, src[rows], dst[rows], time[rows])
            else:
                yield Events(rows, *(self.ordered[key][block][selected] for key in Events._fields[1:]))


def snapshot_csr(events, num_nodes):
    blocks = [(batch.src, batch.dst) for batch in events]
    if blocks:
        source, target = (np.concatenate(columns) for columns in zip(*blocks, strict=True))
        order = np.lexsort((target, source))
        source, target = source[order], target[order]
        unique = np.r_[True, (source[1:] != source[:-1]) | (target[1:] != target[:-1])]
        weights = np.diff(np.r_[np.flatnonzero(unique), len(source)]).astype(np.float64)
        offsets = np.r_[0, np.bincount(source[unique], minlength=num_nodes).cumsum()]
        target = target[unique].astype(np.int64, copy=False)
    else:
        offsets = np.zeros(num_nodes + 1, dtype=np.int64)
        target = np.empty(0, dtype=np.int64)
        weights = np.empty(0, dtype=np.float64)
    return torch.sparse_csr_tensor(torch.from_numpy(offsets), torch.from_numpy(target),
                                   torch.from_numpy(weights), size=(num_nodes, num_nodes))


def _unique_incidence(rows, loops):
    if loops.any():
        positions = np.flatnonzero(loops)
        _, first = np.unique(rows[positions], return_index=True)
        keep = ~loops
        keep[positions[first]] = True
        return keep
    return slice(None)


def iter_two_hop(index, node, cutoff, start, training, flat_block_rows):
    if not 0 <= node < index.metadata["num_nodes"]:
        raise ValueError("Invalid starting node")
    pages = index.adjacency_pages(training)
    prefix = "train_" if training and "train_rows" in index.arrays else ""
    offsets, rows = (index.arrays[prefix + key].numpy() for key in ("offsets", "rows"))
    counts = index.arrays["counts"].numpy() if training else None
    block_times = index.block_times(training)
    block_rows = pages.block_rows if pages is not None else flat_block_rows
    src, dst, time = (index.arrays[key].numpy() for key in ("src", "dst", "time"))
    read_time = pages.records["time"].__getitem__ if pages is not None else lambda pos: time[rows[pos]]

    def bounds(nodes, upper):
        lo = offsets[nodes].astype(np.int64)
        hi = lo + counts[nodes] if counts is not None else offsets[nodes + 1].astype(np.int64)
        hi = cutoff_rank(lo, hi, upper, block_times, block_rows, read_time)
        if start is not None:
            lo = cutoff_rank(lo, hi, start, block_times, block_rows, read_time)
        return lo, hi

    lo, hi = bounds(np.array([node]), cutoff)
    first = slice(lo.item(), hi.item())
    first_rows = rows[first]
    neighbors = pages.records["neighbor"][first] if pages is not None else np.where(
        src[first_rows] == node, dst[first_rows], src[first_rows])
    keep = _unique_incidence(first_rows, neighbors == node)
    neighbors = neighbors[keep]
    lo, hi = bounds(neighbors, read_time(first)[keep])
    for row, neighbor, second_start, second_end in zip(first_rows[keep], neighbors, lo, hi, strict=True):
        if second_start == second_end:
            continue
        second = slice(second_start, second_end)
        second_rows = rows[second]
        loops = pages.records["neighbor"][second] == neighbor if pages is not None else (
            src[second_rows] == dst[second_rows])
        yield int(row), second_rows[_unique_incidence(second_rows, loops)]
