"""Shared GPU budget for the event columns and features requested by online sampling."""

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from threading import Lock

import numpy as np
import torch

from .indexed_history import _transfer_feature_rows


@dataclass
class Extent:
    values: tuple
    nbytes: int
    last_request: int
    demand_bytes: int


class ExtentCache:
    rows_per_extent = 256

    def __init__(self, device, budget, policy):
        self.device = torch.device(device)
        self.budget = budget
        self.policy = policy
        self._entries = {}
        self._history = OrderedDict()
        self._valid_bytes = defaultdict(int)
        self._tick = 0
        self.stats = defaultdict(int)
        self._lock = Lock()
        self._stream = None
        self._access = torch.cuda.Event()

    def _transfer(self, columns, rows):
        self.stats["uploaded_bytes"] += len(rows) * sum(
            col.element_size() * (1 if col.ndim == 1 else col.shape[1]) for col in columns
        )
        return tuple(_transfer_feature_rows(col.reshape(col.size(0), -1), rows, self.device)
                     .reshape(len(rows), *col.shape[1:]) for col in columns)

    def _make_room(self, key, size, benefit):
        kind = key[0]
        if self.policy == "fixed":
            limit = self.budget // 2
            candidates = (k for k in self._entries if k[0] == kind)
            occupied = self._valid_bytes[kind]
        else:
            limit = self.budget
            candidates = iter(self._entries)
            occupied = sum(self._valid_bytes.values())
        if size > limit:
            return False
        victims = []
        if occupied + size > limit:
            ordered = sorted(candidates, key=lambda k: self._entries[k].last_request)
            for victim in ordered:
                page = self._entries[victim]
                if self.policy == "joint" and self._tick - page.last_request <= 2 and page.demand_bytes > benefit:
                    continue
                victims.append(victim)
                occupied -= page.nbytes
                if occupied + size <= limit:
                    break
        if occupied + size > limit:
            return False
        for victim in victims:
            self._valid_bytes[victim[0]] -= self._entries.pop(victim).nbytes
        return True

    def read(self, kind, columns, rows):
        with self._lock, torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            if self._stream is not None and self._stream != stream:
                stream.wait_event(self._access)
            try:
                return self._read(kind, columns, rows, stream)
            finally:
                self._access.record(stream)
                self._stream = stream

    def _read(self, kind, columns, rows, stream):
        self._tick += 1
        if len(rows) == 0:
            return tuple(torch.empty((0, *col.shape[1:]), dtype=col.dtype, device=self.device)
                         for col in columns)
        row_bytes = sum(col.element_size() * (1 if col.ndim == 1 else col.shape[1]) for col in columns)
        page_size = self.rows_per_extent
        pages, indices, counts = np.unique(rows.numpy() // page_size, return_index=True, return_counts=True)
        lengths = np.minimum(page_size, columns[0].size(0) - pages * page_size)
        eligible = 2 * counts >= lengths
        if self._entries:
            cached = [page for label, page in self._entries if label == kind]
            eligible |= np.isin(pages, cached)
        requests = []
        for page, start, count in zip(pages[eligible], indices[eligible], counts[eligible], strict=True):
            key = (kind, int(page))
            start, count = int(start), int(count)
            previous = self._history.pop(key, None)
            self._history[key] = (self._tick, count)
            entry = self._entries.get(key)
            first = int(page) * page_size
            stop = min(first + page_size, columns[0].size(0))
            size = (stop - first) * row_bytes
            # Consecutive preparation requests share the same demand horizon in both policies.
            reused = previous is not None and self._tick - previous[0] <= 4
            predicted = (count + min(previous[1], count)) * row_bytes if reused else 0
            if entry is not None or predicted >= size:
                requests.append((entry is not None, predicted, key, start, count, first, stop, size))
        while len(self._history) > 8192:
            self._history.popitem(last=False)
        if not requests:
            return self._transfer(columns, rows)
        result = tuple(torch.empty((len(rows), *col.shape[1:]), dtype=col.dtype, device=self.device)
                       for col in columns)
        misses = np.ones(len(rows), dtype=bool)
        for was_hit, predicted, key, start, count, first, stop, size in sorted(requests, reverse=True)[:16]:
            entry = self._entries.get(key)
            requested = slice(start, start + count)
            if entry is None:
                if not self._make_room(key, size, predicted):
                    continue
                values = self._transfer(columns, torch.arange(first, stop))
                entry = self._entries[key] = Extent(values, size, self._tick, count * row_bytes)
                self._valid_bytes[kind] += size
                self.stats[f"{kind}_refills"] += 1
            elif was_hit:
                self.stats[f"{kind}_hit_rows"] += count
            entry.last_request = self._tick
            entry.demand_bytes = count * row_bytes
            local_ids = (rows[requested] - first).to(self.device)
            for out, table in zip(result, entry.values, strict=True):
                table.record_stream(stream)
                out[requested].copy_(table.index_select(0, local_ids))
            misses[requested] = False
        if misses.any():
            selection = torch.from_numpy(np.flatnonzero(misses))
            values = self._transfer(columns, rows[selection])
            targets = selection.to(self.device)
            for out, selected in zip(result, values, strict=True):
                out.index_copy_(0, targets, selected)
        self.stats["peak_live_cache_bytes"] = max(self.stats["peak_live_cache_bytes"], sum(self._valid_bytes.values()))
        return result
