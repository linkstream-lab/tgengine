from threading import Lock

import torch
from torch.nn.functional import pad

from .. import kernels
from .edge_encoding import decode_features


if kernels.HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _gather(window, misses, ids, inverse, output, size, start, stop, low, high, count,
                WIDTH: tl.constexpr, RAW_WIDTH: tl.constexpr, CAPACITY: tl.constexpr,
                PADDING: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
        pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        col = pos % WIDTH
        row = tl.load(inverse + pos // WIDTH, pos < size, other=0) - PADDING
        valid = (pos < size) & (row >= 0) & (col < RAW_WIDTH)
        event_id = tl.load(ids + row, valid, other=0).to(tl.int64)
        hit = valid & (event_id >= start) & (event_id < stop)
        slot = event_id % CAPACITY
        value = tl.load(window + slot * RAW_WIDTH + col, hit, other=0)
        miss_idx = tl.where(row < low, row, row - high + low)
        miss = tl.load(misses + miss_idx * RAW_WIDTH + col,
                       valid & ~hit & (miss_idx >= 0) & (miss_idx < count), other=0)
        value = tl.where(hit, value, miss)
        if SCALE is not None:
            value = value.to(tl.float32) * SCALE
        tl.store(output + pos, value, pos < size)


class HostFeatureCache:
    """Store a contiguous range of host event rows in a GPU ring."""

    def __init__(self):
        self._lock = Lock()
        self._window = self._source = None
        self._stats = (0, 0)
        self.refilled_rows = 0

    @property
    def nbytes(self):
        return 0 if self._window is None else self._window.nbytes

    @property
    def stats(self):
        return self._stats

    @property
    def refill_bytes(self):
        if self._window is None:
            return 0
        return self.refilled_rows * self._window.size(1) * self._window.element_size()

    def configure(self, features, device, budget, reserve):
        with self._lock:
            self._window = None
            self._source = None
            self._last_access = None
            self._last_stream = None
            self._stats = (0, 0)
            self.refilled_rows = 0
            row_bytes = features.size(1) * features.element_size()
            if (not budget or device.type != "cuda" or features.device.type != "cpu"
                    or features.requires_grad or features.is_inference() or not row_bytes
                    or features.dtype not in (torch.int8, torch.float16, torch.bfloat16, torch.float32)):
                return
            free, _ = torch.cuda.mem_get_info(device)
            capacity = min(features.size(0), min(budget, max(0, free - reserve)) // row_bytes)
            if capacity:
                try:
                    self._window = torch.empty((capacity, features.size(1)), device=device,
                                               dtype=features.dtype)
                except torch.cuda.OutOfMemoryError:
                    return
                self._source = features
                self._version = features._version
                self._start = self._stop = 0
                self._tile = max(1, capacity // 4)
                self._last_access = torch.cuda.Event()
                self._last_stream = torch.cuda.current_stream(device)
                self._last_access.record(self._last_stream)

    def _copy(self, features, begin, stop):
        capacity = self._window.size(0)
        row_bytes = features.size(1) * features.element_size()
        max_rows = max(1, (16 * 2**20) // row_bytes)
        while begin < stop:
            slot = begin % capacity
            length = min(stop - begin, capacity - slot, max_rows)
            # A synchronous refill bounds pinned staging independently of the cache size.
            self._window[slot:slot + length].copy_(features[begin:begin + length])
            self.refilled_rows += length
            begin += length

    def _recenter(self, features, anchor):
        capacity = self._window.size(0)
        page_start = anchor // self._tile * self._tile
        start = max(0, min(page_start - capacity + self._tile, features.size(0) - capacity))
        stop = start + capacity
        if start >= self._stop or stop <= self._start:
            self._copy(features, start, stop)
        else:
            self._copy(features, start, self._start)
            self._copy(features, self._stop, stop)
        self._start, self._stop = start, stop

    def lookup(self, features, rows, inverse, width, padding, scale, transfer, *, device_rows):
        """Read sorted, distinct event rows and restore the original padded query order."""
        with self._lock:
            if self._source is not features or features.requires_grad or not rows.numel():
                return None
            stream = torch.cuda.current_stream(inverse.device)
            if stream != self._last_stream:
                stream.wait_event(self._last_access)
                self._window.record_stream(stream)
            try:
                if features._version != self._version:
                    self._start = self._stop = 0
                    self._version = features._version
                ids = rows.numpy()
                anchor = int(ids[-1])
                if not self._start <= anchor < self._stop:
                    self._recenter(features, anchor)
                low, high = ids.searchsorted([self._start, self._stop])
                low, high = int(low), int(high)
                count = low + rows.numel() - high
                if count:
                    misses = rows[:low] if low else rows[high:]
                    if low and high < len(rows):
                        misses = torch.cat((misses, rows[high:]))
                    packed = transfer(features, misses, inverse.device)
                else:
                    packed = self._window[:0]
                if kernels.HAS_TRITON:
                    result = self._window.new_empty((*inverse.shape, width),
                                                    dtype=self._window.dtype if scale is None else torch.float32)
                    if result.numel():
                        block = 512
                        with torch.cuda.device(result.device):
                            _gather[(triton.cdiv(result.numel(), block),)](
                                self._window, packed, device_rows, inverse, result, result.numel(),
                                self._start, self._stop, low, high, count, width, features.size(1),
                                self._window.size(0), int(padding), scale, block,
                            )
                else:
                    raw = self._window.new_empty((rows.numel() + int(padding), features.size(1)))
                    if padding:
                        raw[0].zero_()
                    values = raw[int(padding):]
                    values[low:high] = self._window[device_rows[low:high].long() % self._window.size(0)]
                    values[:low] = packed[:low]
                    values[high:] = packed[low:]
                    result = decode_features(raw[inverse], scale)
                    if width != result.size(-1):
                        result = pad(result, (0, width - result.size(-1)))
                self._stats = self._stats[0] + high - low, self._stats[1] + count
                return result
            except (torch.cuda.OutOfMemoryError, MemoryError):
                self._window = self._source = None
                return None
            finally:
                self._last_access.record(stream)
                self._last_stream = stream
