"""One-batch prefetch on a secondary CUDA stream."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import is_dataclass, replace

import torch

from tgengine.core.batch import RawBatch, PreparedBatch
from tgengine.core.gather_spec import GatherSpec
from tgengine.core.storage.temporal_graph import TemporalGraph
from tgengine.pipeline import DataPipeline
from tgengine.pipeline.negatives import NegativeStrategy


def _record_stream(batch, stream):
    for value in vars(batch).values():
        if isinstance(value, torch.Tensor) and value.is_cuda:
            value.record_stream(stream)
        elif is_dataclass(value):
            _record_stream(value, stream)


class AsyncDataPipeline:
    """Prepare one batch at a time on a worker reused until finish_prefetch().

    Consume each batch with get() before advancing mutable graph state or
    submitting another batch. Call finish_prefetch() when leaving the loop.
    """

    def __init__(
        self,
        spec: GatherSpec,
        graph: TemporalGraph,
        neg_strat: NegativeStrategy,
    ):
        self._pipeline = DataPipeline(spec, graph)
        self._neg_strat = neg_strat
        self._prefetch_stream = torch.cuda.Stream(device=graph.device if graph.device.type == "cuda" else None)
        self._worker: ThreadPoolExecutor | None = None
        self._pending: Future[tuple[RawBatch, PreparedBatch]] | None = None

    @property
    def spec(self):
        return self._pipeline.spec

    @property
    def graph(self):
        return self._pipeline.graph

    def start_prefetch(self, raw_batch: RawBatch) -> None:
        """Submit a batch after publishing the graph updates it depends on."""
        self._start_prefetch(lambda: raw_batch, wait_for_main=True)

    def start_batch_prefetch(self, batches, index, *, wait_for_main):
        """Load and prepare a batch on the worker, optionally waiting for pending main-stream writes."""
        self._start_prefetch(lambda: batches[index], wait_for_main=wait_for_main)

    def _start_prefetch(self, load_batch, *, wait_for_main):
        if self._pending is not None:
            raise RuntimeError("Consume the pending batch before starting another prefetch.")
        if wait_for_main:
            self._prefetch_stream.wait_stream(torch.cuda.current_stream(self._prefetch_stream.device))
        if self._worker is None:
            self._worker = ThreadPoolExecutor(max_workers=1)
        self._pending = self._worker.submit(self._fetch, load_batch)

    def _fetch(self, load_batch):
        with torch.cuda.stream(self._prefetch_stream):
            raw_batch = load_batch()
            neg = self._neg_strat.sample(
                raw_batch.src, raw_batch.dst, raw_batch.time, self.graph,
                raw_batch.edge_indices,
            )
            rb = replace(raw_batch, neg=neg)
            return rb, self._pipeline.prepare(rb)

    def finish_prefetch(self):
        """Wait for outstanding work, discard its result, and stop the worker."""
        if self._worker is None:
            return
        self._worker.shutdown(wait=True)
        pending = self._pending
        self._worker = None
        self._pending = None
        if pending is not None:
            torch.cuda.current_stream(self._prefetch_stream.device).wait_stream(self._prefetch_stream)

    def get(self) -> tuple[RawBatch, PreparedBatch]:
        """Consume the pending batch and make its tensors safe on the caller's stream."""
        pending = self._pending
        if pending is None:
            raise RuntimeError("Start a prefetch before getting a batch.")
        try:
            raw, prepared = pending.result()
        finally:
            if pending.done():
                self._pending = None
                stream = torch.cuda.current_stream(self._prefetch_stream.device)
                stream.wait_stream(self._prefetch_stream)
        _record_stream(raw, stream)
        _record_stream(prepared, stream)
        return raw, prepared

    def prepare(self, raw_batch: RawBatch) -> PreparedBatch:
        """Synchronous fallback — same interface as DataPipeline.prepare()."""
        return self._pipeline.prepare(raw_batch)
