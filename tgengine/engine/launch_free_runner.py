"""Launch-free execution runtime coupling DualZoneLookaheadCache, async CUDA stream prefetch,
Fused Capturable AdamW, and static-signature CUDA Graph Replay.

Eliminates both the high-dimensional Feature I/O Wall and the small-model CPU Kernel Launch Wall
observed in continuous-time dynamic graph training (e.g., DyGFormer, DyGMamba, TGN).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from tgengine.core.storage.dual_zone_cache import DualZoneLookaheadCache


@dataclass
class StepMetrics:
    loss: float
    used_cuda_graph: bool


class LaunchFreeRuntime:
    """Two-stage overlapped execution runtime:
      Stage 1 (prep_stream): host miss deduplication + packed INT4/INT2 H2D transfer for batch i+1
      Stage 2 (compute_stream): fused Triton DualZone gather into static GPU buffer -> CUDA Graph replay
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cache: DualZoneLookaheadCache,
        *,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        use_tf32: bool = True,
        use_cuda_graph: bool = True,
    ):
        self.model = model
        self.cache = cache
        self.device = cache.device
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")

        if use_tf32 and self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            fused=(self.device.type == "cuda"),
            capturable=self.use_cuda_graph,
        )
        self.prep_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._static_feat: torch.Tensor | None = None
        self._static_loss: torch.Tensor | None = None
        self._captured_shape: tuple[int, ...] | None = None

    def capture(
        self,
        sample_feat_shape: tuple[int, ...],
        loss_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        warmup_steps: int = 3,
    ) -> None:
        """Capture forward + backward + fused AdamW into a single CUDA Graph."""
        if not self.use_cuda_graph:
            return
        self._static_feat = torch.zeros(sample_feat_shape, dtype=torch.float32, device=self.device)
        self._captured_shape = tuple(sample_feat_shape)

        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            for _ in range(warmup_steps):
                self.optimizer.zero_grad(set_to_none=False)
                loss = loss_fn(self._static_feat)
                loss.backward()
                self.optimizer.step()
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)

        g = torch.cuda.CUDAGraph()
        self.optimizer.zero_grad(set_to_none=False)
        with torch.cuda.graph(g):
            loss = loss_fn(self._static_feat)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=False)
        self._graph = g
        self._static_loss = loss

    def run_epoch_overlapped(
        self,
        batches_eids_cpu: list[torch.Tensor],
        loss_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> list[float]:
        """Run a sequence of chronological batches with 1-batch-ahead async prefetch and CUDA Graph replay."""
        if not batches_eids_cpu:
            return []
        losses: list[float] = []
        n = len(batches_eids_cpu)

        if self.device.type != "cuda" or self.prep_stream is None:
            for eids in batches_eids_cpu:
                feat = self.cache.lookup(eids)
                self.optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(feat)
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.item()))
            return losses

        nxt = self.cache.prepare_host_transfer(batches_eids_cpu[0], stream=self.prep_stream)
        for i in range(n):
            torch.cuda.current_stream(self.device).wait_stream(self.prep_stream)
            cur = nxt
            if i + 1 < n:
                nxt = self.cache.prepare_host_transfer(batches_eids_cpu[i + 1], stream=self.prep_stream)

            target_shape = (*cur[4], self.cache.dim)
            if self._graph is not None and target_shape == self._captured_shape and self._static_feat is not None:
                self.cache.materialize(cur, out=self._static_feat)
                self._graph.replay()
                losses.append(float(self._static_loss.item()) if self._static_loss is not None else 0.0)
            else:
                feat = self.cache.materialize(cur)
                self.optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(feat)
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.item()))
        return losses
