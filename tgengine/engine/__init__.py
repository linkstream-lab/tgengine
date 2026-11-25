from __future__ import annotations

import copy
import json
import math
import os
import time as time_module
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from tqdm import tqdm

from tgengine.core.batch import RawBatch
from tgengine.core.storage.indexed_history import EventBatches, IndexedHistory
from tgengine.core.storage.temporal_graph import TemporalGraph
from tgengine.models.base import EmbeddingBundle, ModelOutput, TemporalModel
from tgengine.pipeline import DataPipeline
from tgengine.pipeline.async_pipeline import AsyncDataPipeline
from tgengine.pipeline.negatives import HistoricalNegative, NegativeStrategy, RandomNegative
from tgengine.tasks.base import TaskHead
from tgengine.utils.logging import TrainLogger, validate_config

from .config import TrainConfig
from .prefetch_schedule import PrefetchSchedule
from .eval import (
    APEval,
    AUCEval,
    AnomalyEval,
    EdgeClsEval,
    EdgeRegEval,
    EvalProtocol,
    HitsEval,
    MRREval,
    NodeClsEval,
    NodeRegEval,
    RankingEval,
    ThreeWayEval,
)

__all__ = [
    "APEval",
    "AUCEval",
    "AnomalyEval",
    "EdgeClsEval",
    "EdgeRegEval",
    "Engine",
    "EvalProtocol",
    "HitsEval",
    "MRREval",
    "NodeClsEval",
    "NodeRegEval",
    "RankingEval",
    "ThreeWayEval",
    "TrainConfig",
    "run_experiment",
]


class Engine:
    """Training and evaluation engine.

    ## Simple usage (link prediction, backward-compatible):

        engine = Engine(
            model=GraphMixer(d_model=172, ...),
            graph=graph,
            train_batches=train, val_batches=val, test_batches=test,
            neg_strategy=RandomNegative(num_nodes),
            eval_protocol=APEval(),
            config=TrainConfig(),
        )
        engine.train()

    ## Multi-task usage:

        engine = Engine(
            model=GraphMixer(d_model=172, ...),
            ...
            tasks={
                "link_pred": LinkPredHead(),
                "node_cls": NodeClassificationHead(172, num_classes=7),
            },
            task_weights={"link_pred": 1.0, "node_cls": 0.5},
            eval_protocols={
                "link_pred": APEval(),
                "node_cls": NodeClsEval(num_classes=7),
            },
            primary_metric="ap",        # which val metric drives early stopping
        )

    When `tasks` is provided the engine calls `model.encode()` to get
    `EmbeddingBundle`, routes src/dst embeddings into each head, and sums the
    weighted losses. `eval_protocol` (single) is still supported for backward
    compatibility; `eval_protocols` (dict) is the new multi-task form.

    Either `eval_protocol` or `eval_protocols` must be provided.
    """

    def __init__(
        self,
        model: TemporalModel,
        graph: TemporalGraph,
        train_batches: list[RawBatch],
        val_batches: list[RawBatch],
        test_batches: list[RawBatch],
        neg_strategy: NegativeStrategy,
        # eval_protocol before config to preserve positional backward-compat
        eval_protocol: Optional[EvalProtocol] = None,
        config: Optional[TrainConfig] = None,
        # --- multi-task ---
        tasks: Optional[Dict[str, Union[TaskHead, Tuple[TaskHead, List[RawBatch]]]]] = None,
        task_weights: Optional[Dict[str, float]] = None,
        eval_protocols: Optional[Dict[str, EvalProtocol]] = None,
        primary_metric: Optional[str] = None,
        # --- misc ---
        inductive_edges: Optional[dict] = None,
        eval_neg_strategy: Optional[NegativeStrategy] = None,
        preloaded_eval_graph: Optional[TemporalGraph] = None,
    ):
        if eval_protocol is None and eval_protocols is None:
            raise ValueError("Provide either eval_protocol (single) or eval_protocols (dict).")

        if config is None:
            config = TrainConfig()
        validate_config(config)

        amp_dtype = config.effective_amp_dtype
        self._amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, None: None}[amp_dtype]
        if amp_dtype == "bf16":
            with torch.cuda.device(config.device):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError(f"training.amp_dtype='bf16' is unsupported on {config.device}")

        # Normalize to dict form internally
        if eval_protocols is not None:
            self._eval_protocols: Dict[str, EvalProtocol] = eval_protocols
        else:
            self._eval_protocols = {"default": eval_protocol}  # type: ignore[dict-item]

        # Keep single-protocol reference for backward compat
        self.eval_protocol = eval_protocol or next(iter(self._eval_protocols.values()))

        self.model = model.to(config.device)
        self.graph = graph
        self.train_batches = train_batches
        self.val_batches = val_batches
        self.test_batches = test_batches
        self.neg_strategy = neg_strategy
        if eval_neg_strategy is None:
            eval_neg_strategy = neg_strategy
            if isinstance(neg_strategy, HistoricalNegative) and neg_strategy.num_negatives > 1:
                eval_neg_strategy = neg_strategy.with_num_negatives(1)
        self.eval_neg_strategy = eval_neg_strategy
        self.config = config
        self.inductive_edges = inductive_edges

        # Task heads (optional multi-task).
        # Each entry can be:
        #   TaskHead                        — shares train_batches
        #   (TaskHead, List[RawBatch])      — uses its own batch source
        self._tasks: Dict[str, TaskHead] = {}
        self._task_batches: Dict[str, Optional[List[RawBatch]]] = {}
        if tasks:
            for k, v in tasks.items():
                if isinstance(v, tuple):
                    head, extra_batches = v
                    self._tasks[k] = head.to(config.device)
                    self._task_batches[k] = extra_batches
                else:
                    self._tasks[k] = v.to(config.device)
                    self._task_batches[k] = None
        self._task_weights: Dict[str, float] = task_weights or {}
        self._primary_metric = primary_metric or self._infer_primary_metric()
        self._use_tasks = bool(self._tasks)

        adaptive_host = (
            config.async_pipeline == "auto" and config.device.startswith("cuda")
            and isinstance(graph, IndexedHistory) and (graph.uses_host_edge_features or graph.uses_host_topology)
            and isinstance(train_batches, EventBatches) and not config.distributed
        )
        self.prefetch_schedule = PrefetchSchedule() if adaptive_host else None
        self.host_cache_trial = None
        use_prefetch = adaptive_host or config.async_pipeline is True
        can_replay = (
            config.replay_batches and model.supports_batch_replay
            and model.gather_spec.neighbors.k2 == 0
            and not (tasks or config.use_amp or config.distributed
                     or config.compile_model or config.warmup_steps)
        )
        self._prepared_replay_batches = (
            can_replay and torch.device(config.device).type == "cuda" and graph.device.type == "cuda"
            and isinstance(graph, IndexedHistory) and (graph.uses_host_edge_features or graph.uses_host_topology) and graph._frozen
        )
        self._replay_batches = self._prepared_replay_batches or (
            can_replay and graph.supports_topology_replay and not use_prefetch
            and not (model.gather_spec.neighbors.strategy == "uniform" and model.gather_spec.neighbors.k > 1024)
        )
        self._skip_empty_histories = False
        if (config.skip_empty_histories and self._replay_batches and not self._prepared_replay_batches
                and model.supports_empty_history_compaction):
            self._skip_empty_histories = (
                torch.device(config.device).type == "cuda" and graph.device.type == "cuda"
                and type(graph) is IndexedHistory and graph.counts is not None and graph._frozen
                and type(neg_strategy) is RandomNegative
            )

        self.logger = TrainLogger(
            model_name=model.__class__.__name__,
            dataset_name="",
        )

        self.pipeline = DataPipeline(model.gather_spec, graph)
        self.async_pipeline = (
            AsyncDataPipeline(model.gather_spec, graph, neg_strategy)
            if use_prefetch and config.device.startswith("cuda")
            else None
        )
        if preloaded_eval_graph is None:
            # Preload all training edges into graph and freeze CSR
            graph.preload(train_batches)

            # Build full eval graph (all splits) to match DyGLib eval protocol
            self._eval_graph = TemporalGraph(
                graph.num_nodes, edge_feat_dim=graph.edge_feat_dim,
                device=config.device,
                buffer_size=model.gather_spec.neighbors.k if model.gather_spec.neighbors else 32,
            )
            history = train_batches + val_batches + test_batches
            if inductive_edges is not None:
                edge_feat = inductive_edges["edge_feat"]
                if edge_feat is not None:
                    edge_feat = edge_feat.to(config.device)
                    scale = inductive_edges.get("edge_feature_scale")
                    if scale is not None:
                        edge_feat = edge_feat.float().mul_(scale)
                history.append(RawBatch(
                    src=inductive_edges["src"].to(config.device),
                    dst=inductive_edges["dst"].to(config.device),
                    time=inductive_edges["time"].to(config.device),
                    edge_feat=edge_feat,
                ))
            self._eval_graph.preload(history)
        else:
            if (not graph._frozen or not preloaded_eval_graph._frozen
                    or graph.num_nodes != preloaded_eval_graph.num_nodes
                    or graph.device != preloaded_eval_graph.device
                    or graph.edge_feat_dim != preloaded_eval_graph.edge_feat_dim):
                raise ValueError("Expected compatible preloaded training and evaluation graphs")
            self._eval_graph = preloaded_eval_graph
        self._eval_pipeline = DataPipeline(model.gather_spec, self._eval_graph)

        # Optimizer: encoder and heads can use different LRs
        if config.head_lr is not None and self._tasks:
            param_groups = [
                {"params": list(model.parameters()), "lr": config.lr},
                {"params": [p for h in self._tasks.values() for p in h.parameters()],
                 "lr": config.head_lr},
            ]
            self.optimizer = torch.optim.Adam(param_groups)
        else:
            all_params = list(model.parameters())
            for head in self._tasks.values():
                all_params.extend(head.parameters())
            self.optimizer = torch.optim.Adam(all_params, lr=config.lr, capturable=self._replay_batches)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self._amp_dtype == torch.float16)
        self.scheduler = self._build_scheduler() if config.warmup_steps > 0 else None
        if config.compile_model:
            self.model = torch.compile(self.model)

        # Distributed (DDP) setup. Opt-in via config.distributed; requires an
        # externally initialized process group (e.g. via torchrun).
        self._distributed = config.distributed and torch.distributed.is_available() \
            and torch.distributed.is_initialized()
        self._rank = torch.distributed.get_rank() if self._distributed else 0
        self._world_size = torch.distributed.get_world_size() if self._distributed else 1
        if self._distributed:
            from torch.nn.parallel import DistributedDataParallel as DDP
            self.model = DDP(
                self.model,
                device_ids=[config.device] if config.device.startswith("cuda") else None,
                find_unused_parameters=config.find_unused_parameters,
            )
        # Expose model for evolve/encode calls (unwrap DDP when needed)
        self._raw_model = self.model.module if self._distributed else self.model

        self._current_epoch = 0
        self._best_val = 0.0
        self._last_eval_epoch = 0
        self._loss_at_last_eval = float("inf")

        # W&B integration
        self._wandb = None
        if config.wandb_project:
            try:
                import wandb
                wandb.init(
                    project=config.wandb_project,
                    name=config.wandb_run_name,
                    config={
                        "epochs": config.epochs,
                        "batch_size": config.batch_size,
                        "lr": config.lr,
                        "patience": config.patience,
                        "use_amp": config.use_amp,
                        "amp_dtype": amp_dtype,
                        "grad_clip": config.grad_clip,
                        "warmup_steps": config.warmup_steps,
                        "model_params": sum(p.numel() for p in model.parameters()),
                        "tasks": list(self._tasks.keys()),
                    },
                )
                self._wandb = wandb
            except ImportError:
                print("Warning: wandb not installed, skipping logging")

    def _infer_primary_metric(self) -> str:
        """Pick a sensible default primary metric from the eval protocols."""
        for preferred in ("ap", "mrr", "auc", "acc", "f1_macro", "auroc"):
            for proto in self._eval_protocols.values():
                if hasattr(proto, "_primary_hint") and proto._primary_hint == preferred:
                    return preferred
        # Fall back to first metric key of first protocol (resolved at eval time)
        return "ap"

    def _build_scheduler(self):
        total_steps = self.config.epochs * len(self.train_batches)
        warmup = self.config.warmup_steps

        def lr_lambda(step):
            if step < warmup:
                return step / max(1, warmup)
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    # ------------------------------------------------------------------
    # Core: step a single prepared batch through model + task heads
    # ------------------------------------------------------------------

    def _step(self, prepared) -> ModelOutput:
        """Run one forward pass: either multi-task (encode→heads) or legacy forward()."""
        if self._use_tasks:
            return self._step_multitask(prepared)
        return self.model(prepared)

    def _step_multitask(self, prepared) -> ModelOutput:
        """Multi-task step: encode() → route shared heads → sum losses.

        Heads with independent batch sources are NOT run here; they are stepped
        separately in _train_epoch_sync via _step_independent_heads().
        """
        bundle: EmbeddingBundle = self._raw_model.encode(prepared)

        total_loss = torch.tensor(0.0, device=bundle.src.device)
        merged = ModelOutput(
            loss=total_loss,
            pos_score=torch.zeros(bundle.src.shape[0], device=bundle.src.device),
            neg_score=torch.zeros(bundle.src.shape[0], device=bundle.src.device),
        )

        for name, head in self._tasks.items():
            if self._task_batches.get(name) is not None:
                continue  # independent-batch heads handled separately
            w = self._task_weights.get(name, 1.0)
            out = self._route_to_head(head, name, bundle, prepared)
            total_loss = total_loss + w * out.loss

            # Merge non-None fields (last write wins)
            if out.pos_score is not None and out.pos_score.any():
                merged.pos_score = out.pos_score
                merged.neg_score = out.neg_score
            if out.node_pred is not None:
                merged.node_pred = out.node_pred
                merged.node_labels = out.node_labels
            if out.edge_pred is not None:
                merged.edge_pred = out.edge_pred
                merged.edge_labels = out.edge_labels
            if out.anomaly_score is not None:
                merged.anomaly_score = out.anomaly_score

        merged.loss = total_loss
        return merged

    def _step_independent_heads(self, step_idx: int) -> torch.Tensor:
        """Run heads that have their own batch sources.

        Cycles through the head's batch list using step_idx % len(batches).
        Returns the weighted sum of their losses (scalar tensor).
        """
        total = torch.tensor(0.0, device=self.config.device)
        for name, head in self._tasks.items():
            extra = self._task_batches.get(name)
            if extra is None or len(extra) == 0:
                continue
            rb = extra[step_idx % len(extra)]
            # Encode src nodes from the independent batch
            neg = self.neg_strategy.sample(rb.src, rb.dst, rb.time, self.graph,
                                            rb.edge_indices)
            rb_with_neg = RawBatch(src=rb.src, dst=rb.dst, time=rb.time,
                                   edge_feat=rb.edge_feat, neg=neg,
                                   edge_indices=rb.edge_indices)
            prep = self.pipeline.prepare(rb_with_neg)
            bundle = self._raw_model.encode(prep)
            w = self._task_weights.get(name, 1.0)
            out = self._route_to_head(head, name, bundle, prep)
            total = total + w * out.loss
        return total

    def _route_to_head(self, head: TaskHead, name: str, bundle: EmbeddingBundle, prepared) -> ModelOutput:
        """Route embeddings to a task head, passing the right kwargs per head type."""
        from tgengine.tasks.link_pred import LinkPredHead
        from tgengine.tasks.node_cls import NodeClassificationHead, NodeBinaryClassificationHead
        from tgengine.tasks.node_reg import NodeRegressionHead
        from tgengine.tasks.edge_cls import EdgeClassificationHead, EdgeBinaryClassificationHead
        from tgengine.tasks.edge_reg import EdgeRegressionHead
        from tgengine.tasks.anomaly import AnomalyDetectionHead

        src = bundle.src

        if isinstance(head, LinkPredHead):
            return head(src, src_emb=src, dst_emb=bundle.dst, neg_emb=bundle.neg, neg_src_emb=bundle.src_for_neg)

        if isinstance(head, (EdgeClassificationHead, EdgeBinaryClassificationHead, EdgeRegressionHead)):
            return head(src, labels=prepared.edge_labels, dst_emb=bundle.dst)

        if isinstance(head, (NodeClassificationHead, NodeBinaryClassificationHead, NodeRegressionHead)):
            return head(src, labels=prepared.node_labels)

        if isinstance(head, AnomalyDetectionHead):
            labels = prepared.node_labels if prepared.node_labels is not None else prepared.edge_labels
            return head(src, labels=labels)

        # Generic fallback: pass src emb + node_labels
        return head(src, labels=prepared.node_labels)

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str) -> None:
        checkpoint = {
            "model_state_dict": self._raw_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "epoch": self._current_epoch,
            "best_val": self._best_val,
            "config": self.config,
        }
        if self._tasks:
            checkpoint["task_heads"] = {k: v.state_dict() for k, v in self._tasks.items()}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str) -> int:
        checkpoint = torch.load(path, map_location=self.config.device, weights_only=False)
        self._raw_model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        for group in self.optimizer.param_groups:
            group["capturable"] = self._replay_batches
            if self._replay_batches:
                for parameter in group["params"]:
                    state = self.optimizer.state.get(parameter)
                    if state and "step" in state:
                        state["step"] = state["step"].to(parameter.device)
        if scaler_state := checkpoint.get("scaler_state_dict"):
            self.scaler.load_state_dict(scaler_state)
        if "task_heads" in checkpoint:
            for k, sd in checkpoint["task_heads"].items():
                if k in self._tasks:
                    self._tasks[k].load_state_dict(sd)
        self._current_epoch = checkpoint["epoch"]
        self._best_val = checkpoint["best_val"]
        return self._current_epoch

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def _should_eval(self, epoch: int, train_loss: float) -> bool:
        strategy = self.config.eval_strategy
        if strategy == "all":
            return True
        if strategy == "every_n":
            return epoch % self.config.eval_every == 0 or epoch == self.config.epochs
        # adaptive
        if epoch == 1 or epoch == self.config.epochs:
            return True
        gap = epoch - self._last_eval_epoch
        if gap < self.config.min_eval_gap:
            return False
        if gap >= self.config.max_eval_gap:
            return True
        relative_change = abs(train_loss - self._loss_at_last_eval) / (abs(self._loss_at_last_eval) + 1e-8)
        return relative_change > self.config.loss_threshold

    def train(self, resume: bool = False) -> dict[str, float]:
        self.logger.log_start(self.config)
        best_val = self._best_val if resume else 0.0
        best_test: dict[str, float] = {}
        best_epoch = 0
        best_model_state = None
        patience_counter = 0
        eval_count = 0
        # For "all_improve" rule: track per-metric best values
        _all_improve_bests: dict[str, float] = {}
        t_start = time_module.time()

        for epoch in range(self._current_epoch + 1, self.config.epochs + 1):
            self._current_epoch = epoch
            self.logger.epoch_start()
            self._raw_model.reset_epoch_state()
            if epoch > 1 and isinstance(self.neg_strategy, HistoricalNegative):
                self.neg_strategy.reset_epoch_state()

            try:
                train_loss = self._train_epoch()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                raise RuntimeError(
                    f"CUDA OOM at epoch {epoch}. Try reducing batch_size "
                    f"(current: {self.config.batch_size}) or neighbor K."
                )

            # DDP: average train_loss across ranks so every rank makes the same
            # _should_eval decision (adaptive strategy keys off train_loss; if
            # ranks disagree on whether to eval, the later all_reduce deadlocks).
            if self._distributed:
                _tl = torch.tensor(train_loss, device=self.config.device)
                torch.distributed.all_reduce(_tl, op=torch.distributed.ReduceOp.AVG)
                train_loss = _tl.item()

            if self._should_eval(epoch, train_loss):
                self._last_eval_epoch = epoch
                self._loss_at_last_eval = train_loss
                eval_count += 1

                val_metrics = self._evaluate(self.val_batches)
                val_score = val_metrics.get(self._primary_metric, 0.0)
                # Fall back to first available metric
                if val_score == 0.0 and val_metrics:
                    val_score = next(iter(val_metrics.values()))

                # Note: no DDP all_reduce needed here. _evaluate() broadcasts
                # rank 0's metrics to all ranks, so val_score and val_metrics
                # are already identical across ranks.

                # Determine is_best based on stopping_rule
                if self.config.stopping_rule == "all_improve":
                    if not _all_improve_bests:
                        # First eval — initialize and treat as best
                        _all_improve_bests = dict(val_metrics)
                        is_best = True
                    else:
                        # Best only if EVERY tracked metric improved or held
                        is_best = all(
                            val_metrics.get(k, 0.0) >= _all_improve_bests.get(k, 0.0)
                            for k in _all_improve_bests
                        )
                        if is_best:
                            _all_improve_bests.update(val_metrics)
                else:
                    is_best = val_score > best_val

                if is_best:
                    best_val = val_score
                    self._best_val = best_val
                    best_test = self._evaluate(self.test_batches)
                    best_epoch = epoch
                    best_model_state = copy.deepcopy(self._raw_model.state_dict())
                    patience_counter = 0

                    if self._rank == 0 and self.config.checkpoint_dir is not None:
                        save_path = os.path.join(self.config.checkpoint_dir, "best.pt")
                        self.save_checkpoint(save_path)
                else:
                    patience_counter += 1

                self.logger.epoch_end(
                    epoch, train_loss, val_score, is_best,
                    best_test=best_test, patience_counter=patience_counter,
                )
            else:
                self.logger.epoch_end(epoch, train_loss, None, False)

            if self._wandb:
                log = {"epoch": epoch, "train_loss": train_loss}
                if epoch == self._last_eval_epoch:
                    log["val_score"] = val_score
                    if best_test:
                        log.update({f"best_test_{k}": v for k, v in best_test.items()})
                if self.scheduler:
                    log["lr"] = self.scheduler.get_last_lr()[0]
                self._wandb.log(log)

            if self.config.patience > 0 and patience_counter >= self.config.patience:
                break

        elapsed = time_module.time() - t_start

        if best_model_state is not None:
            self._raw_model.load_state_dict(best_model_state)

        self.logger.log_finish(best_test, self._current_epoch)

        result = {
            "model": self.model.__class__.__name__,
            "config": {
                "epochs": self.config.epochs,
                "batch_size": self.config.batch_size,
                "lr": self.config.lr,
                "grad_clip": self.config.grad_clip,
                "use_amp": self.config.use_amp,
                "amp_dtype": self.config.effective_amp_dtype,
                "eval_strategy": self.config.eval_strategy,
                "seed": self.config.seed,
            },
            "result": {
                "best_val": best_val,
                "best_epoch": best_epoch,
                "test_metrics": best_test,
            },
            "stats": {
                "total_epochs": self._current_epoch,
                "eval_count": eval_count,
                "elapsed_seconds": round(elapsed, 1),
                "stopped_by": "patience" if (self.config.patience > 0 and patience_counter >= self.config.patience) else "completed",
            },
        }

        if self.prefetch_schedule is not None:
            result["stats"]["prefetch_schedule"] = self.prefetch_schedule.summary()
        if self.host_cache_trial is not None:
            result["stats"]["host_cache_decisions"] = self.host_cache_trial.decisions

        if self._rank == 0 and self.config.result_dir:
            os.makedirs(self.config.result_dir, exist_ok=True)
            path = os.path.join(self.config.result_dir, "result.json")
            with open(path, "w") as f:
                json.dump(result, f, indent=2)

        if self._wandb:
            self._wandb.finish()
        # DDP: ensure all ranks finish before returning
        if self._distributed:
            torch.distributed.barrier()
        return best_test

    def _train_epoch(self) -> float:
        self.model.train()
        for head in self._tasks.values():
            head.train()
        total_loss = 0.0

        host_prefetch = (
            self.async_pipeline is not None
            and isinstance(self.graph, IndexedHistory)
            and (self.graph.uses_host_edge_features or self.graph.uses_host_topology)
        )
        ordered_negatives = (self.async_pipeline is not None and isinstance(self.neg_strategy, HistoricalNegative)
                             and self.neg_strategy.num_negatives > 1)
        if host_prefetch or self._prepared_replay_batches or ordered_negatives:
            total_loss = self._train_epoch_sync(self.async_pipeline)
        elif self.async_pipeline is not None:
            try:
                total_loss = self._train_epoch_async()
            finally:
                self.async_pipeline.finish_prefetch()
        elif self._replay_batches and self.graph.supports_topology_replay:
            from .replay import train_epoch_replay
            total_loss = train_epoch_replay(self, self._sharded_batches())
        else:
            total_loss = self._train_epoch_sync()

        return total_loss / len(self._sharded_batches())

    def _sharded_batches(self) -> list[RawBatch]:
        """Batches for this rank (DDP shard). Single-GPU returns all batches."""
        if not self._distributed:
            return self.train_batches
        return self.train_batches[self._rank::self._world_size]

    def _backward_step(self, loss: torch.Tensor):
        self.scaler.scale(loss).backward()
        if self.config.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(
                list(self.model.parameters()) + [p for h in self._tasks.values() for p in h.parameters()],
                self.config.grad_clip,
            )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scheduler is not None:
            self.scheduler.step()

    def _autocast(self):
        return torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._amp_dtype is not None)

    def _optimize_batch(self, step_idx, prepared):
        self.optimizer.zero_grad()
        with self._autocast():
            loss = self._step(prepared).loss
            if self._use_tasks:
                loss = loss + self._step_independent_heads(step_idx)
        self._backward_step(loss)
        return loss

    def _preparation_windows(self, batches, prefetch):
        prefetch_schedule = self.prefetch_schedule
        cache = self.host_cache_trial
        if (prefetch_schedule is None and cache is None) or not isinstance(batches, EventBatches):
            yield 0, len(batches), prefetch
            return

        stream = torch.cuda.current_stream(self.graph.device)
        regions = min(3, max(1, len(batches) // 512))
        region_size = (len(batches) + regions - 1) // regions
        if cache is not None:
            cache.region = None
        start = 0
        while start < len(batches):
            pipe = prefetch if prefetch_schedule is None or prefetch_schedule.prefetch else None
            schedule = prefetch_schedule
            limit = len(batches)
            cache_schedule = None
            if cache is not None and (prefetch_schedule is None or prefetch_schedule.decision_count):
                region = start // region_size
                limit = min(limit, (region + 1) * region_size)
                cache_schedule = cache.begin(self.graph, region)
                if cache_schedule is not None:
                    schedule = cache_schedule
            if schedule is None:
                yield start, limit, pipe
                start = limit
                continue
            stop = start
            limit = min(limit, start + schedule.remaining)
            while stop < limit and batches.batch_length(stop) == batches.size:
                stop += 1
            if start == stop:
                yield start, start + 1, pipe
                start += 1
                continue
            measured = schedule.measuring
            if measured:
                stream.synchronize()
                before = time_module.perf_counter()
            yield start, stop, pipe
            if measured:
                stream.synchronize()
                elapsed = time_module.perf_counter() - before
            previous_decisions = schedule.decision_count
            schedule.observe(elapsed if measured else None, stop - start)
            if schedule.decision_count != previous_decisions and cache_schedule is not None:
                decision = cache.finish(self.graph)
                tqdm.write(f"Host cache selected {decision['cache_mib']:.1f} MiB "
                           f"(uncached {1000 * schedule.baseline_rate:.2f}, "
                           f"cached {1000 * schedule.candidate_rate:.2f} ms/batch)")
            elif schedule.decision_count != previous_decisions and self._rank == 0:
                stats = schedule.summary()
                mode = "prefetch" if schedule.selected else "synchronous"
                tqdm.write(f"Host batch preparation selected {mode} "
                           f"(sync {1000 * stats['sync_seconds_per_batch']:.2f}, "
                           f"prefetch {1000 * stats['prefetch_seconds_per_batch']:.2f} ms/batch)")
            start = stop

    def _train_epoch_sync(self, prefetch: Optional[AsyncDataPipeline] = None) -> float:
        host_features = isinstance(self.graph, IndexedHistory) and (self.graph.uses_host_edge_features or self.graph.uses_host_topology)
        total_loss = torch.zeros((), dtype=torch.float64, device=self.graph.device) if host_features else 0.0
        replay = None
        if self._prepared_replay_batches:
            from .replay import PreparedBatchReplay
            replay = PreparedBatchReplay(self)
            if not replay.enabled:
                replay = None
        batches = self._sharded_batches()
        if (host_features and type(batches) is EventBatches
                and getattr(self.pipeline.prepare, "__func__", None) is DataPipeline.prepare
                and (prefetch is None or type(prefetch) is AsyncDataPipeline)
                and getattr(self._raw_model.evolve, "__func__", None) is TemporalModel.evolve):
            batches = batches.without_current_edge_features()
        wait_for_main = not (type(self.neg_strategy) is RandomNegative and isinstance(batches, EventBatches))
        try:
            with tqdm(total=len(batches), desc="Training", disable=self._rank != 0) as progress:
                for start, stop, pipe in self._preparation_windows(batches, prefetch):
                    if pipe is not None and start < stop:
                        pipe.start_batch_prefetch(batches, start, wait_for_main=True)
                    for i in range(start, stop):
                        if pipe is None:
                            raw = batches[i]
                            raw.neg = self.neg_strategy.sample(
                                raw.src, raw.dst, raw.time, self.graph, raw.edge_indices,
                            )
                            prepared = self.pipeline.prepare(raw)
                        else:
                            raw, prepared = pipe.get()
                        loss = replay.step(i, prepared) if replay is not None else self._optimize_batch(i, prepared)
                        if host_features:
                            total_loss.add_(loss.detach())
                        else:
                            total_loss += loss.item()
                        self._raw_model.evolve(raw.src, raw.dst, raw.time, raw.edge_feat)
                        if hasattr(self.neg_strategy, "update"):
                            self.neg_strategy.update(raw.src, raw.dst)
                        if pipe is not None:
                            # Sample only after this step's RNG and state updates have been submitted.
                            if i + 1 < stop:
                                pipe.start_batch_prefetch(batches, i + 1, wait_for_main=wait_for_main)
                        progress.update()
        finally:
            if prefetch is not None:
                prefetch.finish_prefetch()
        return total_loss.item() if host_features else total_loss

    def _train_epoch_async(self) -> float:
        pipe = self.async_pipeline
        batches = self._sharded_batches()
        total_loss = 0.0
        neg_has_update = hasattr(self.neg_strategy, "update")

        if not batches:
            return 0.0

        pipe.start_prefetch(batches[0])

        iterator = range(len(batches))
        if self._rank == 0:
            iterator = tqdm(iterator, desc="Training (async)")
        prev_rb = None
        for i in iterator:
            rb, prepared = pipe.get()

            # On this legacy path, batch i enters the negative pool before sampling i+2.
            if prev_rb is not None and neg_has_update:
                self.neg_strategy.update(prev_rb.src, prev_rb.dst)
            prev_rb = rb

            if i + 1 < len(batches):
                pipe.start_prefetch(batches[i + 1])

            total_loss += self._optimize_batch(i, prepared).item()
            self._raw_model.evolve(rb.src, rb.dst, rb.time, rb.edge_feat)

        if prev_rb is not None and neg_has_update:
            self.neg_strategy.update(prev_rb.src, prev_rb.dst)

        return total_loss

    def _evaluate(self, eval_batches: list[RawBatch]) -> dict[str, float]:
        """Run all registered eval protocols; return merged metrics dict.

        DDP: only rank 0 runs eval (all ranks share identical weights via DDP
        gradient sync, so rank 0's result is representative). Metrics are then
        broadcast to all ranks so every rank makes the same is_best decision.

        Why rank-0-only instead of shard + all_reduce: heterogeneous GPUs
        (e.g. 1x RTX 4080 + 3x RTX 3090) finish their shards at very
        different wall-clock times. The all_reduce at the end blocks until
        the slowest rank arrives; for slow eval models (Mamba2/3 SSD under
        no_grad) this exceeds NCCL's default 30-min timeout. Rank-0-only
        eliminates the cross-rank eval sync entirely. The only collective is
        a single small broadcast (~100 bytes) after eval completes.
        """
        model_state = self._raw_model.freeze()
        for head in self._tasks.values():
            head.eval()

        # DDP: only rank 0 runs eval forward passes. All ranks share DDP-synced
        # weights, so rank 0's metrics are identical to what any other rank
        # would compute. Other ranks skip straight to the broadcast below.
        all_metrics: dict[str, float] = {}
        run_eval = not self._distributed or self._rank == 0

        if run_eval:
            if isinstance(eval_batches, EventBatches):
                prepped = eval_batches.with_negatives(self.eval_neg_strategy, self._eval_graph)
            else:
                prepped = []
                for rb in eval_batches:
                    if rb.neg is None:
                        neg = self.eval_neg_strategy.sample(rb.src, rb.dst, rb.time,
                                                            self._eval_graph, rb.edge_indices)
                        rb = RawBatch(src=rb.src, dst=rb.dst, time=rb.time,
                                      edge_feat=rb.edge_feat, neg=neg,
                                      edge_indices=rb.edge_indices,
                                      node_labels=rb.node_labels,
                                      edge_labels=rb.edge_labels)
                    prepped.append(rb)

            with self._autocast():
                # Triton warmup: Mamba2/Mamba3 SSD kernels (and any triton-based
                # model op) incur a one-time autotune compile (~5 s/kernel) on the
                # first forward under a new shape/dtype/grad-context. Training
                # populates the cache under grad; eval runs under no_grad, a
                # different context, so the first eval batch would pay the 5 s
                # cold-start — and if the cache key varies per batch, every batch
                # pays it (observed: 161 s eval vs 42 s hot). Run one dummy forward
                # here on the autocast/no_grad path to populate the cache, so the
                # real eval batches hit the hot path. Best-effort: skip if the
                # model can't consume a prepared batch this way. Measured: v2 eval
                # 161 s → 42 s (single-GPU reddit K=512).
                if prepped:
                    try:
                        warm = self._eval_pipeline.prepare(prepped[0])
                        with torch.no_grad():
                            _ = self._raw_model(warm)
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                for proto in self._eval_protocols.values():
                    # Use _raw_model (unwrapped) for eval, NOT self.model
                    # (DDP-wrapped). DDP's forward hooks trigger gradient
                    # all_reduce on every forward, which is unwanted in eval.
                    metrics = proto.evaluate(
                        self._raw_model, self._eval_pipeline, prepped, self._eval_graph
                    )
                    all_metrics.update(metrics)

        # DDP: broadcast metrics from rank 0 to all other ranks. Single small
        # collective — no per-batch sync, no cross-rank eval computation.
        if self._distributed:
            keys = sorted(all_metrics.keys())
            key_list = [keys]
            torch.distributed.broadcast_object_list(key_list, src=0)
            keys = key_list[0]
            if keys:
                if self._rank == 0:
                    buf = torch.tensor([all_metrics[k] for k in keys],
                                       device=self.config.device, dtype=torch.float64)
                else:
                    buf = torch.zeros(len(keys),
                                      device=self.config.device, dtype=torch.float64)
                torch.distributed.broadcast(buf, src=0)
                all_metrics = {k: float(v) for k, v in zip(keys, buf.tolist())}

        self._raw_model.thaw(model_state)
        for head in self._tasks.values():
            head.train()
        return all_metrics

    # ------------------------------------------------------------------
    # Probe mode: freeze encoder, train only task heads
    # ------------------------------------------------------------------

    def probe(
        self,
        task_name: str,
        epochs: int = 20,
        lr: Optional[float] = None,
    ) -> dict[str, float]:
        """Freeze the encoder and train only the named task head.

        This is the standard "linear probing" evaluation: representation
        quality is measured by how well a freshly-trained head performs
        on top of a frozen encoder.

        Args:
            task_name: Key in `self._tasks` to probe.
            epochs: Number of epochs to train the head.
            lr: Learning rate for the head (defaults to config.head_lr or config.lr).

        Returns:
            Val metrics dict after probe training.
        """
        if task_name not in self._tasks:
            raise ValueError(f"Task '{task_name}' not found. Available: {list(self._tasks)}")

        head = self._tasks[task_name]
        head_lr = lr or self.config.head_lr or self.config.lr

        # Freeze encoder
        for p in self.model.parameters():
            p.requires_grad_(False)

        head_params = list(head.parameters())
        has_params = len(head_params) > 0
        if has_params:
            probe_opt = torch.optim.Adam(head_params, lr=head_lr)
            probe_scaler = torch.amp.GradScaler("cuda", enabled=self.scaler.is_enabled())

        head.train()
        for _ in range(epochs):
            for step_idx, raw_batch in enumerate(self.train_batches):
                neg = self.neg_strategy.sample(
                    raw_batch.src, raw_batch.dst, raw_batch.time, self.graph,
                    raw_batch.edge_indices,
                )
                raw_batch.neg = neg
                prepared = self.pipeline.prepare(raw_batch)

                if has_params:
                    probe_opt.zero_grad()
                # No torch.no_grad() here: encoder params are frozen (requires_grad=False)
                # but the computation graph still needs to flow through head params.
                with self._autocast():
                    bundle = self._raw_model.encode(prepared)
                    out = self._route_to_head(head, task_name, bundle, prepared)
                if has_params and out.loss.requires_grad:
                    probe_scaler.scale(out.loss).backward()
                    probe_scaler.step(probe_opt)
                    probe_scaler.update()

        # Unfreeze encoder
        for p in self.model.parameters():
            p.requires_grad_(True)

        return self._evaluate(self.val_batches)


def run_experiment(
    build_fn,
    seeds: list[int] | None = None,
    n_runs: int = 5,
    result_dir: str | None = None,
) -> dict:
    """Run multiple training runs with different seeds and aggregate results.

    Args:
        build_fn: callable(seed: int) -> Engine.
        seeds: explicit seed list. If None, uses [0, 1, ..., n_runs-1].
        n_runs: number of runs (ignored if seeds is provided).
        result_dir: directory to write per-run and aggregated results.

    Returns:
        Dict with per-run results and aggregated mean/std.
    """
    if seeds is None:
        seeds = list(range(n_runs))

    all_results: list[dict[str, float]] = []
    per_run: list[dict] = []

    for i, seed in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"Run {i+1}/{len(seeds)} (seed={seed})")
        print(f"{'='*60}")

        engine = build_fn(seed)
        test_metrics = engine.train()
        all_results.append(test_metrics)
        per_run.append({"seed": seed, "test_metrics": test_metrics})

        del engine
        torch.cuda.empty_cache()

    metric_keys = list(all_results[0].keys()) if all_results else []
    aggregated = {}
    for k in metric_keys:
        vals = [r[k] for r in all_results if k in r]
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        aggregated[k] = {"mean": round(mean, 4), "std": round(std, 4)}
        print(f"{k}: {mean:.4f} ± {std:.4f}")

    output = {
        "n_runs": len(seeds),
        "seeds": seeds,
        "per_run": per_run,
        "aggregated": aggregated,
    }

    if result_dir:
        os.makedirs(result_dir, exist_ok=True)
        path = os.path.join(result_dir, "experiment.json")
        with open(path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults saved to {path}")

    return output

