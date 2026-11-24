from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 200
    lr: float = 1e-4
    # Optional separate learning rate for task heads.
    # When set, encoder (model) uses `lr` and heads use `head_lr`.
    # When None, all parameters share `lr`.
    head_lr: Optional[float] = None
    patience: int = 5
    device: str = "cuda"
    seed: int = 42
    async_pipeline: bool | Literal["auto"] = "auto"
    checkpoint_dir: Optional[str] = None
    use_amp: bool | None = None
    grad_clip: float = 1.0
    compile_model: bool = False
    warmup_steps: int = 0

    # Distributed training (DDP). When True, Engine wraps the model with
    # DistributedDataParallel and uses a DistributedSampler to shard batches
    # across ranks. The process group must be initialized externally (e.g. via
    # `torchrun`); Engine detects torch.distributed.is_initialized() and adapts.
    distributed: bool = False
    dist_backend: str = "nccl"
    find_unused_parameters: bool = False

    # Eval scheduling
    eval_strategy: Literal["adaptive", "every_n", "all"] = "adaptive"
    eval_every: int = 1
    min_eval_gap: int = 1
    max_eval_gap: int = 10
    loss_threshold: float = 0.02

    # Multi-task early stopping rule:
    #   "primary"     — stop when primary_metric stops improving (default)
    #   "all_improve" — stop only when ALL tracked val metrics stop improving
    stopping_rule: Literal["primary", "all_improve"] = "primary"

    # Logging & tracking
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None
    result_dir: Optional[str] = None

    replay_batches: bool = False
    skip_empty_histories: bool = False
    amp_dtype: Literal["bf16", "fp16"] | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if type(self.async_pipeline) is not bool and self.async_pipeline != "auto":
            raise ValueError("training.async_pipeline must be true, false or 'auto'")
        if self.amp_dtype not in (None, "bf16", "fp16"):
            raise ValueError("training.amp_dtype must be 'bf16' or 'fp16'")
        if self.use_amp is not None and type(self.use_amp) is not bool:
            raise ValueError("training.use_amp must be a boolean")
        if self.use_amp is False and self.amp_dtype is not None:
            raise ValueError("training.amp_dtype conflicts with training.use_amp=false")
        self.use_amp = bool(self.use_amp or self.amp_dtype is not None)
        if self.use_amp and not self.device.startswith("cuda"):
            raise ValueError(
                f"AMP requires a CUDA device, but device='{self.device}'. "
                "Set use_amp=False and omit amp_dtype when running on CPU."
            )

    @property
    def effective_amp_dtype(self) -> Literal["bf16", "fp16"] | None:
        return (self.amp_dtype or "fp16") if self.use_amp else None
