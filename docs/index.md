# TGEngine user guide

TGEngine trains PyTorch models on timestamped graph interactions. Each training batch queries the history available before its events, gathers features and scores positive and negative links.

[Run DyGFormer on UCI](getting_started.md) to check your CUDA installation and get a validation score from your first training run.

| Task | Guide |
|---|---|
| Choose a model, customize a preset, or read training results | [Train and evaluate](training.md) |
| Load your own event stream, node IDs and feature columns | [Bring your own data](user_data.md) |
| Implement a model with the same sampler and training loop | [Add a model](adding_models.md) |
| Look up batch fields, sampling semantics and evaluation interfaces | [Python API](api_reference.md) |
| Trace an event through sampling, feature lookup, scoring and state updates | [Architecture](architecture.md) |
| Estimate graph memory and handle host-backed attributes | [Large graph storage](large_graphs.md) |
| Choose feature placement, prefetch and GPU operators | [GPU execution](gpu_execution.md) |
| Compare training throughput, operator latency, memory and validation results | [Performance evidence and trial data](performance.md) |

For a reproducible example or a question about a run, use the [issue tracker](https://github.com/linkstream-lab/tgengine/issues/new/choose) or [discussions](https://github.com/linkstream-lab/tgengine/discussions).
