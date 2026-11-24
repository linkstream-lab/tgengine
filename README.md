<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo.svg">
    <img alt="TGEngine" src="assets/logo.svg" width="460">
  </picture>
</p>

# TGEngine

TGEngine is LinkStream Lab’s PyTorch framework for training on continuous-time dynamic graphs. For each timestamped interaction, the engine samples earlier neighbors, gathers their features and prepares a batch for the model. DyGFormer, FreeDyG, GraphMixer, TGN and DyGMamba share the same training entry point.

[中文](README_zh.md) · [Getting started](docs/getting_started.md) · [Performance report](docs/performance_report.md)

## Run your first experiment

Use Python 3.10 or later in a virtual environment. Install PyTorch 2.4 or later with the build for your GPU. The repository is private, so Git needs credentials for an account with access. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
git clone https://github.com/linkstream-lab/tgengine.git
cd tgengine
python -m pip install .
tgengine train dygformer/uci training.epochs=1 training.result_dir=runs/uci
```

The preset runs DyGFormer on CUDA, downloads missing UCI data under `datasets/`, reports link-prediction average precision (AP), and writes `runs/uci/result.json`. To reuse an existing dataset, append `data.root=/path/to/datasets` to the training command. The installed package includes the presets, so you can launch subsequent runs from any directory.

## Choose a workload

| What you want to do | Entry point |
|---|---|
| Discover trainable models and dataset presets | `tgengine list-models` and `tgengine list-configs` |
| Compare architectures on Wikipedia | `tgengine train graphmixer/wikipedia`, then try `freedyg/wikipedia`, `tgn/wikipedia` or `dygformer/wikipedia` |
| Train a state-space model | `tgengine train dygmamba/tgbl-comment`. The accelerated path requires a compatible CUDA build of [mamba-ssm](https://github.com/state-spaces/mamba). |
| Use your own training configuration | Copy a [bundled YAML file](tgengine/configs), edit it and run `tgengine train my-run.yaml`. |
| Implement another architecture | Declare a `GatherSpec` and implement `forward` on a `PreparedBatch`. [Model guide](docs/adding_models.md) |

The same preset and overrides work in Python.

```python
from tgengine.run import train_from_yaml

metrics = train_from_yaml("dygformer/uci", overrides=["training.epochs=1"])
```

## GPU execution and validation

We strongly recommend an NVIDIA GPU for training acceptance and performance measurements. The native CUDA extension implements one-hop and two-hop recent-neighbor sampling, shared-neighbor counts, and per-position co-occurrence frequencies. Triton covers additional sampling and feature-gather paths. Negative sampling uses PyTorch tensor operations. Mamba acceleration depends on its upstream extension. Prefetching and feature placement can improve throughput independently of a new kernel. [GPU acceptance commands](CONTRIBUTING.md#gpu-acceptance)

## Training when edge features exceed GPU memory

The temporal index and edge feature table can live on different devices. With automatic placement, the engine reserves memory for training, then puts the feature table on the GPU if it fits. A host-resident table supplies the rows needed for each batch. The scheduler can overlap preparation and transfer of the next batch with the current GPU step. [Feature storage, INT8 scales, and BF16 training](docs/getting_started.md#large-histories-int8-edge-features-and-bf16)

On an RTX 4080, a two-layer FP32 DyGMamba trained on the full tgbl-comment graph (44.3 million events) with 128-dimensional INT8 edge features in host memory. With 200 events per batch, the median warmed training step at history length 256 took **19.58 ms with synchronous preparation** and **18.16 ms with fixed prefetch**. These measurements cover 64 timed steps per run, including the optimizer update. [Paired runs and profiler data](benchmarks/results/tgbl-comment-training-io-4080.json)

## DyGFormer benchmark

One epoch on an RTX 4080, with batch size 200 and matched DyGLib comparison settings. The history length below identifies the benchmark configuration. [Hardware, hyperparameters and timing breakdown](docs/performance_report.md)

| Dataset | History length | TGEngine | DyGLib |
|---|---:|---:|---:|
| Wikipedia | 32 | 17.3 s | 25.4 s |
| Reddit | 64 | 86.2 s | 134.8 s |
| LastFM | 512 | 153.2 s | 205.8 s |

## Project resources

[Data formats and evaluation](docs/getting_started.md) · [Architecture](ARCHITECTURE.md) · [API reference](docs/api_reference.md) · [Examples](examples)

[Discussions](https://github.com/linkstream-lab/tgengine/discussions) · [Contributing](CONTRIBUTING.md) · [Security reports](SECURITY.md) · [Software citation](CITATION.cff) · [MIT license](LICENSE)
