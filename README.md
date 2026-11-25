<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo.svg">
    <img alt="TGEngine" src="assets/logo.svg" width="460">
  </picture>
</p>

# TGEngine

TGEngine is LinkStream Lab’s PyTorch framework for training on continuous-time dynamic graphs. For each timestamped interaction, the engine samples earlier neighbors, gathers their features and prepares a batch for the model. DyGFormer, FreeDyG, GraphMixer, TGN and DyGMamba share the same training entry point.

[中文](README_zh.md) · [User documentation](docs/index.md) · [First GPU run](docs/getting_started.md) · [Performance report](docs/performance.md)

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
| Use your own training configuration | Run `tgengine show-config dygformer/uci > my-run.yaml`, edit it and run `tgengine train my-run.yaml`. |
| Implement another architecture | Declare a `GatherSpec` and implement `forward` on a `PreparedBatch`. [Model guide](docs/adding_models.md) |

The same preset and overrides work in Python.

```python
from tgengine.run import train_from_yaml

metrics = train_from_yaml("dygformer/uci", overrides=["training.epochs=1"])
```

## GPU execution and validation

We strongly recommend an NVIDIA GPU for training acceptance and performance measurements. TGEngine provides GPU operations for causal neighbor sampling, exact time-window statistics, co-occurrence counts, streaming history updates and historical negative sampling. Mamba uses its upstream CUDA extension. [Temporal operator API](docs/api_reference.md#time-window-queries) · [GPU acceptance commands](CONTRIBUTING.md#gpu-acceptance)

## Training when edge features exceed GPU memory

The temporal index and edge feature table can live on different devices. With automatic placement, the engine reserves memory for training, then puts the feature table on the GPU if it fits. A host-resident table supplies the rows needed for each batch. The scheduler can overlap preparation and transfer of the next batch with the current GPU step. [Feature storage, INT8 scales, and BF16 training](docs/getting_started.md#large-histories-int8-edge-features-and-bf16)

On an RTX 4080, a two-layer FP32 DyGMamba trained on a full tgbl-comment index of 44.3 million events with 128-dimensional INT8 features in host memory. At 200 events per batch and K=256, fixed prefetch reduced the median training step from **20.70 to 18.52 ms**. At K=128, synchronous preparation was faster. [Timing windows, GPU activity and trial data](docs/performance.md#when-host-prefetch-helps)

[Large graph storage](docs/large_graphs.md)

## DyGFormer benchmark

Both paths ran TGEngine’s DyGFormer on an RTX 4080 with 200 events per batch. The local reference sampled on the CPU using a DyGLib-style adjacency list. The times cover a training pass and exclude setup and evaluation. [Benchmark conditions](docs/performance.md#historical-cpu-sampling-baseline)

| Dataset | History length | TGEngine | CPU-sampled reference |
|---|---:|---:|---:|
| Wikipedia | 32 | 17.3 s | 25.4 s |
| Reddit | 64 | 86.2 s | 134.8 s |
| LastFM | 512 | 153.2 s | 205.8 s |

## Project resources

[Bring your own data](docs/user_data.md) · [Training and evaluation](docs/training.md) · [Architecture](docs/architecture.md) · [API reference](docs/api_reference.md) · [Examples](examples)

[Discussions](https://github.com/linkstream-lab/tgengine/discussions) · [Contributing](CONTRIBUTING.md) · [Security reports](SECURITY.md) · [Software citation](CITATION.cff) · [MIT license](LICENSE)
