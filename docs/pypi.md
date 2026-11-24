# TGEngine

TGEngine trains models on continuous-time dynamic graphs with PyTorch. It samples timestamped neighbor histories, gathers node and edge features, and evaluates link predictions in event order. The training loop can prefetch the next batch while the GPU computes the current step.

## First training run

Install a [PyTorch build for your hardware](https://pytorch.org/get-started/locally/), then install TGEngine in the same virtual environment. The wheel includes the training presets and CUDA sampler source.

```bash
python -m pip install tgengine
tgengine list-configs
tgengine train dygformer/wikipedia training.epochs=1
```

The Wikipedia preset uses CUDA and downloads data into the working directory's `datasets/` folder. For existing data, pass `data.root=/path/to/datasets`. To run the same example on CPU, add `training.device=cpu`. You can also pass a path to your own YAML file.

The default installation supports DyGFormer, FreeDyG, GraphMixer and TGN. Mamba acceleration requires a matching [mamba-ssm installation](https://github.com/state-spaces/mamba#installation). A native CUDA sampler build requires a compatible CUDA toolkit and host compiler.

[Configuration and dataset formats](https://github.com/linkstream-lab/tgengine/blob/main/docs/getting_started.md) · [Adding a model](https://github.com/linkstream-lab/tgengine/blob/main/docs/adding_models.md) · [Performance measurements](https://github.com/linkstream-lab/tgengine/blob/main/docs/performance_report.md) · [Issue tracker](https://github.com/linkstream-lab/tgengine/issues)
