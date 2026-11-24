# Getting started

Run one epoch of DyGFormer on UCI to check that your GPU, data loader, and training setup work together.

## Install from source

Use Python 3.10 or newer and an NVIDIA GPU. Clone the TGEngine repository with a Git account that has access.

```bash
git clone https://github.com/linkstream-lab/tgengine.git
cd tgengine
python -m venv .venv
source .venv/bin/activate
```

Install PyTorch 2.4 or newer with CUDA support in the virtual environment. Choose the install command for your platform and CUDA build. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

Then install TGEngine and check which GPU PyTorch sees.

```bash
python -m pip install .
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0))'
tgengine list-configs
```

On a shared machine, check that the printed device matches the GPU assigned to the run.

## Run one epoch

```bash
tgengine train dygformer/uci training.epochs=1 training.result_dir=runs/uci
```

The preset uses CUDA and downloads missing UCI files into `datasets/uci/`. To use data stored elsewhere, append `data.root=/path/to/datasets`, where `/path/to/datasets` contains the `uci/` directory. To download the data in advance, run `tgengine download uci --dest datasets`.

Check the split sizes, training loss, test AP (average precision), and peak allocated GPU memory in the console. The result file records the test AP at the best validation epoch under `result.test_metrics.ap`.

```bash
python -m json.tool runs/uci/result.json
```

## Configure another run

List the available choices with `tgengine list-models`, `tgengine list-configs`, and `tgengine list-datasets`. To edit a preset, export it as YAML and pass the new path to `tgengine train`.

```bash
tgengine show-config dygformer/uci > my-run.yaml
tgengine train my-run.yaml training.epochs=5 training.result_dir=runs/uci-five
```

Dotted overrides apply for that invocation. Set `model.K` to change the number of sampled history events for models that accept it. Set `training.batch_size` to control the number of interactions per batch. Set `training.eval_strategy=all` to validate every epoch, or `training.eval_strategy=every_n training.eval_every=5` for periodic validation. Set `training.checkpoint_dir` to save model checkpoints.

The Python runner takes the same preset or YAML path and returns the test metrics.

```python
from tgengine.run import train_from_yaml

metrics = train_from_yaml("dygformer/uci", overrides=["training.epochs=1"])
print(metrics["ap"])
```

- [Use your own event data or load a benchmark dataset](user_data.md)
- [Configure training and evaluation](training.md)
- [Write a temporal link-prediction model](adding_models.md)
- [Look up Python APIs and evaluation protocols](api_reference.md)

## Train with time windows

A sequence model can sample up to `model.K` past interactions within a time window. With `sampling.strategy=recent`, it takes the newest eligible interactions. The feature MLP can instead use event count, time since the previous event, and pair interaction count computed over each complete window. Use the same time unit as the dataset. These Reddit examples assume seconds.

```bash
tgengine train dygformer/reddit training.epochs=1 sampling.window=86400 sampling.strategy=uniform
tgengine train feature_mlp/reddit training.epochs=1 'model.time_windows=[3600,86400,604800]'
```

For multiple training negatives from per-source event history, set `negative_sampling.name=historical` and `negative_sampling.num_negatives` on a model that supports multiple negatives, such as the feature MLP. AP evaluation uses one negative per positive. [Time-window and negative-sampling APIs](api_reference.md#time-window-queries)

## Large histories, INT8 edge features and BF16

TGEngine can keep edge attributes in host memory while the temporal index and model run on CUDA. The default `data.edge_feature_device: auto` reserves GPU memory for training and places the table on the GPU if it fits. To choose placement explicitly, set it to `cpu` or `device`. Use `data.training_reserve_gib` to set the reserved headroom. Building the temporal index also requires host RAM.

The following configuration uses an existing TGB-format dataset with a 128-column edge feature table and an explicit INT8 scale. Put the edge list and the NPY sidecar under `datasets/tgbl-custom/`. [Edge feature file layout](user_data.md#add-edge-or-node-features)

DyGMamba acceleration requires a compatible mamba-ssm CUDA build. [Mamba installation](https://github.com/state-spaces/mamba)

```yaml
data:
  root: datasets
  dataset: tgbl-custom
  edge_feature_dtype: int8
  edge_feature_scale: 0.007874015748031496
model:
  name: dygmamba
  d_model: 64
  d_edge: 128
  n_layers: 2
  K: 256
training:
  device: cuda
  batch_size: 200
  amp_dtype: bf16
eval:
  name: ap
```

Save the configuration as `large-history.yaml` and run `tgengine train large-history.yaml`. Use BF16 on a GPU that supports it. With no AMP settings, training runs in FP32. To use FP16, set `training.amp_dtype: fp16`. Remove an explicit `training.use_amp: false` when selecting an AMP dtype.

Feature storage and model precision are configured separately. With an explicit INT8 scale, signed INT8 NPY values are stored as codes. Float values are divided by the scale and rounded, and values that are nonfinite or outside the signed INT8 code range after rounding are rejected. The engine decodes the values for the model. By default, edge and node feature storage use `auto`, which calibrates a scale on training data and keeps INT8 only if all rows meet the reconstruction threshold. Set either table's `data.edge_feature_dtype` or `data.node_feature_dtype` to `float32` to preserve its source values in FP32.

With a host table, the run log includes the transfer mode, cache size, and prefetch setting. Use `data.host_feature_transfer` to choose `dense` or `unique` transfers and `data.host_feature_cache_mib=0` to disable the cache. The default `training.async_pipeline=auto` compares synchronous preparation and one-batch prefetch on eligible single-GPU runs. Set it to `true` or `false` to fix the mode. Use `training.replay_batches=false` to disable CUDA Graph replay when comparing compatible FP32 runs.

[RTX 4080 measurements and reproduction commands](https://github.com/linkstream-lab/tgengine/blob/main/docs/performance_report.md)
