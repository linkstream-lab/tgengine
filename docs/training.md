# Train and evaluate

Use [Getting started](getting_started.md) to install TGEngine and [Datasets](user_data.md) to prepare the event files.

## Configure and launch a run

List the bundled presets and set overrides as `section.key=value` arguments. The same commands work with `python -m tgengine`.

```bash
tgengine list-configs
tgengine list-models
tgengine train dygformer/wikipedia training.device=cuda training.epochs=1
```

For a configuration you want to edit or reuse, export a preset to a YAML file and pass that file to `train`.

```bash
tgengine show-config dygformer/uci > my-run.yaml
tgengine train my-run.yaml data.root=datasets training.epochs=10
```

`show-config` accepts the same overrides as `train`. It prints merged YAML. The training runner resolves dataset-dependent behavior such as feature placement when it starts.

| YAML section | Settings to change |
|---|---|
| `data` | Set `dataset` and `root`, the directory that contains the dataset folder. A custom YAML without `data.root` uses the working directory. See [Datasets](user_data.md) for feature options. |
| `model` | Set `name` and constructor options for the [selected model](api_reference.md#built-in-model-options). `model.K` controls the neighbor count for sequence models. |
| `training` | Set `device`, `epochs`, `batch_size`, `lr`, `seed`, and [validation settings](api_reference.md#trainconfig). |
| `sampling` | Set a one-hop `window` in timestamp units and choose `strategy: recent` or `uniform`. |
| `negative_sampling` | Choose [how training negatives are drawn](#choose-training-negatives). |
| `eval` | Use `name: ap` for average precision and add `include_auc: true` to also report ROC AUC. |

Quote shell arguments containing arrays, for example `'model.time_windows=[3600,86400]'` for the feature MLP on data with second-based timestamps. This model uses exact time-window aggregates when `model.time_windows` is set. See [time-window queries](api_reference.md#time-window-queries) for the output layout.

## Select a device and precision

Use `training.device=cuda` for GPU training. On a shared machine, set `CUDA_VISIBLE_DEVICES` to the assigned GPU UUID before launching TGEngine. PyTorch numbers devices within the visible list starting at zero.

Training defaults to FP32. On CUDA, set `training.amp_dtype=bf16` on supported hardware or `training.amp_dtype=fp16`. Both enable autocast for training and evaluation. FP16 also uses gradient scaling. `training.use_amp=true` selects FP16 when no dtype is set. Remove an explicit `use_amp: false` before selecting a dtype.

For large indexed histories, `data.edge_feature_device=auto` budgets CUDA memory and can keep edge attributes on the host. Override it with `cpu` or `device`. See [feature placement](user_data.md) for the related memory and transfer settings.

## Choose training negatives

- `negative_sampling.name=random` draws uniformly from destinations observed in the training split.
- `negative_sampling.name=in_batch` draws from the current batch. Set `negative_sampling.mix_random=0.3` to draw roughly 30% of its negatives uniformly from the training destination pool in batches with multiple events.
- `negative_sampling.name=historical` draws from a reservoir of previously ingested training destinations for the same source. Set `negative_sampling.pool_size` to control capacity per source and `negative_sampling.num_negatives` to control the number of draws. Use a model that supports multiple negatives, such as `feature_mlp`. The default evaluation path uses one negative per positive.

Training samplers can draw the current positive destination. For details and additional Python samplers, see [Negative sampling](api_reference.md#negative-sampling).

## Train from Python

Call `tgengine.run.train_from_yaml(path, overrides=())` or `tgengine.run.train_from_config(mapping)` to use the CLI training path from Python. For control over batches, samplers, and evaluation, construct an `Engine` directly.

```python
from tgengine import APEval, Engine, GraphMixer, RandomNegative, TemporalGraph, TrainConfig, load_dataset
from tgengine.utils import seed_everything

config = TrainConfig(epochs=1, device="cuda", eval_strategy="all")
seed_everything(config.seed)
dataset = load_dataset("wikipedia")
batches = {
    split: dataset.get_batches(split, config.batch_size, device=config.device)
    for split in ("train", "val", "test")
}
model = GraphMixer(d_edge=dataset.edge_feat_dim, node_raw_features=dataset.decoded_node_features())
graph = TemporalGraph(dataset.num_nodes, edge_feat_dim=dataset.edge_feat_dim, device=config.device)
engine = Engine(
    model=model,
    graph=graph,
    train_batches=batches["train"],
    val_batches=batches["val"],
    test_batches=batches["test"],
    neg_strategy=RandomNegative(dataset.num_nodes, dataset.dst[:dataset.train_end].unique().to(config.device)),
    eval_protocol=APEval(include_auc=True),
    config=config,
    inductive_edges=dataset.inductive_edges,
)
print(engine.train())
```

Set `training.result_dir` to save metrics and run statistics in `result.json`, and `training.checkpoint_dir` to save `best.pt` when validation improves. To continue training in Python, create a compatible engine with the desired total epoch limit, call `engine.load_checkpoint(path)`, and then call `engine.train(resume=True)`.

## Rank against split-specific candidates

Use `MRREval` or `HitsEval` directly when each split has its own fixed candidates. The example below evaluates a trained stateless model with recent-neighbor histories on a TGB or TGB-Seq dataset with both candidate matrices.

```python
from tgengine import DataPipeline, MRREval, TemporalGraph


def rank_splits(model, dataset, device="cuda", batch_size=32):
    batches = {split: dataset.get_batches(split, batch_size, device) for split in ("train", "val", "test")}
    graph = TemporalGraph(dataset.num_nodes, edge_feat_dim=dataset.edge_feat_dim, device=device)
    graph.preload(batches["train"] + batches["val"] + batches["test"])
    model = model.to(device)
    pipeline = DataPipeline(model.gather_spec, graph)
    val_metrics = MRREval(dataset.val_neg_candidates).evaluate(model, pipeline, batches["val"], graph)
    test_metrics = MRREval(dataset.test_neg_candidates).evaluate(model, pipeline, batches["test"], graph)
    return {"val": val_metrics, "test": test_metrics}
```

Keep batches in their original chronological split order so the candidate rows align with events. The built-in ranking evaluator places tied negatives ahead of the positive, so check the benchmark's tie rule before comparing scores.

The YAML runner selects MRR when `eval` is omitted and test candidates are present. Both `eval.name=mrr` and automatic MRR use the test candidate matrix for validation as well. This can misalign candidates with validation events or fail when the matrix has too few rows. Set `eval.name=ap` for AP-based model selection, then evaluate fixed candidates by split as above.

For three-way AP, use `ThreeWayEval` from Python with a nonempty inductive node pool. The YAML runner accepts `eval.name=three_way` but supplies an empty pool, which causes inductive sampling to fail. Its historical pass also starts with an empty reservoir, so its historical score uses the random fallback. Use the benchmark's historical and inductive sampler definitions when reproducing published results.
