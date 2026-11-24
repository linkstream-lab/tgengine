# Train on your own data

TGEngine loads timestamped interactions between node pairs. A local TGB-style CSV is a simple starting point for link prediction. The loader sorts interactions by timestamp and splits them in chronological order.

## Prepare an edge list

Create `datasets/tgbl-my-events/events_edgelist.csv`. The `tgbl-` prefix selects the TGB-style loader, and the filename must match `*edgelist*.csv`. Keep one matching edge list in the dataset directory.

```csv
src,dst,timestamp
0,2,1700000000
1,3,1700000060
0,3,1700000120
1,2,1700000180
0,2,1700000240
1,3,1700000300
0,3,1700000360
1,2,1700000420
0,3,1700000480
1,3,1700000540
```

Use one shared integer ID space for both endpoints. Map external IDs to compact nonnegative IDs before export because TGEngine sizes graph storage using the largest ID plus one. If sources and destinations are different entities with overlapping IDs, give them distinct IDs. Pick one time unit for the entire dataset and preserve event order among your feature rows and edge list. Include enough distinct timestamps for the training, validation, and test sets to have events. Interactions at the query timestamp are excluded from neighbor history.

Save this configuration as `my-events.yaml`.

```yaml
data:
  root: datasets
  dataset: tgbl-my-events
model:
  name: feature_mlp
  K: 32
training:
  device: cuda
  epochs: 1
  batch_size: 200
  result_dir: runs/my-events
eval:
  name: ap
  include_auc: true
```

```bash
tgengine train my-events.yaml
```

The feature MLP uses the recent interaction history and works with just the three topology columns. This run reports AP and ROC-AUC using random negatives sampled from destinations observed during training. For benchmark comparisons, use the dataset's prescribed negative candidates and evaluation protocol.

## Inspect the splits

```python
from tgengine import load_dataset

dataset = load_dataset(
    "tgbl-my-events", dataset_path="datasets", auto_download=False,
    load_eval_negatives=False,
)
print(dataset.summary())
```

By default, the split boundaries are the 70th and 85th percentiles of event timestamps. Events that share a boundary timestamp stay together, so actual counts can differ from 70/15/15. The Python loader also accepts `val_ratio`, `test_ratio` and `split_strategy="time"`. Time-based splitting applies the ratios to the timestamp span.

`dataset.src`, `dataset.dst` and `dataset.time` each have one value per loaded event. `dataset.train_end` and `dataset.val_end` delimit the train, validation and test ranges. For model training in Python, use `dataset.get_batches("train", batch_size=200, device="cuda")` and the corresponding `"val"` and `"test"` splits.

## Add edge or node features

For TGB-style edge attributes, use either numeric CSV columns or an NPY file.

- Add numeric fields such as `weight` and `duration` to the CSV. Set `data.edge_columns: [weight, duration]` in the YAML to select them in model input order.
- Save a two-dimensional array as `datasets/tgbl-my-events/events_edge.npy`. Write one row per event in the original CSV order, optionally preceded by a padding row. Omit `data.edge_columns` to load the sidecar.
- For static node attributes, use a two-dimensional `node_feat.npy` indexed by node ID. A model such as DyGFormer can use this table.

Select a feature-aware model, such as `model.name: graphmixer` with `model.K: 32`, for edge attributes. With that model you can omit `model.d_edge` and let the runner infer the configured width. Some loader paths pad edge features to at least 172 columns for compatibility. Inspect `dataset.edge_feat_dim` when constructing a Python model directly. Use `dataset.decoded_edge_features()` and `dataset.decoded_node_features()` for decoded float tensors.

[Feature placement and precision options](getting_started.md#large-histories-int8-edge-features-and-bf16)

## Use DyGLib files

For dataset names without the `tgbl-` or `tgbseq-` prefix, the loader expects DyGLib-style files under the data root.

```text
datasets/wikipedia/
├── ml_wikipedia.csv
├── ml_wikipedia.npy
└── ml_wikipedia_node.npy
```

The CSV needs `u`, `i` and `ts` columns. Preserve chronological CSV order within splits. If `idx` is present, it identifies the feature row for each event. Without `idx`, use one feature row per CSV event in the original order, optionally preceded by one padding row. The node NPY is optional and indexed by node ID.

The DyGLib loader also holds out selected nodes and excludes their incident events from training. If building an `Engine` around these batches in Python, pass `inductive_edges=dataset.inductive_edges` to include those earlier events in evaluation history. For an example, see the [custom model guide](adding_models.md).

## Use bundled benchmark datasets

Run `tgengine list-datasets` for names supported by automatic download. Run `tgengine download wikipedia --dest datasets` to download explicitly, or set `data.root` to the parent directory of your existing data. The first training run can download missing supported data when the dataset directory is absent or empty.

`load_dataset` also recognizes `tgbl-` and `tgbseq-` benchmark names. It returns one `TemporalDataset`, including `val_neg_candidates` and `test_neg_candidates` when the corresponding fixed negatives are available. Candidate rows must follow the corresponding split's event order. [Dataset and ranking APIs](api_reference.md)
