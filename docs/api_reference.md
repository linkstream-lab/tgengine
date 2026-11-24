# Python API reference

For runnable CLI and Python examples, see [Train and evaluate](training.md). The names below are exported from `tgengine` unless a module path is shown.

## Datasets and history

### `load_dataset`

```text
load_dataset(
    dataset_name, dataset_path="datasets", val_ratio=0.15, test_ratio=0.15,
    split_strategy="event", auto_download=True, *, load_features=True,
    edge_columns=None, load_eval_negatives=True, node_feature_dtype="auto",
    edge_feature_dtype="auto", edge_feature_scale=None,
) -> TemporalDataset
```

The name selects the format. `tgbl-*` loads TGB, `tgbseq-*` loads TGB-Seq, and other names use DyGLib format. Known missing datasets download by default. `split_strategy="event"` computes boundaries from event quantiles. `"time"` uses fractions of the timestamp span. See [Datasets](user_data.md) for file layouts and feature encoding.

`TemporalDataset` provides event tensors `src`, `dst`, and `time`, split boundaries `train_end` and `val_end`, and feature widths `edge_feat_dim` and `node_feat_dim`. `get_batches(split, batch_size, device="cuda", inductive_only=False)` returns chronological `RawBatch` objects for `"train"`, `"val"`, or `"test"`. When available, the new-node mask filters validation or test batches with `inductive_only=True`.

`edge_feat` and `node_feat` are the storage tensors and can contain INT8 codes. Use `decoded_edge_features(device="cpu")` or `decoded_node_features(device="cpu")` for physical values. Batches already provide decoded values. Fixed ranking candidates, when available, are stored in `val_neg_candidates` and `test_neg_candidates` as separate split-aligned matrices.

### `TemporalGraph`

```text
TemporalGraph(
    num_nodes, edge_feat_dim=172, device="cuda",
    overflow_size=64, buffer_size=None, use_triton=True,
)
```

Mutable history on CPU or CUDA with a static compressed sparse row (CSR) index and bounded per-node storage for events added after freezing. `buffer_size` overrides `overflow_size` when supplied.

| Method | Behavior |
|---|---|
| `advance(src, dst, time, edge_feat=None)` | Ingest an event batch. |
| `preload(batches)` | Build a frozen CSR from raw batches. |
| `freeze_csr()` | Freeze the initial history into CSR. |
| `recent(nodes, times, k, *, include_edge_feat=True)` | Return up to K incidences per node strictly before the query times. |
| `recent_2hop(nodes, times, k1, k2, *, include_edge_feat=True)` | Return first- and second-hop history in `NeighborData`. |
| `snapshot()` / `restore(snap)` | Save and restore mutable graph state. |

### Time-window queries

Use `IndexedHistory.from_dataset(dataset, batch_size, width, device)` with contiguous unlabeled splits. It returns training and evaluation histories plus the three batch sequences in train, validation, test order. The training view contains training edges. The evaluation view also includes held-out history. Each query only sees events in `[cutoff - width, cutoff)`. Supply widths in the same units as the dataset timestamps.

```python
import torch
from tgengine import IndexedHistory, load_dataset

events = load_dataset("reddit", "datasets", load_features=False)
train, evaluation, batches = IndexedHistory.from_dataset(events, 200, 0, "cuda")
batch = batches[0][len(batches[0]) // 2]
stats = train.window_aggregates(batch.src, batch.time, [3600, 86400], partners=batch.dst)
rows = train.sample_window(batch.src, batch.time, 86400, 128, strategy="uniform",
                           generator=torch.Generator(device="cuda").manual_seed(42))
neighbors = train.neighbors_from_rows(batch.src, rows)
```

- `counts`, `latest_age` and optional `partner_counts` have shape `[queries, windows]`. Counts cover all incidences in each interval, independently of K. An empty window has count and age zero.
- `sample_window` returns event-table row indices in chronological order, left-padded with `-1`. Pass `strategy="recent"` for the most recent K, or `"uniform"` to sample up to K incidences without replacement. Row indices refer to the index’s event table, which may reorder input rows when it constructs the splits. The two directed incidences of a self-loop share one event row. Uniform sampling uses a GPU kernel for K up to 1024.
- `neighbors_from_rows` accepts rows returned by the index. To also gather edge attributes, load the dataset with features and pass `events.edge_feat_dim` as the index width. When INT8 edge attributes are on the GPU, the index decodes them directly into the FP32 output for windowed and ordinary recent-neighbor queries.
- Custom models can set `GatherSpec(time_windows=(3600, 86400))`. The pipeline returns `batch.pair_window_features` in positive-pair then flattened negative-pair order. The remaining axes are endpoint (source, target), window, and statistic (count, latest age, interactions with the other endpoint). Use `NeighborSpec(for_nodes=())` when only the statistics are needed.

### Streaming history

For a live stream, call `TemporalGraph.recent` before `advance` to train on the current batch, then append it. Static CSR history is retained alongside a bounded per-node ring of newly ingested incidences. On supported GPU inputs, the framework selects the final event positions before reading wide features. Equal timestamps retain insertion order within each storage tier, with CSR entries preceding ring entries. `overflow_size` controls how many recent additions each node retains.

## Model inputs

`GatherSpec(neighbors=NeighborSpec(), co_occurrence=False, memory=False, time_windows=())` declares data dependencies. `DataPipeline(spec, graph).prepare(raw_batch)` materializes the requested tensors. Set `raw_batch.neg` when preparing a link prediction batch directly.

| `NeighborSpec` argument | Default | Behavior |
|---|---|---|
| `k` | `32` | One-hop history length. |
| `k2` | `0` | Second-hop history length. Zero disables it. |
| `strategy` | `"recency"` | `"recency"` and `"recent"` select the latest incidences. `"uniform"` requires a one-hop time window. |
| `include_edge_feat` | `True` | When false, neighbor edge features have width zero. |
| `for_nodes` | `("src", "dst", "neg")` | Endpoints whose histories the pipeline should fetch. |
| `window` | `None` | Optional one-hop lookback in dataset timestamp units. Requires `IndexedHistory`. |

### Batch shapes

B is the number of positive events, N is the number of negatives per event, and K is the neighbor sequence length.

| Field | Shape and meaning |
|---|---|
| `RawBatch.src`, `dst`, `time` | `[B]`. Event endpoints and timestamps, retained in `PreparedBatch`. |
| `RawBatch.edge_feat` | Optional `[B, d_edge]`. Current-event attributes used by state updates. |
| `RawBatch.neg` / `PreparedBatch.neg` | `[B]` or `[B, N]`. Negative destinations. |
| `RawBatch.edge_indices` | Optional `[B]` event IDs for samplers that index a global candidate table. |
| `neg_src` | Optional `[B]` negative sources on either batch type. |
| `PreparedBatch.src_neighbors`, `dst_neighbors`, `neg_neighbors` | `NeighborData` for requested endpoints or `None`. Multiple negatives flatten in event-major order to B × N queries. |
| `PreparedBatch.co_occurrence` | Optional `[B]`. Counts valid source slots with an ID found in destination history. Repeated source slots count separately. |
| `node_labels`, `edge_labels`, `node_feat` | Optional task inputs available on both batch types. |

`NeighborData` has `neighbor_ids`, `timestamps`, and boolean `mask` of shape `[queries, K]`, and `edge_feats` of shape `[queries, K, d_edge]`. The optional `hop2_ids`, `hop2_times`, and `hop2_mask` append a second-hop axis. `hop2_feats` adds the feature width after that axis.

## Models

`TemporalModel` subclasses receive `PreparedBatch` in `forward(batch)`. Implement this method for custom link scoring or implement `encode(batch)` to use the base dot-product scoring and binary cross-entropy. The task-head API requires `encode`, which returns an `EmbeddingBundle` with `src`, `dst`, `neg`, and optional pair-dependent `src_for_neg`. See [Adding a model](adding_models.md).

`ModelOutput(loss, pos_score, neg_score)` carries a scalar loss and logits shaped `[B]` for positives and `[B]` or `[B, N]` for negatives. Optional fields carry node predictions and labels, edge predictions and labels, and anomaly scores.

For stateful models, override `reset_epoch_state()`, `evolve(src, dst, time, edge_feat=None)`, and `freeze()` / `thaw(state)` to manage state across chronological training and evaluation. Independent ranking models advertise `supports_independent_encode` and implement `encode_nodes(neighbors, times)` and `score_pairs(src_emb, dst_emb)`. Override `encode_query_nodes(nodes, neighbors, times)` when ranking requires node IDs.

### Built-in model options

Use these as keyword arguments in Python or as keys under `model` in YAML. The class definitions list the full signatures and defaults.

| Python class | YAML name | Common options |
|---|---|---|
| [`DyGFormer`](https://github.com/linkstream-lab/tgengine/blob/main/tgengine/models/dygformer.py) | `dygformer` | `K`, `patch_size`, `d_model`, `d_edge`, `d_time`, `d_channel`, `n_layers`, `n_heads` |
| [`GraphMixer`](https://github.com/linkstream-lab/tgengine/blob/main/tgengine/models/graphmixer.py) | `graphmixer` | `K`, `d_model`, `d_edge`, `d_time`, `num_layers`, `dropout` |
| [`TGN`](https://github.com/linkstream-lab/tgengine/blob/main/tgengine/models/tgn.py) | `tgn` | Required `num_nodes` in Python, plus `K`, `d_model`, `d_edge`, `n_gru_layers` |
| [`FreeDyG`](https://github.com/linkstream-lab/tgengine/blob/main/tgengine/models/freedyg.py) | `freedyg` | `K`, `d_model`, `d_edge`, `d_time`, `d_nif`, `num_layers` |
| [`DyGMamba`](https://github.com/linkstream-lab/tgengine/blob/main/tgengine/models/dygmamba.py) | `dygmamba` | `K`, `d_model`, `d_edge`, `n_layers`, `batch_endpoints`, `short_scan` |
| [`TemporalFeatureMLP`](https://github.com/linkstream-lab/tgengine/blob/main/tgengine/models/feature_mlp.py) | `feature_mlp` | `K`, `hidden_dim`, `time_windows` |

`DyGMamba` uses its GRU encoder on CPU and Mamba on CUDA when the extension is available. `CrossMamba` is also available through Python with the Mamba CUDA extension and Triton. [CrossMamba source](https://github.com/linkstream-lab/tgengine/blob/main/tgengine/models/crossmamba.py)

## Engine

```text
Engine(
    model, graph, train_batches, val_batches, test_batches, neg_strategy,
    eval_protocol=None, config=None, tasks=None, task_weights=None,
    eval_protocols=None, primary_metric=None, inductive_edges=None,
    eval_neg_strategy=None, preloaded_eval_graph=None,
)
```

Supply `eval_protocol` for a single evaluator or `eval_protocols` for a mapping of evaluators. The engine merges their metric dictionaries and selects by `primary_metric` or the inferred metric. `tasks` maps names to task heads or `(head, batches)` pairs. `task_weights` controls their contributions to the loss. See the [multi-task example](https://github.com/linkstream-lab/tgengine/blob/main/examples/multi_task.py).

The engine builds training and evaluation histories by default. Pass `preloaded_eval_graph` with compatible frozen training and evaluation histories, for example the pair returned by `IndexedHistory.from_dataset`. Use `eval_neg_strategy` to choose a separate sampler. By default the engine uses the training sampler for evaluation, with a one-negative view of the same reservoir for multi-negative `HistoricalNegative`.

| Method | Behavior |
|---|---|
| `train(resume=False)` | Return the test metrics from the epoch selected by validation. |
| `save_checkpoint(path)` | Save model, optimizer, scaler, optional task heads, epoch, best validation score, and configuration. |
| `load_checkpoint(path)` | Restore checkpoint state into an existing compatible engine and return its saved epoch. Call `train(resume=True)` to continue from the following epoch. |

`run_experiment(build_fn, seeds=None, n_runs=5, result_dir=None)` calls `build_fn(seed)` to create an engine per run. It returns per-run results and aggregated mean and standard deviation, and writes `experiment.json` when `result_dir` is set. With no explicit seeds, it uses integers from zero through `n_runs - 1`.

### TrainConfig

These are Python defaults. Presets and the YAML runner can provide different settings. See the [configuration source](https://github.com/linkstream-lab/tgengine/blob/main/tgengine/engine/config.py) for the full field list.

| Fields | Defaults | Behavior |
|---|---|---|
| `epochs`, `batch_size`, `lr` | `100`, `200`, `1e-4` | Epoch limit, configured batch size, and Adam learning rate. Construct Python batches with your desired size. |
| `head_lr`, `grad_clip`, `warmup_steps` | `None`, `1.0`, `0` | Optional separate task-head rate, gradient norm clipping (zero disables it), and LR warmup. |
| `device`, `seed` | `"cuda"`, `42` | Target device and seed used by the YAML runner. Seed random number generators before building a Python engine when needed. |
| `eval_strategy`, `eval_every` | `"adaptive"`, `1` | `"all"` evaluates every epoch. `"every_n"` evaluates at the interval and final epoch. |
| `min_eval_gap`, `max_eval_gap`, `loss_threshold` | `1`, `10`, `0.02` | Adaptive evaluation runs at the first and final epochs, and in between based on gaps and relative loss change. |
| `patience` | `5` | Consecutive validation checks without improvement before early stopping. Set zero to disable. |
| `use_amp`, `amp_dtype` | Disabled, `None` | CUDA autocast. `"bf16"` or `"fp16"` enables it. `use_amp=True` without a dtype selects FP16. |
| `async_pipeline`, `compile_model` | `"auto"`, `False` | Prefetch selection and `torch.compile`. |
| `replay_batches`, `skip_empty_histories` | `False`, `False` | Optional CUDA Graph replay and empty-history compaction for supported workloads. |
| `distributed`, `find_unused_parameters` | `False`, `False` | DDP options. Initialize the process group externally before creating the engine. |
| `checkpoint_dir`, `result_dir` | `None`, `None` | Set to write `best.pt` and `result.json`, respectively. |
| `wandb_project`, `wandb_run_name` | `None`, `None` | Optional Weights & Biases tracking. |

## Negative sampling

| Sampler | Behavior |
|---|---|
| `RandomNegative(num_nodes, valid_dst_nodes=None)` | Uniform draws over the supplied destination pool or all node IDs. |
| `HistoricalNegative(num_nodes, pool_size=512, device="cuda", *, num_negatives=1)` | Draws with replacement from each source's ingested history. An empty reservoir draws uniformly over all node IDs. The engine resets the reservoir each epoch. Previously observed destinations can include the current positive. |
| `InBatchNegative(num_nodes, mix_random=0.0, valid_dst_nodes=None)` | Uses destinations from the current batch, with optional uniform random draws for a fraction of the batch. |
| `InductiveNegative(inductive_nodes)` | Uniform draws from a caller-supplied nonempty tensor of eligible nodes. |
| `FixedNegative(neg_lists)` | Looks up candidate rows by `RawBatch.edge_indices`. Supply those indices when preparing batches for this sampler. |

The Python API also exports `DyGLibHistoricalNegative`, `DyGLibInductiveNegative`, and `VectorizedHistoricalNegative` for [DyGLib-compatible sampling](https://github.com/linkstream-lab/tgengine/blob/main/tgengine/pipeline/negatives_compat.py). See the [sampling design](https://github.com/linkstream-lab/tgengine/blob/main/docs/negative_sampling_design.md) for protocol differences.

## Evaluation protocols

| Protocol | Outputs and inputs |
|---|---|
| `APEval(include_auc=False)` | `ap`, with optional `auc`. Use one negative per positive. |
| `AUCEval()` | `auc`. Use one negative per positive. |
| `ThreeWayEval(num_nodes, inductive_nodes, device="cuda")` | `ap_random`, `ap_historical`, `ap_inductive`. Supply a nonempty inductive node pool. |
| `MRREval(neg_lists)` | `mrr` from fixed candidates in evaluation batch order. |
| `HitsEval(neg_lists, ks=None)` | `hits@k` from fixed candidates, with K values of 1, 3, and 10 by default. |
| `NodeClsEval(num_classes, include_auc=False, head=None)`, `EdgeClsEval(num_classes, include_auc=False)` | `acc`, `f1_macro`, and optional AUC when available. |
| `NodeRegEval()`, `EdgeRegEval(head=None)` | `mae` and `rmse`. |
| `AnomalyEval(label_source="node", head=None)` | `auroc` and `ap`. |

Ranking protocols consume one candidate row per event in evaluation order and start at row zero for each evaluation call. Candidates tied with the positive score count against its rank. See [Split-specific ranking](training.md#rank-against-split-specific-candidates).

## Neural components

These components are available from [`tgengine.nn`](https://github.com/linkstream-lab/tgengine/blob/main/tgengine/nn/__init__.py).

| Components | Interface |
|---|---|
| `Time2Vec`, `HarmonicEncoder`, `FixedCosineTimeEncoder` | Accept time deltas and append a feature dimension of size `d_model`. |
| `TransformerSeqEncoder`, `GRUSeqEncoder`, `MambaSeqEncoder`, `MeanPoolEncoder` | Accept sequences `[B, K, d_model]` and a valid-position boolean mask `[B, K]`, returning `[B, d_model]`. |
| `ConcatDecoder`, `ConcatMLPDecoder`, `BilinearDecoder`, `MergeDecoder` | Accept two embeddings and return pair scores. |
