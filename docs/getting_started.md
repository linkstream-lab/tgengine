# Getting Started with TGEngine

This guide walks you through installing TGEngine, running your first experiment, and understanding the framework's core concepts.

## Installation

In a virtual environment, install a [CUDA-enabled PyTorch build for your NVIDIA GPU](https://pytorch.org/get-started/locally/) and then TGEngine. Training presets ship with the package.

```bash
python -m pip install git+https://github.com/linkstream-lab/tgengine.git
tgengine list-configs
tgengine train dygformer/wikipedia training.epochs=1
```

Train on Wikipedia with one of `dygformer`, `freedyg`, `graphmixer` or `tgn`. For example, to run FreeDyG on the GPU for one epoch:

```bash
tgengine train freedyg/wikipedia training.device=cuda training.epochs=1 training.eval_strategy=all
```

## Preparing Data

TGEngine supports two dataset formats:

### DyGLib Format (default)

Expected directory structure:
```
datasets/wikipedia/
├── ml_wikipedia.csv       # columns: u, i, ts, label, idx
├── ml_wikipedia.npy       # edge features indexed by event ID
└── ml_wikipedia_node.npy  # node features (optional)
```

The standard DyGLib table has a padding row at index 0. CSV `idx` selects the edge feature row before the temporal split. Without `idx`, features must follow CSV order, with one row per event and an optional leading padding row. Node feature rows are indexed by node ID.

```python
from tgengine import load_dataset

dataset = load_dataset("wikipedia", dataset_path="datasets")
# dataset.src, dataset.dst, dataset.time — full edge list
# dataset.train_end, dataset.val_end — split boundaries
# dataset.edge_feat — (N, 172) padded edge features
```

### TGB Format

```python
from tgengine.core.dataset import load_tgb_dataset

dataset, val_negs, test_negs = load_tgb_dataset("tgbl-wiki", dataset_path="datasets")
# val_negs: (N_val, N_neg) fixed negative candidate lists
# test_negs: (N_test, N_neg) fixed negative candidate lists
```

## Core Concepts

### 1. TemporalGraph

GPU-resident storage for dynamic edges. Uses a frozen CSR (Compressed Sparse Row) for efficient neighbor lookups and a ring buffer for incremental updates.

```python
from tgengine import TemporalGraph

graph = TemporalGraph(
    num_nodes=9228,
    buffer_size=32,        # ring buffer capacity per node
    edge_feat_dim=172,
    device="cuda",
)

# Add edges (typically done by Engine automatically)
graph.advance(src, dst, timestamps, edge_features)

# Query recent neighbors
neighbors = graph.recent(node_ids, query_times, k=32)
# neighbors.neighbor_ids: (B, K)
# neighbors.timestamps:   (B, K)
# neighbors.edge_feats:   (B, K, d)
# neighbors.mask:         (B, K) — True for valid entries
```

### 2. GatherSpec + PreparedBatch

The key abstraction that separates model logic from data preparation:

```python
from tgengine import GatherSpec, NeighborSpec

# Model declares what it needs (static, at class level)
class MyModel(TemporalModel):
    gather_spec = GatherSpec(
        neighbors=NeighborSpec(k=32),  # 32 most recent neighbors
    )
```

The `DataPipeline` reads this spec and produces a `PreparedBatch`:
```python
# PreparedBatch fields:
batch.src            # (B,) source node IDs
batch.dst            # (B,) destination node IDs  
batch.neg            # (B,) negative node IDs
batch.time           # (B,) timestamps
batch.edge_feat      # (B, d) edge features

batch.src_neighbors  # NeighborData for source nodes
batch.dst_neighbors  # NeighborData for destination nodes
batch.neg_neighbors  # NeighborData for negative nodes
# Each NeighborData has: .neighbor_ids, .timestamps, .edge_feats, .mask
```

### 3. TemporalModel

Base class for all models. You only need to implement:

```python
class MyModel(TemporalModel):
    gather_spec = GatherSpec(...)  # what data you need

    def forward(self, batch: PreparedBatch) -> ModelOutput:
        # compute embeddings and return scores
        ...
        return ModelOutput(
            pos_score=pos_scores,   # (B,) logits for positive edges
            neg_score=neg_scores,   # (B,) logits for negative edges
            loss=loss,              # scalar training loss
        )
```

Optional methods for stateful models (e.g., TGN):
- `evolve(src, dst, time, edge_feat)` — update internal state after each batch
- `freeze() -> state` — snapshot state before eval
- `thaw(state)` — restore state after eval

Optional methods for MRR evaluation:
- `encode_nodes(neighbors, times) -> embeddings` — encode nodes independently
- `score_pairs(src_emb, dst_emb) -> scores` — score pairs from embeddings

### 4. Engine

Manages the complete training lifecycle:

```python
from tgengine import Engine, TrainConfig, APEval, RandomNegative

engine = Engine(
    model=model,
    graph=graph,
    train_batches=dataset.get_batches("train", batch_size=200),
    val_batches=dataset.get_batches("val", batch_size=200),
    test_batches=dataset.get_batches("test", batch_size=200),
    neg_strategy=RandomNegative(dataset.num_nodes),
    eval_protocol=APEval(),
    config=TrainConfig(
        epochs=100,
        lr=1e-4,
        eval_strategy="adaptive",  # smart eval scheduling
        patience=0,                # 0 = run all epochs
        result_dir="results/",     # auto-save result.json
    ),
)

test_metrics = engine.train()
```

## Eval Protocols

### AP / AUC-ROC (Binary Classification)

```python
from tgengine import APEval, AUCEval

# AP only (default)
eval_proto = APEval()

# AP + AUC together
eval_proto = APEval(include_auc=True)

# AUC only
eval_proto = AUCEval()
```

### Three-Way Negative Evaluation

```python
from tgengine import ThreeWayEval

eval_proto = ThreeWayEval(
    num_nodes=dataset.num_nodes,
    inductive_nodes=inductive_node_tensor,
    device="cuda",
)
# Returns: {"ap_random": ..., "ap_historical": ..., "ap_inductive": ...}
```

### MRR / Hits@K (Ranking with Fixed Negatives)

```python
from tgengine import MRREval, HitsEval

# For TGB-style evaluation with fixed negative lists
eval_proto = MRREval(neg_lists=test_neg_tensor)  # (N_test, N_neg)
eval_proto = HitsEval(neg_lists=test_neg_tensor, ks=[1, 3, 10])
```

## Negative Sampling Strategies

```python
from tgengine import (
    RandomNegative,          # uniform random
    HistoricalNegative,      # reservoir-sampled historical edges
    InductiveNegative,       # sample from unseen nodes
    InBatchNegative,         # use other positive dst in batch
    FixedNegative,           # TGB fixed negative lists
)

# Historical with reservoir sampling (GPU, O(B))
neg = HistoricalNegative(num_nodes=9228, pool_size=512, device="cuda")

# In-batch with random mixing
neg = InBatchNegative(num_nodes=9228, mix_random=0.3)
```

## Eval Scheduling Strategies

```python
TrainConfig(
    # Option 1: Adaptive (default, recommended)
    eval_strategy="adaptive",
    loss_threshold=0.02,    # eval when loss changes > 2%
    max_eval_gap=10,        # force eval every 10 epochs max
    min_eval_gap=1,         # allow eval every epoch if loss is volatile

    # Option 2: Fixed interval
    eval_strategy="every_n",
    eval_every=5,           # eval every 5 epochs

    # Option 3: Every epoch (TGM-style)
    eval_strategy="all",
)
```

## Multi-Run Experiments

```python
from tgengine.engine import run_experiment

def build_engine(seed):
    dataset = load_dataset("wikipedia", dataset_path="datasets")
    graph = TemporalGraph(...)
    model = DyGFormer(...)
    return Engine(model, graph, ..., config=TrainConfig(seed=seed))

results = run_experiment(
    build_fn=build_engine,
    seeds=[1, 2, 3, 4, 5],
    result_dir="results/dygformer_wiki/",
)
# Prints: ap: 0.9908 +- 0.0012
# Saves: results/dygformer_wiki/experiment.json
```

## YAML Configuration

Start with the [DyGFormer Reddit configuration](../configs/dygformer/reddit.yaml). Override individual settings on the command line:

```bash
python -m tgengine train dygformer/reddit data.root=datasets training.epochs=10
```

The runner prints the effective neighbor count, setup time, and training time including evaluation. CUDA runs also report peak allocated GPU memory. Set `model.K` explicitly to change the neighbor count.

### Train on temporal features

```bash
python -m tgengine train configs/feature_mlp/reddit.yaml data.root=datasets training.epochs=4
```

`feature_mlp` scores a pair from each endpoint's recent event count, time since its last event, and count of interactions with the other endpoint. Only events strictly before the query time enter the window. Set `model.K` to change its length. This configuration skips raw edge and node attributes and enables CUDA Graph replay for compatible FP32 training batches. CPU runs use the same features. Set `training.replay_batches=false` for eager execution. [Benchmark results](performance_report.md)

## Next Steps

- See [Adding a New Model](adding_models.md) for a step-by-step guide
- See [API Reference](api_reference.md) for complete API documentation
- Check `examples/` for runnable scripts

### Large histories, INT8 edge features and BF16

A complete YAML for a TGB-format dataset with a 128-column edge feature table:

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

Run `tgengine train train.yaml`. On scnu use `scripts/run_mamba.sh -m tgengine train train.yaml` with the authorized GPU selected. Place the topology CSV (`*_edgelist.csv`) and feature sidecar (`*_edge.npy`) under `datasets/tgbl-custom/`. The NPY needs one row per original CSV event, optionally preceded by one padding row. Native INT8 values are codes. Floating-point NPY values and numeric CSV feature columns are physical values and are encoded as `round(value / scale)`. The loader rejects nonfinite or out-of-range rounded codes. For CSV inputs, use `data.edge_columns` to select and order named attributes. The model receives decoded floating-point values, including current events and historical neighbors. With no dtype setting, both static node features and edge features use `auto`. Each table gets a candidate INT8 scale calibrated on training events or on nodes observed during training. The loader checks every row in blocks. It keeps INT8 only if every reconstructed value is within 1% of its column’s training standard deviation and all codes fit. Constant training columns require exact reconstruction. Otherwise the whole table uses FP32. Set `data.edge_feature_dtype: float32` or `data.node_feature_dtype: float32` for features whose task-specific precision matters. IDs, timestamps, labels and model precision follow their own types.

The Python loader exposes the storage tensors as `ds.edge_feat` and `ds.node_feat`. Batches provide decoded values. For a standalone model that takes a full table, use `ds.decoded_edge_features()` or `ds.decoded_node_features()`.

The default `data.edge_feature_device: auto` places the table after allocating model weights, sampling state, topology and index metadata. It reserves headroom for the optimizer, decoded batches and activations. You can set `data.training_reserve_gib` to a specific GiB budget or force placement with `cpu` or `device`. The estimate depends on batch size, model width, depth and K. The index and model must fit on the GPU, and building the index requires host RAM. Chronological unlabeled histories support automatic placement, including DyGLib splits with held-out inductive events.

For a host table, `data.host_feature_transfer: auto` samples three training positions with a separate generator. Eligible one-hop random-negative queries use valid, distinct event rows when the sample predicts at least 25% and 1 MiB per batch in savings. The GPU restores the original row order and padding. Use `dense` or `unique` to override.

With unique transfers, `data.host_feature_cache_mib: auto` can keep a rolling window of event features on the GPU. It budgets up to 1 GiB, a quarter of the table, and the free memory above the training reserve, whichever is smallest. For eligible single-GPU jobs with at least 96 training batches, it compares complete training steps with and without the cache after prefetch calibration. The cache must win both pairs of timed windows and reduce average step time by more than 5%. The engine releases the cache when it loses. Long epochs get up to three trials as event locality changes. Set a positive MiB budget to request the cache directly or `0` to disable it. A positive budget selects unique transfers when the transfer mode is automatic. Validation shares the cache. Direct Python users can set `host_feature_cache_bytes` in `IndexedHistory.from_dataset` with `host_feature_transfer="unique"`.

With single-GPU indexed histories and host edge features, `training.async_pipeline: auto` (the default) compares synchronous preparation and one-batch prefetch during training. It measures wall time per full batch including the parameter update. The first decision takes 40 full batches, which can span epochs. Every batch trains once in its original order. After choosing, the engine periodically compares both modes again and checks sooner if steps slow down. Each decision prints both timings. Set `training.result_dir` to save the last decision and timing counters in `result.json`. Pin a mode with `training.async_pipeline: true` or `false`. GPU-resident features and distributed training skip this calibration.

CUDA DyGMamba batches endpoints by default. Compatible resident FP32 configurations enable CUDA Graph replay and skip fully empty histories when the model supports it. Explicit `model.batch_endpoints`, `training.replay_batches` and `training.skip_empty_histories` take precedence. For selected or declared encoded columns, CUDA DyGMamba and GraphMixer carry physical feature widths through the input projection while preserving logical checkpoint shapes. Use `data.compact_edge_features: false` to carry the full width.

With host features and sufficient GPU headroom, compatible FP32 configurations replay the model, backward pass, gradient clipping and Adam on prepared batches. Neighbor sampling and feature reads stay online and can overlap with training. Partial batches and batches with a changed input shape take the eager path. Eager host training also accumulates loss on the GPU until the epoch ends. Set `training.replay_batches: false` to run eager with the same data pipeline.

Training defaults to FP32. Set `training.amp_dtype: bf16` or `fp16` to enable autocast for training and evaluation with FP32 parameters. The legacy `training.use_amp: true` selects FP16 unless a dtype is also specified. Remove an explicit `use_amp: false` when selecting a dtype. Run logs show the resolved table location, transfer mode for host tables, replay and precision. [RTX 4080 timings and validation](performance_report.md)

The Mamba example queries 128 previous events per endpoint. Set `model.K=256` on the training command line to use 256. It uses the log word count of a historical comment and two UTC time-of-day features. The preparation command creates a new file; use separate output directories for different projections. On scnu use the physical RTX 4080 and the Mamba launcher described in AGENTS.md.

```bash
python benchmarks/speed/prepare_comment.py "$RAW/tgbl-comment_edgelist.csv" "$DATA_ROOT/tgbl-comment/events_edgelist.csv"
scripts/run_mamba.sh -m tgengine train configs/dygmamba/tgbl-comment.yaml data.root="$DATA_ROOT"
```

This configuration evaluates AP with random negatives. The official tgbl-comment benchmark uses fixed negatives and MRR. Memory and throughput measurements are reported in [the performance report](performance_report.md).

## Train with time windows

Apply one-hop window sampling to a sequence model, or request exact statistics as inputs to the feature MLP. These examples assume timestamps in seconds.

```bash
tgengine train dygformer/reddit training.device=cuda sampling.window=86400 sampling.strategy=uniform
tgengine train feature_mlp/reddit training.device=cuda 'model.time_windows=[3600,86400,604800]'
tgengine train feature_mlp/reddit training.device=cuda negative_sampling.name=historical negative_sampling.num_negatives=8
```

Use `sampling.strategy=recent` to take the most recent K within the window. `model.time_windows` counts every eligible incidence. Historical negatives sample destinations with replacement from the per-source reservoir of ingested batches and draw uniformly over nodes for an empty reservoir. The training loss uses all requested negatives. AP evaluation draws one negative per positive. The reservoir starts fresh on the next training pass. It uses approximately `num_nodes * (4 * pool_size + 8)` bytes on the selected device. Size the pool for the dataset's node ID range before enabling historical negatives on a large graph. A previously observed destination can also be the current positive destination. [Python APIs and output shapes](api_reference.md#time-window-queries)
