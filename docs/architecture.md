# TGEngine architecture

TGEngine separates temporal graph queries from model computation. The graph answers which interactions precede a query. The pipeline gathers the data a model requests, and the engine controls training, model state updates, and evaluation.

## From events to predictions

The YAML runner loads event data and chronological splits, builds a registered model, chooses the history storage and negative sampler, and passes them to `Engine`. The Python API also accepts a custom model directly.

| Stage | What it supplies |
|---|---|
| Dataset and batching | A `RawBatch` with source IDs, destination IDs, query timestamps, and any available event payloads or labels. |
| Negative sampling | Candidate destinations for link prediction, using the configured training sampler or the candidates required by the evaluation protocol. |
| `DataPipeline` | A `PreparedBatch` with the requested endpoint histories, co-occurrence counts, or time-window statistics. Negative endpoint histories use the same query timestamps as their corresponding positive events. |
| Model and optional task heads | Scores and a training loss, or embeddings for task heads. |
| `Engine` | Optimization followed by the model's event-state update. |

CUDA prefetch and batch replay can change how compatible batches are prepared and executed. The graph's history cutoff still applies to the resulting inputs.

## Temporal visibility

For a query at time `t`, an interaction is eligible for graph history exactly when its timestamp is strictly less than `t` and it belongs to the graph view being queried. Edges contribute to the histories of both endpoints. Recency sampling takes up to the latest `K` eligible entries. Use the mask in `NeighborData` to identify valid entries. A time window of width `w` restricts eligibility to `[t - w, t)`. Second-hop queries use the timestamp of the corresponding first-hop interaction as their cutoff.

Suppose the graph view contains these events and `K` is at least three.

| Event | Time | Edge feature |
|---|---:|---|
| A → B | 8 | `f_AB` |
| A → C | 10 | `f_AC` |
| A → D | 10 | `f_AD` |
| A → E | 12 | `f_AE` |

When scoring A → D at time 10, A's history contains B at time 8 with `f_AB`. A → C is excluded even if it precedes A → D in the input or was processed in an earlier batch. When scoring A → E at time 12, B, C, and D are all eligible, with their own features. These results hold when all four events sit in the same preloaded training batch. Graph visibility is determined per query, while model memory is updated per batch.

## Indexed and streaming history

Both storage paths group endpoint incidences by node and use timestamps to look up history. In ordinary training the engine uses a frozen graph over the training split. Evaluation uses a separate graph that includes all splits and any supplied inductive edges, with the same strict cutoff. This allows a test event to query earlier validation or test interactions without exposing equal-time or later ones through graph history.

| Storage | How it works |
|---|---|
| `TemporalGraph` | The standard path builds a compressed sparse row (CSR) adjacency with neighbor IDs, timestamps, and edge features in adjacency order. For streaming use, `advance()` can also append new interactions after the CSR is frozen. Each node has a bounded overflow buffer, and lookups can read both the CSR and the buffer. |
| `IndexedHistory` | Each adjacency entry stores the row of an interaction in a shared event table. The two endpoint incidences refer to the same feature row. Training and evaluation use their own index views over the table. The index is immutable and supports time-window queries. Edge features can stay on the host while topology is on the accelerator. |

An event row refers to the same interaction across source, destination, timestamp, and feature columns. Dataset loading applies the event ordering and split selection to feature rows as well as endpoints and timestamps. When the graph then orders incidences by node and time, the standard path gathers each feature with its event row. The indexed path keeps that row reference and materializes the feature when queried. Equal timestamps and repeated endpoint pairs can therefore carry distinct features.

## Model state and evaluation

During training, the engine scores and optimizes a batch before calling `evolve(src, dst, time, edge_feat)` with the observed events. It calls `reset_epoch_state()` before replaying the training stream each epoch. The strict timestamp cutoff governs the graph inputs. A stateful model can still read memory from earlier batches, including an event at the same timestamp if that event fell in an earlier batch. A model that needs strict timestamp isolation for its own memory must enforce it in its state design.

The built-in evaluation protocols score against the evaluation graph without calling `evolve()` on held-out batches. The engine calls `freeze()` and `thaw()` around evaluation to preserve model state. For a stateful model such as TGN, held-out interactions can thus appear in later queries through graph history, while model memory comes from training. The engine evaluates test metrics when an epoch meets its best-validation criterion.

## Custom model boundaries

- Declare graph inputs in `GatherSpec` and read them from `PreparedBatch`. Keep graph access in the pipeline and event-driven memory updates in `evolve()`. The engine passes the current interaction’s edge payload to `evolve()`. The features can serve as historical inputs in later queries.
- Implement `forward()` returning `ModelOutput`, or implement `encode()` to provide embeddings to the base link predictor or task heads. Treat padded history slots according to `NeighborData.mask`. When one event has multiple negative destinations, the pipeline flattens their histories across the batch and candidate dimensions.
- Choose an evaluation protocol that matches the model's scoring contract. Ranking can score expanded pairs through `forward()`. Models with independently encoded endpoints can opt in to the node-encoding and pair-scoring hooks.
- Submit chronological batches to the Python `Engine` when model state depends on event order. Graph indexing sorts history for lookups, while the engine invokes state hooks in batch processing order.

[Custom model guide](adding_models.md) · [Python API](api_reference.md) · [Training and evaluation](training.md)


## Where to find the code

| Path | Responsibility |
|---|---|
| `tgengine/core/storage/` | Frozen indexed history, streaming graph and overflow storage, edge encoding, row materialization and the host feature cache |
| `tgengine/core/dataset.py` | Input formats, chronology, feature alignment and dataset splits |
| `tgengine/core/kernels.py`, `tgengine/core/csrc/` | GPU operator dispatch and native CUDA sources |
| `tgengine/pipeline/` | Negative sampling, neighbor queries and construction of model inputs |
| `tgengine/engine/` | Training, evaluation, feature placement policy and CUDA Graph replay |

Use `from tgengine import IndexedHistory, TemporalGraph` in application code. See [large graph storage](large_graphs.md) for placement and [storage design](storage_design.md) for the proposed backend.
