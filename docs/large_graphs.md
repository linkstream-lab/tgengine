# Storage for large temporal graphs

TGEngine's indexed history uses one event table and one adjacency reference for each endpoint incidence. Sampling reads the references first, then gathers the selected feature rows. On CUDA, the temporal index and event topology are placed on the training device. The edge feature table can stay in host memory.

## Choose placement

| What fits | Configuration |
|---|---|
| Topology, features, and training fit in GPU memory | Use the default `data.edge_feature_device=auto` or select `device` to require device placement. |
| Topology and training fit, with little room for features | Select `data.edge_feature_device=cpu` to force host-backed edge features. Keep `training.async_pipeline=auto` to compare synchronous preparation and prefetch on eligible runs. |
| Topology is a substantial part of peak GPU allocation | Budget topology separately. Use `data.topology_device=cpu` to keep indexed adjacency and event columns on the host. Pair it with a persistent index when rebuilding or loading from CSV is expensive. |

Choose the number of edge feature columns the model actually uses before sizing the table. In `auto` mode, the loader can store INT8 when the source values pass its reconstruction checks. An explicit scale is part of the data's encoding. Set `data.edge_feature_dtype=float32` to retain FP32 features. Set model compute precision separately with `training.amp_dtype`. See the [first GPU run guide](getting_started.md#large-histories-int8-edge-features-and-bf16) for a YAML example.

For a compatible indexed workload, you can override host feature placement from the CLI.

```bash
tgengine train your-config.yaml data.edge_feature_device=cpu training.async_pipeline=auto
```

The run log reports the selected transfer and cache options. `dense` moves the requested slots in order. `unique` deduplicates feature rows and reconstructs the requested layout after transfer. Overlapping histories can favor `unique`. Short or highly dispersed histories may favor `dense`.

## Estimate memory before a run

For 100 million events, a 128-column INT8 edge table occupies approximately 11.9 GiB. With two 4-byte endpoint IDs, one 4-byte timestamp representation, and two 4-byte adjacency references per event, the event topology and references occupy approximately 1.86 GiB. These estimates cover the raw arrays only. Actual totals also include node offsets, split visibility, any separate train index, training state and temporary buffers. Wider fields increase the estimate. Parallel edges and repeated timestamps still represent separate events.

On the 44.3-million-event tgbl-comment benchmark, placing the 5.28 GiB INT8 table on the GPU increased training throughput by 18.9% at K=128 and 4.7% at K=256, compared with the fastest host mode for each history length in that experiment. A separate host-backed study found that fixed prefetch helped at K=256 and slowed the K=128 workload. Use complete warmed training steps to compare settings. [Workloads, per-trial measurements and peak memory](performance.md)

## Prepare input files

Use compact nonnegative node IDs where practical. Keep original event timestamps and keep feature rows aligned with the event rows. If converting a dataset once for repeated training, preserve its distinct interactions at equal timestamps and its split and evaluation protocol. The current CLI reads supported edge lists and builds the temporal index during setup. An explicit snapshot can be reused across runs. [Input formats](user_data.md) · [Design for persistent indexes and topology placement](storage_design.md)


## Reuse a persistent index

Build a LinkStream Index snapshot once with the same dataset, feature columns, encoding, and evaluation options used by the training preset. Choose a new output directory on the storage tier you want to measure.

```bash
tgengine build-index your-config.yaml indexes/my-graph
tgengine train your-config.yaml data.index_path=indexes/my-graph \
  data.topology_device=cpu data.edge_feature_device=cpu training.async_pipeline=auto
```

The index retains event rows, original timestamp precision, adjacency order, and the split views. A retry uses a new directory. The writer publishes a complete snapshot directory after construction succeeds. Change input data, feature selection, or the stored candidate protocol by building another index. The loader maps the arrays as copy-on-write files and can read them on demand from NVMe. Linux users can compare the default page-cache policy with `data.index_io_advice=random` to disable mapping read-ahead for event and adjacency arrays. The current builder uses in-memory sorting. Size host RAM for index construction separately from runtime.

For the existing feature queries, see [time-window queries](api_reference.md#time-window-queries). For exact traversals, PageRank, and clustering, see the [graph analytics design](storage_design.md#graph-analytics-access-patterns).

## Try paged adjacency

Build an opt-in paged snapshot with `tgengine build-index your-config.yaml indexes/my-graph-paged data.index_layout=paged`. Use the same training command with the new path and host topology to query the pages during training. The flat format remains the build default.

The same snapshot exposes chronological event batches, exact backward two-hop walks, and a directed CSR projection for static analytics.

```python
from tgengine import LinkStreamIndex

index = LinkStreamIndex("indexes/my-graph-paged", features=False, negatives=False)
for events in index.iter_events(training=True, start=0, stop=cutoff):
    consume_events(events.src, events.dst, events.time)

walks = index.iter_two_hop(node, cutoff, start=cutoff - window, training=True)
adjacency = index.snapshot_csr(training=True, start=0, stop=cutoff)
```

Event scans include the lower time bound and exclude the upper bound. Equal timestamps are scanned in original event-row order. A two-hop walk uses two incident events with strictly decreasing timestamps before the cutoff and counts each self-loop event once per hop. The static projection uses the original source-to-destination orientation and counts repeated directed edges as weights. Set `training=True` to restrict all three operations to training events.

To compare an optional shared GPU cache of resolved event topology and feature extents, set `data.storage_cache_mib=32` and choose `data.storage_cache_policy=fixed` or `joint`. Both require host topology and CUDA. The fixed policy splits the budget equally. The joint policy can move capacity across the two kinds of extent. The default budget is zero. Use `training.async_pipeline=true` for a fixed one-batch lookahead comparison. [Storage design](storage_design.md)
