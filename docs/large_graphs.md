# Storage for large temporal graphs

TGEngine's indexed history uses one event table and one adjacency reference for each endpoint incidence. Sampling reads the references first, then gathers the selected feature rows. On CUDA, the temporal index and event topology are placed on the training device. The edge feature table can stay in host memory.

## Choose placement

| What fits | Configuration |
|---|---|
| Topology, features, and training fit in GPU memory | Use the default `data.edge_feature_device=auto` or select `device` to require device placement. |
| Topology and training fit, with little room for features | Select `data.edge_feature_device=cpu` to force host-backed edge features. Keep `training.async_pipeline=auto` to compare synchronous preparation and prefetch on eligible runs. |
| Topology is a substantial part of peak GPU allocation | Budget topology separately. Host feature placement leaves the indexed topology on CUDA. TGEngine has no topology offload option in this version. |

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

Use compact nonnegative node IDs where practical. Keep original event timestamps and keep feature rows aligned with the event rows. If converting a dataset once for repeated training, preserve its distinct interactions at equal timestamps and its split and evaluation protocol. The current CLI reads supported edge lists and builds the temporal index during setup. [Input formats](user_data.md) · [Design for persistent indexes and topology placement](storage_design.md)
