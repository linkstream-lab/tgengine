# GPU execution

A GPU training step samples temporal history, gathers feature rows, and runs the model and optimizer. The best place to tune depends on which part takes the most time or memory. Keep the model, splits, sampler, batch size, and precision fixed when comparing execution settings.

## Where the GPU kernels run

| Operation | Execution path |
| --- | --- |
| Temporal sampling and windows | TGEngine's C++/CUDA extension supports recent and two-hop sampling, neighbor counts, and indexed time-window aggregates. Dispatch depends on the graph, query, and extension availability. `TemporalGraph` uses native sampling only on the default CUDA stream, so preparation on a secondary stream can take a different path. |
| Indexed history and feature gathering | TGEngine's Triton kernels can find recent events and gather their features together when the feature table is on the GPU and the query is eligible. With host features, lookup and transfer are separate. Triton also handles eligible streaming history operations, while PyTorch implementations cover other cases. |
| Model inputs and negative sampling | DyGFormer and FreeDyG use shared pair-frequency code for their co-occurrence inputs. Eligible CUDA inputs use a Triton kernel. Historical negative sampling also has Triton paths for gathering negatives and updating its pool, with PyTorch paths for other inputs. |
| Model layers | PyTorch runs the projections, attention, and other standard layers. DyGMamba uses upstream `mamba-ssm` when available on CUDA and uses its GRU path otherwise. The optional `model.short_scan` path substitutes a TGEngine Triton forward scan for eligible FP32 training inputs with 32 tokens and hidden width 64. It uses the upstream CUDA backward and falls back to upstream Mamba for other shapes or precision modes. |

Backend selection is per operation. Triton can compile a new specialization on first use, and first use of the native extension may build it. Measure steady-state batches after warmup and include startup separately when it matters to the run. See [Architecture](architecture.md) for the data flow.

## Feature storage and transfers

`data.edge_feature_dtype` controls the stored edge table. Encoded INT8 rows use one byte per value and are decoded to FP32 using their scale when materialized. They can reduce table memory and transfer volume. Batch inputs still expand to FP32 during gathering, and the encoded values may differ from the original features. The loader checks range and reconstruction error for automatic encoding and falls back to FP32 when the checks fail. Use `float32` to retain FP32 source values. `training.amp_dtype` separately controls mixed precision for eligible model operations.

See [large graph storage](large_graphs.md) for memory estimates and what fits on the training device.

On supported models, `data.compact_edge_features` can also omit the trailing zero padding from gathered features. This reduces batch width without dropping selected feature columns. Feature quantization and compact width can be configured separately within the model and loader's supported settings.

For indexed history, `data.edge_feature_device: auto` uses available GPU memory and the training reserve to choose placement. `device` keeps the table with the graph. `cpu` keeps the feature table on the host while topology and temporal lookup stay on the configured training device. On CUDA, host placement makes room for model activations and optimizer state at the cost of copying selected rows for each batch. The regular host gather stages selected rows in pinned CPU memory for non-blocking copies.

- **Dense transfer** stages a row for every requested slot and masks padding after transfer. It skips deduplication and provides a baseline for requests with little overlap.
- **Unique transfer** deduplicates row IDs, excludes padding, and reconstructs the batch on the GPU. It can reduce transfer volume when many slots reuse the same rows. Sorting and indexing the requested rows add work even when few rows repeat.
- **Host feature cache** uses GPU memory to hold rows for unique transfer. A cache hit avoids fetching the row again from the host. Refills and cache lookup add work, and the allocation competes with the model for GPU memory. A cache budget of zero disables it. Eligible automatic cache trials compare complete batch times with and without the cache.

## Prefetch and replay

`training.async_pipeline: auto` compares synchronous preparation with one-batch-ahead CUDA prefetch for eligible host-backed indexed training. An explicit boolean selects the scheduling mode. Prefetch uses a worker and a secondary CUDA stream, which can overlap preparation with GPU work already submitted by the training step. The training stream waits for the prepared batch before consuming it. Transfers, stream waits, and dependencies on negative-sampler state can limit the overlap.

`training.replay_batches` allows CUDA Graph replay for models that advertise support. Replay requires CUDA and a compatible training loop. Two-hop sampling, AMP, model compilation, learning-rate warmup, distributed training, and separate task heads disable it.

- **Device-resident topology replay** can capture preparation and optimization together on a compatible graph without a streaming overflow buffer. It requires synchronous preparation. Negatives are sampled outside capture.
- **Host-backed prepared-batch replay** keeps lookup and transfers outside capture, so it can be used with prefetch. It requires frozen indexed history and captures only the optimization step for full batches with matching tensor shapes, dtypes, and strides. Incompatible batches run normally. Execution hooks disable this route.

Replay can reduce CPU launch overhead for repeated shapes, while capture and static buffers add startup work and consume GPU memory. `training.skip_empty_histories` is a separate optimization for eligible DyGMamba device-resident replay with random negatives. It uses fixed-capacity routes for batches that have enough empty endpoint histories. Additional captured shapes also need their own workspace.

## Choose settings for a workload

1. Start with the shipped model configuration and check the reported edge table, placement, and replay settings. Keep the inputs and evaluation protocol fixed for subsequent runs.
2. If the edge table crowds out training memory, compare host placement or INT8 storage. When changing storage precision, compare the resulting evaluation metrics as well as memory.
3. If host preparation stalls training, compare dense and unique transfers on representative batches. Check the prefetch or cache decision and compare complete step time, including transfers and synchronization.
4. If repeated CPU launches dominate GPU idle time, compare replay with eager execution using identical batches and precision. Include capture cost when the training run is short and check peak memory in both runs.

See [Train and evaluate](training.md) for configuration and [Performance](performance.md) for measured workloads.
