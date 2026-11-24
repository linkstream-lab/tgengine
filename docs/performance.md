# Performance evidence

On one NVIDIA GeForce RTX 4080, batching historical reservoir updates increased **complete training-step throughput by 22%** for a feature-based link predictor on Reddit. On a two-layer DyGMamba trained against 44.3 million events, fusing window feature reads improved training-step throughput by **4.4% at K=128** and **0.4% at K=256**. Here K is the number of history slots requested per endpoint.

Choose the comparison that matches your workload. The tables use different baselines and timing boundaries. For fixed batch size, throughput speedup equals baseline time divided by candidate time.

## Complete training steps

These GPU A/B runs use PyTorch 2.9.1 with CUDA 12.8, FP32 model computation, 200 positive events per batch and four alternating trials. The table gives the median unprofiled milliseconds per batch. Timings include data preparation, forward pass, backward pass and Adam update.

| Dataset and model | Change under test | Before | After | Throughput |
|---|---|---:|---:|---:|
| Reddit, TemporalFeatureMLP, K=64 | Batched historical pool update | 3.285 ms | 2.694 ms | 1.22× |
| tgbl-comment, DyGMamba, K=128 | Fused window row materialization | 9.598 ms | 9.194 ms | 1.04× |
| tgbl-comment, DyGMamba, K=256 | Same window operation | 16.780 ms | 16.718 ms | 1.004× |

**Reddit.** The index covered 591,723 retained events. Each side sampled eight historical negatives per positive from a per-source pool of 512 slots. The benchmark seeded the pool from 16 preceding batches, warmed up for eight more and timed 24 batches. Only the pool update implementation changed.

**tgbl-comment.** The index covered 44,314,507 events. Both paths used the same three derived edge attributes (log word count and two time-of-day components), stored on the GPU as INT8 with scale 0.125. The model had two layers of width 64, a seven-day recent-history window and one fixed random negative per positive. Each trial had six warmup and 16 timed batches from the middle of training. The harness compares neighbor IDs, timestamps, masks and decoded features for all three endpoint groups. Both timed paths start each batch from copies of the same reference weights and optimizer state, prepared outside the timer. These are matched training steps on a full graph. Epoch totals include work outside this timing window. [Paired measurements](evidence/paired.csv)

![On tgbl-comment, fused row gathering speeds up by 3.41× and 2.29× at K=128 and 256. The corresponding training steps speed up by 1.04× and 1.004×.](evidence/window-speedup.png)

The gather measurements above start from sampled row IDs for 400 endpoints. The model step also samples and encodes a negative endpoint per positive, performs the scan, and propagates gradients. Both timings describe the same optimization at different boundaries. Subtracting them would not isolate model compute time.

## GPU operators

Both sides run on the GPU. The comparison column identifies which implementation or intermediate allocation changed. Each row measures the operation alone, with a batch of 200 positive events. The full-graph temporal sampler uses a one-day window.

| Workload | Comparison | Before → after, ms | Speedup |
|---|---|---:|---:|
| Full tgbl-comment, three exact windows | Triton aggregate → native CUDA aggregate with the same statistics | 0.119 → 0.107 | 1.11× |
| Full tgbl-comment, uniform window sampling, K=256 | GPU random keys and top-k → Floyd sampling without replacement | 0.508 → 0.076 | 6.67× |
| Reddit, historical pool update | Eager tensor operations → batched update with Triton kernels | 0.718 → 0.206 | 3.49× |
| Reddit, window materialization, K=256 | Separate gathers → fused gather of IDs, timestamps, mask and 172 FP32 features | 0.603 → 0.124 | 4.86× |
| Reddit, shared-neighbor membership, K=1024 | Broadcast comparison → row-wise sort and membership lookup | 2.646 → 0.077 | 34.40× |

The 34.40× result applies to explicit shared-neighbor counts. Each valid source-history slot contributes one if its ID occurs in the destination history. Avoiding the batch-by-K-by-K comparison saved a median **600.2 MiB** of peak PyTorch-allocated memory across paired trials. DyGFormer's internal co-occurrence encoding computes a different quantity. Uniform sampling has distributional parity and respects time boundaries and sampling without replacement. Individual randomized selections can differ. [Per-trial times and peak memory](evidence/paired.csv) · [GPU operator selection](gpu_execution.md)

## When host prefetch helps

A separate experiment kept the full tgbl-comment index on the GPU and a **5.28 GiB**, 128-dimensional INT8 feature table in host memory. These features were constructed from time and comment length. This workload has a much wider table than the three-feature experiment above. The two-layer FP32 DyGMamba used a width of 64, batch size 200, unique valid-row transfers and scale 1/127. Four trials each ran 12 warmup batches, a 64-batch decision window and 96 timed steady-state batches.

| K | Synchronous | Fixed prefetch | Adaptive | GPU active, synchronous → prefetch |
|---:|---:|---:|---:|---:|
| 128 | 12.44 ms | 14.84 ms | 12.84 ms | 46.4% → 52.7% |
| 256 | 20.70 ms | 18.52 ms | 18.64 ms | 78.2% → 86.4% |

The adaptive scheduler chose synchronous preparation at K=128 and prefetch at K=256 in all four trials. At K=128 prefetch raised device activity while reducing training throughput. At K=256 it raised throughput by about 12%. The activity column is the union of kernel, copy and memset intervals in a separate 16-step Nsight Systems capture. SM occupancy and achieved DRAM bandwidth cannot be inferred from these percentages. The timings measure training with the data already in host memory. [Unprofiled trials and validation AP](evidence/schedule.csv) · [Trace measurements](evidence/activity.csv)

## When the feature table fits on the GPU

Moving the 5.28 GiB INT8 table onto the GPU avoids per-batch host gathers and PCIe feature transfers. The model still decodes the selected rows and trains in FP32. A separate placement benchmark compared dense host reads against resident GPU gathers, using the faster host scheduling mode from its initial trials. It reset weights and random state for each run, alternated four trials, warmed up for 12 steps and timed the next 96. The one-time table upload is outside the timed window.

| K | Host mode | Host → resident, ms/step | Throughput gain | Peak allocated GPU memory, host → resident | Validation AP, both paths |
|---:|---|---:|---:|---:|---:|
| 128 | Synchronous | 13.10 → 11.01 | 18.9% | 2.58 → 7.86 GiB | 0.953990 |
| 256 | Prefetch | 19.37 → 18.51 | 4.7% | 3.32 → 8.61 GiB | 0.949328 |

Time is the median across trials. Memory is the highest PyTorch allocation in the timed windows. Validation AP covers the first eight validation batches with fixed negative sampling. At K=256 the host baseline already overlapped copies with training. The remaining 0.86 ms per step measures the combined effect of changing where features are gathered and how they are transferred. [Placement trials, peak allocation and reserved memory](evidence/placement.csv)

## Ten-epoch model training

On Wikipedia, both implementations used a corrected co-occurrence reference, FP32, seed 42, 81,029 training interactions per epoch and batch size 200. The candidate reused source endpoint projections and shared count computation. Validation ran after each epoch. The time column sums training only. AP is test average precision at the best validation epoch.

| Model | History | Ten epochs, reference → candidate | Test AP, reference → candidate |
|---|---|---:|---:|
| DyGFormer | K=63, patch size 2 | 138.60 → 136.25 s | 0.98155 → 0.98251 |
| FreeDyG | K=32 | 170.91 → 173.14 s | 0.99320 → 0.99318 |

DyGFormer reduced training time by 1.7%. FreeDyG took 1.3% longer. This is one seed per implementation, so the small AP differences do not establish a change in model quality. [Per-epoch times and AP](evidence/epochs.csv)

## Historical CPU-sampling baseline

An earlier benchmark ran the TGEngine DyGFormer model on the GPU on both sides. Its reference builds a DyGLib-style adjacency list locally, uses NumPy to sample histories on the CPU, then uploads batches. It does not run the upstream DyGLib trainer. The timed pass covers the first 70% of input events, after warmup and diagnostic steps, excluding data loading, index construction and evaluation.

| Dataset | K / patch size | CPU-sampled reference | TGEngine GPU path | Training-pass speedup |
|---|---:|---:|---:|---:|
| Wikipedia | 32 / 1 | 25.4 s | 17.3 s | 1.47× |
| Reddit | 64 / 2 | 134.8 s | 86.2 s | 1.56× |
| LastFM | 512 / 16 | 205.8 s | 153.2 s | 1.34× |

The historical record contains summary times only. The two runs initialize weights and draw negatives separately. Use these figures as an indication of the cost of CPU sampling in that harness. Use the paired records above for controlled comparisons.

## Reproduce the paired measurements

From the repository root, use a CUDA-enabled installation of TGEngine and a compatible Mamba CUDA installation for DyGMamba. The Reddit runs read the DyGLib-format dataset. The full-graph run reads the original comment event list with columns `ts`, `src`, `dst` and `num_words` and derives three features in dataset time units of days.

```bash
tgengine download reddit --dest datasets
python -m benchmarks.speed.bench_batch_operators --data-root datasets --output reddit-batch.json
python -m benchmarks.speed.bench_batch_operators --suite long --data-root datasets --output reddit-long.json
python -m benchmarks.speed.prepare_comment "$COMMENT_EDGELIST" datasets/tgbl-comment/events_edgelist.csv
python -m benchmarks.speed.bench_batch_operators --dataset tgbl-comment --data-root datasets --warmup 6 --steps 16 --output comment-batch.json
python -m benchmarks.speed.bench_temporal_ops --dataset tgbl-comment --data-root datasets --windows-only --widths 0.0416666666666667 1 7 --warmup 4 --steps 16 --output comment-windows.json
```

Set `COMMENT_EDGELIST` to the source CSV and use a fresh dataset directory for the projection. To reproduce the 128-dimensional scheduling and placement comparisons, build the wide feature table once on a volume with room for both the FP32 and INT8 arrays (about 26.4 GiB combined), the event arrays and the CSV.

```bash
python -m benchmarks.speed.bench_full_host_mamba datasets/comment-wide prepare --csv datasets/tgbl-comment/events_edgelist.csv
python -m benchmarks.speed.bench_prefetch_schedule datasets/comment-wide
python -m benchmarks.speed.bench_resident_mamba datasets/comment-wide --placement-comparison
```

To check the downloadable evidence against the repository's archived measurements, run `python benchmarks/export_docs_evidence.py --check`. [Dataset formats](user_data.md) · [GPU execution and workload selection](gpu_execution.md)
