# LinkStream Index design

LinkStream Index is TGEngine's persistent index for continuous-time graphs. The current backend targets exact temporal queries during single-GPU training when topology and features exceed the memory left after reserving model state. For the shipping implementation and configuration, see [storage for large temporal graphs](large_graphs.md).

## Starting point

The current backend keeps event identity and feature rows separate from each node's time-ordered adjacency. That split gives the new backend a natural boundary. Keep a single event table with an append-stable event row for each interaction. Preserve full timestamp precision, endpoint orientation, duplicate events and the visibility rules of each split.

At one billion events, two 4-byte endpoint IDs, a 4-byte time field and two 4-byte adjacency references already total about 18.6 GiB, before offsets and scratch space. The example assumes that these widths can represent the input exactly. A 128-column INT8 table adds about 119 GiB. The problem includes topology residency and index construction as well as feature fetches.

## Keep the graph on disk in queryable form

1. **Build a persistent index.** Store arrays for event columns, adjacency references, and split views. Use a block directory of timestamp maxima for complete blocks within each node range. Binary search on those maxima narrows a causal query to boundary blocks, then search exact timestamps there. Physical blocks can contain small ranges from several nodes. The query only compares directory entries for whole blocks belonging to its node. The index preserves its build-time ordering for simultaneous events.
2. **Keep topology on the host.** Resolve causal ranges against the mapped adjacency, then materialize just the selected event rows. The resident `IndexedHistory` backend remains available for inputs that fit. Feature transfers deduplicate rows when configured and bound pinned staging for wide batches.
3. **Map the same files on NVMe.** The runtime uses the operating system page cache and sorted row gathering. Cold and warm cache measurements are separate. Streaming append and lossless compression are follow-up designs after the frozen backend has been measured.

The index is reusable across epochs and sampling settings. Its size depends on the event data and index layout. Each iteration still takes its samples online.

The opt-in paged format stores each adjacency incidence as a timestamp, event ID, and neighbor ID in a 4 KiB page. Small adjacency ranges can share a page. The compact page directory narrows searches before the sampler touches exact timestamps. Pages replace the flat adjacency ID array in this format. If event rows already follow chronological order, scans reuse those columns directly. Otherwise the writer creates a separate ordered stream of topology columns and original event IDs. The builder still uses in-memory sorting.

## Graph analytics access patterns

Both layouts support exact window incidence counts, latest interaction age, pair interaction counts, and bounded one- and two-hop sampling. The host implementation of pair counts scans the widest requested window for each query. LinkStream Index also provides chronological event scans, exact backward two-hop walks, and static snapshot projections.

| Workload | Access pattern for a paged format |
|---|---|
| Time-window features | Use per-node time bounds. Compute interaction counts from the two boundary positions. Scan selected columns for statistics such as unique neighbors or feature sums, and maintain rolling state for repeated windows when it is cheaper. |
| Exact time-respecting hops and reachability | Read the eligible adjacency range for each frontier state and propagate its time bound. Group reads by page and retain the states required by the path definition. Bound sampled fanout only for explicitly sampled queries. A chronological event scan is also a baseline for algorithms such as earliest arrival. [Temporal path algorithms](https://www.cse.cuhk.edu.hk/~jcheng/papers/tmpPath_vldb14.pdf) |
| Snapshot BFS, centrality, clustering coefficient, and PageRank | Project the requested time slice onto a compact adjacency representation. Build a CSR view once when the graph fits, and reuse it across traversals and PageRank iterations. Compare a blockwise snapshot scan when it exceeds host memory. |
| Temporal triangle motifs and clustering | Use ordered edge lists within each time window. Algorithms can use a static projection to find candidate triples, then count instances using the original edge order and times. High-degree nodes and repeated pair events can still dominate the work. [Motifs in Temporal Networks](https://arxiv.org/abs/1612.09259) |
| Streaming centralities such as the 2016 Temporal PageRank | Read source, destination, and timestamp in event order and maintain the algorithm's per-node state. The scan can skip adjacency and edge features. Use a stable time-ordered view where stored row order differs from chronological order. [Temporal PageRank](https://users.ics.aalto.fi/gionis/temporal-pagerank.pdf) |

Build snapshot views on demand and reuse them for the same graph version, visibility and time window. The current snapshot projection preserves direction and self-loops and sums repeated edges as interaction counts. The flat layout remains available for direct comparisons. The Python API exposes the three access paths, and the benchmark runs the two ranking algorithms. [Usage](large_graphs.md#try-paged-adjacency)

Check output equivalence before timing. Include equal timestamps, repeated edges, directed edges, self-loops, and split boundaries. A temporal path specification must define its time order and whether equal timestamps can be traversed. Features used during training must observe the training query's cutoff and split visibility.

On the same machine and with matching host and GPU memory budgets, compare window queries and exact temporal hops with the existing temporal adjacency. Compare Temporal PageRank with a chronological edge scan, and snapshot PageRank with a conventional CSR view of the same graph. Match the algorithm semantics and convergence tolerance. Report cold and warm wall time, physical read bytes, peak memory, and any view construction separately. Include construction in the one-off total and amortize it explicitly for repeated runs. Keep a new layout optional until it improves the targeted temporal workloads and preserves efficient scan and snapshot execution.

### Small analytics comparison

The first comparison used 32,768 tgbl-comment events on an RTX 4080 system with local NVMe. It checked 32 window queries at two widths, 2,244 exact two-hop walks from eight starting nodes, 30 iterations of static PageRank on CUDA, and Temporal PageRank on the host. Timings were collected after verifying window and walk results against event scans, static PageRank against a direct per-edge implementation, and Temporal PageRank against the same stable event sequence at two batch sizes.

Each layout ran once per workload with advisory page eviction and once immediately afterward. The paged snapshot used 1.82 MiB versus 1.07 MiB for flat. For window queries it read 1,096 KiB versus 736 KiB cold, and for exact two-hop it read 1,136 KiB versus 768 KiB. Warm static PageRank was 18.5 ms versus 18.0 ms including CSR preparation. Cold timings include index opening and showed large single-run variation. This comparison checks correctness and documents the observed I/O cost on a small workload. It leaves the flat build format as the default. [Raw measurements](https://github.com/linkstream-lab/tgengine/blob/main/benchmarks/results/linkstream-analytics-4080.json)

## Use query deadlines to place data

Cache decisions should favor objects that delay the next training step. For each batch, resolve the demanded topology blocks from its endpoint IDs, time cutoffs and query strategy. When sampling resolves event rows, expand that plan with their feature extents. Allow a bounded lookahead of ready batches. Estimates for future batches apply only to queries whose inputs are available before execution. In a two-hop query, the second-hop cutoff can depend on the first-hop result. Stateful negative sampling can depend on previous updates.

Use the GPU budget for topology and features together. Start with two controls on the same layout. One keeps topology and feature budgets fixed and uses demand fetch. The second adds bounded lookahead. For resolved event columns, the experimental policy estimates near-term benefit from recent extent requests. Admission considers transfer bytes relative to the entire extent size. Joint allocation protects recently used extents across both resource types and shares the byte cap. The same execution layer supports fixed cache budgets and demand fetch. The asynchronous pipeline prepares the next ready batch on a secondary stream.

The design claim to test is that **causal time bounds and short-horizon reuse can predict which exact blocks are on the training critical path**, even when the next batches have concentrated accesses and the model configuration changes. LRU, hit-rate-based allocation and more aggressive prefetch are operating points to measure on the same storage backend.

## Compare against related systems

| System | Relevant result | Comparison for TGEngine |
|---|---|---|
| [TGL](https://arxiv.org/abs/2203.14883) | Temporal CSR and parallel sampling support billion-edge offline training. | Compare causal queries and throughput against a conventional resident or host-backed temporal CSR. |
| [GNNFlow](https://arxiv.org/abs/2311.17410) | Time-indexed mutable blocks, hybrid GPU/CPU placement, and a dynamic feature cache support continuous learning. | Closest temporal baseline for block storage and placement. Match chronological queries, hardware and model where supported. |
| [Ginex](https://arxiv.org/abs/2208.09151) and [DiskGNN](https://arxiv.org/abs/2405.05231) | Sampling ahead reveals which feature rows to cache or pack on SSD. | Compare transfer and storage amplification with bounded online planning. Report any differences in what can be sampled ahead. |
| [GARDEN](https://arxiv.org/abs/2611.11043) | An adjacency and feature cache share a fixed GPU budget, with profiling and runtime adaptation for static-graph mini-batch sampling. | Compare joint allocation against simpler allocation policies when chronology and strict cutoffs constrain reordering. |

Temporal CSR, time blocks, multi-tier caching and a shared cache budget already have precedents. A meaningful improvement would be lower training wait or less storage traffic at the same GPU and host budgets, with identical temporal queries. Compare the placement policies on an identical index before attributing any gain to scheduling. A measured larger graph capacity is also valuable when the resident baseline cannot run.

## Verify feasibility and performance

- **Correctness.** Match the existing `IndexedHistory` for ordered neighbor IDs, event row IDs, masks, timestamps and features. Test equal timestamps at block boundaries, duplicate edges, missing histories, split views and second-hop cutoffs. For random sampling, preserve the sampling law and use stable per-query randomness if paired outputs must be identical. Reorder only reads, preserving the optimizer's batch order.
- **Memory and capacity.** Report bytes per event, peak RAM and GPU memory during index construction and training, scratch usage, staging bounds and maximum graph size that completes. Compare graph size, feature width and recent-history length independently.
- **Performance.** Time the same warmed training steps with and without the candidate placement policy. Report p50 and p95 step time, time waiting for prepared batches and bytes from each tier. Measure useful versus physical reads to expose amplification. Separately report index build time and cold first-epoch cost.
- **Decision.** Keep the shared cache opt-in until it reduces complete step time under a matching memory budget. Compare physical reads and cold-start cost when DRAM does not cover the graph and features.

The code for the current topology and feature paths lives in `tgengine/core/storage/`. Batch preparation and scheduling remain in the pipeline and engine. [Repository layout](architecture.md#where-to-find-the-code) · [Current measurements](performance.md)


## Single-GPU feasibility results

The full tgbl-comment snapshot contains 44,314,507 events and 2.28 GiB of array data including three FP32 edge columns. Building it from the prepared CSV took 107.4 seconds and reached about 6.44 GiB process RSS. This includes CSV parsing, sorting, adjacency construction and file output. The run used GraphMixer in FP32, batches of 200 positive events, one matched negative per event and an RTX 4080. Timed windows include neighbor preparation, model forward, backward and Adam. Three warm trials per mode each use 8 warmup and 24 timed steps. The table shows medians of the per-trial statistics.

| K | Topology and preparation | Step p50 | Step p95 | Peak PyTorch device allocation |
|---:|---|---:|---:|---:|
| 128 | Resident, prefetch | 11.62 ms | 13.80 ms | 1,873 MiB |
| 128 | Host, prefetch | 12.38 ms | 13.02 ms | 41 MiB |
| 128 | Host, prefetch with joint cache | 13.19 ms | 16.88 ms | 41 MiB |
| 256 | Resident, prefetch | 11.16 ms | 13.46 ms | 1,899 MiB |
| 256 | Host, prefetch | 15.11 ms | 18.60 ms | 62 MiB |
| 256 | Host, prefetch with joint cache | 18.21 ms | 21.26 ms | 63 MiB |

Host topology reduced allocated GPU memory by about 97% at K=256 and incurred about 35% more step time than prefetch with resident topology. This narrow-feature graph and small model make topology the dominant part of baseline allocation. Other processes can occupy GPU memory and the table reports allocator peaks for the benchmark process. Both cache policies found too little reuse to improve this workload.

With an explicit **768 MiB PyTorch allocator cap**, resident topology failed during setup, while the host-backed path completed the 24 measured steps at **14.68 ms p50**. With cold-page eviction requested and the same cap, a separate prefetch window read about **1,078 MiB** from NVMe for about **76 MiB** of resolved topology and feature output. That ratio includes index probes and filesystem read-ahead. Cold-cache hints are advisory. These are training windows, not runs to convergence.

Two additional cold trials compared normal read-ahead with random-access mapping advice in alternating order. Random advice reduced physical training-window reads from **1,197–1,198 MiB** to **840 MiB**. Step p50 increased from **43–45 ms** to **104–108 ms**, and p95 increased from **124–150 ms** to **592–698 ms**. Keep normal read-ahead as the default on this workload. Consider both tail latency and physical bytes when comparing policies. [Per-trial NVMe read advice results](https://github.com/linkstream-lab/tgengine/blob/main/benchmarks/results/storage-nvme-read-advice-4080.json)

[Warm paired runs](https://github.com/linkstream-lab/tgengine/blob/main/benchmarks/results/storage-full-warm-4080.json) · [Capacity check](https://github.com/linkstream-lab/tgengine/blob/main/benchmarks/results/storage-full-capacity-4080.json) · [Cold storage check](https://github.com/linkstream-lab/tgengine/blob/main/benchmarks/results/storage-full-cold-4080.json)

A matching snapshot can be reused for the warm comparison.

```bash
python -m benchmarks.speed.bench_storage_backends --index indexes/tgbl-comment \
  --output storage-warm.json --history 128 256 --warmup 8 --steps 24 --reps 3 \
  --modes resident resident-prefetch unblocked prefetch fixed joint --gpu-budget-mib 2304
```
