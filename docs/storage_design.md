# Design for large temporal graph storage

The first target is exact continuous-time training on a single GPU when the topology and features exceed the memory left after reserving model state. This page describes a proposed storage backend and the comparisons needed to assess it. For the shipping implementation and configuration, see [storage for large temporal graphs](large_graphs.md).

## Starting point

The current backend keeps event identity and feature rows separate from each node's time-ordered adjacency. That split gives the new backend a natural boundary. Keep a single event table with an append-stable event row for each interaction. Preserve full timestamp precision, endpoint orientation, duplicate events and the visibility rules of each split.

At one billion events, two 4-byte endpoint IDs, a 4-byte time field and two 4-byte adjacency references already total about 18.6 GiB, before offsets and scratch space. The example assumes that these widths can represent the input exactly. A 128-column INT8 table adds about 119 GiB. The problem includes topology residency and index construction as well as feature fetches.

## Keep the graph on disk in queryable form

1. **Build a persistent index.** Store column data and adjacency references in immutable, independently readable segments. A directory maps each node to its ordered time blocks and records each block's time range, logical row range and physical extent. A recent query can skip blocks whose minimum time is at or above its cutoff, then inspect eligible blocks backward until it fills the window. Uniform window sampling first resolves the exact eligible ranges, including partial boundary blocks, then draws from their total eligible count. Pack short adjacency lists into shared extents. Split long lists so that a recent query can read the newest relevant blocks without touching the entire list. Keep the original event order and tie rule available across block boundaries.
2. **Start with host-backed topology.** Load compact directories, then compare bounded staging of selected blocks against a straightforward host-memory path. Keep the resident `IndexedHistory` backend for inputs that fit. Use optional lossless narrow block-local offsets where they fit and widen where needed. Measure physical bytes and decoding cost before adding timestamp compression.
3. **Extend the same representation to NVMe.** Coalesce nearby extent reads and cap pinned staging in bytes. Separate warm page-cache measurements from cold storage measurements. Before adding streaming ingestion, establish offline query parity on frozen inputs. A later implementation can seal append buffers as immutable blocks and publish new versions at an explicit visibility boundary.

The index is reusable across epochs and sampling settings. Its size depends on the event data and index layout. Each iteration still takes its samples online.

## Use query deadlines to place data

Cache decisions should favor objects that delay the next training step. For each batch, resolve the demanded topology blocks from its endpoint IDs, time cutoffs and query strategy. When sampling resolves event rows, expand that plan with their feature extents. Allow a bounded lookahead of ready batches. Estimates for future batches apply only to queries whose inputs are available before execution. In a two-hop query, the second-hop cutoff can depend on the first-hop result. Stateful negative sampling can depend on previous updates.

Use the GPU budget for topology and features together. Start with two controls on the same layout. One keeps topology and feature budgets fixed and uses demand fetch. The second adds bounded lookahead. The candidate changes placement using the batch in which a block is needed, the estimated stall avoided, and its bytes including refill or eviction cost. When the estimate is wrong, demand fetch supplies the exact rows. Split the work if necessary to respect pinned and device staging limits.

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
- **Decision.** First validate a persistent host-backed index with exact queries. Add joint placement only if traces show repeated demand and transfer-induced GPU waits. Add NVMe only when the graph and attributes exceed the practical host budget. These stages can be compared independently of the model architecture.

The code for the current topology and feature paths lives in `tgengine/core/storage/`. Batch preparation and scheduling remain in the pipeline and engine. [Repository layout](architecture.md#where-to-find-the-code) · [Current measurements](performance.md)
