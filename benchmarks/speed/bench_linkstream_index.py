"""Small, paired LinkStream Index checks on an RTX 4080."""

import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tgengine import LinkStreamIndex, TemporalDataset
from tgengine.core.storage.host_history import HostIndexedHistory
from tgengine.core.storage.persistent_index import write_index


def interaction_subset(source, count):
    rows = LinkStreamIndex(source, features=False, negatives=False).layout[0]
    src, dst, time = (column[:count].clone() for column in rows[:3])
    order = torch.argsort(time, stable=True)
    nodes, endpoints = torch.unique(torch.cat((src[order], dst[order])), return_inverse=True)
    count = len(order)
    return TemporalDataset(endpoints[:count], endpoints[count:], time[order], None, None,
                           len(nodes), count, count * 8 // 10, count * 9 // 10)


def window_features(index, nodes, partners, cutoff, widths):
    graph = HostIndexedHistory.from_dataset(index.dataset, 32, 0, "cuda", stored_index=index.layout,
                                            block_times=index.block_times, adjacency_pages=index.adjacency_pages)[1]
    times = torch.full(nodes.shape, cutoff, device="cuda", dtype=torch.float64)
    return graph.window_aggregates(nodes, times, widths, partners=partners)


def static_pagerank(index, cutoff, iterations=30):
    start = perf_counter()
    csr = index.snapshot_csr(stop=cutoff)
    transpose = csr.to_sparse_coo().transpose(0, 1).coalesce().to_sparse_csr().to("cuda")
    degree = torch.sparse.sum(csr.to_sparse_coo(), dim=1).to_dense().to("cuda")
    torch.cuda.synchronize()
    view_ms = (perf_counter() - start) * 1000
    n = csr.size(0)
    rank = torch.full((n,), 1.0 / n, device="cuda", dtype=torch.float64)
    dangling = degree == 0
    denominator = degree.clamp_min(1)
    for _ in range(iterations):
        walk = torch.mv(transpose, rank / denominator)
        rank = (0.15 + 0.85 * rank[dangling].sum()) / n + 0.85 * walk
    return rank, view_ms


def temporal_pagerank(batches, num_nodes, alpha=0.85, beta=0.7):
    rank = np.zeros(num_nodes, dtype=np.float64)
    active = np.zeros_like(rank)
    for batch in batches:
        for u, v in zip(batch.src, batch.dst, strict=True):
            rank[u] += 1 - alpha
            active[u] += 1 - alpha
            advance = alpha * active[u]
            rank[v] += advance
            active[v] += advance * (1 - beta)
            active[u] *= beta
    return rank / max(rank.sum(), 1e-30)


def two_hop_count(index, nodes, start, cutoff):
    return sum(len(seconds) for node in nodes for _, seconds in index.iter_two_hop(node, cutoff, start=start))


def check_results(data, indexes, nodes, partners, cutoff, widths):
    src, dst, time = (column.numpy() for column in (data.src, data.dst, data.time))
    nodes_cpu, partners_cpu = nodes.cpu().tolist(), partners.cpu().tolist()
    endpoints, other, times = np.r_[src, dst], np.r_[dst, src], np.tile(time, 2)
    src_before, dst_before = src[time < cutoff], dst[time < cutoff]
    n = data.num_nodes
    degree = np.bincount(src_before, minlength=n)
    expected_rank = np.full(n, 1 / n)
    for _ in range(30):
        weights = expected_rank[src_before] / degree[src_before]
        expected_rank = (0.15 + 0.85 * expected_rank[degree == 0].sum()) / n + 0.85 * np.bincount(
            dst_before, weights=weights, minlength=n)

    start = cutoff - max(widths)
    relevant = (time >= start) & (time < cutoff)

    def eligible(node, upper):
        return np.flatnonzero(relevant & (time < upper) & ((src == node) | (dst == node)))

    expected_walks = []
    for node in nodes_cpu[:8]:
        walks = {}
        for row in eligible(node, cutoff):
            neighbor = dst[row] if src[row] == node else src[row]
            seconds = eligible(neighbor, time[row])
            if len(seconds):
                walks[row] = seconds.tolist()
        expected_walks.append(walks)

    for index in indexes:
        stats = window_features(index, nodes, partners, cutoff, widths)
        for i, (node, partner) in enumerate(zip(nodes_cpu, partners_cpu, strict=True)):
            for j, width in enumerate(widths):
                valid = (endpoints == node) & (times < cutoff) & (times >= cutoff - width)
                age = cutoff - times[valid].max() if valid.any() else 0.
                assert stats.counts[i, j].item() == valid.sum()
                assert stats.latest_age[i, j].item() == age
                assert stats.partner_counts[i, j].item() == (valid & (other == partner)).sum()
        for node, walks in zip(nodes_cpu[:8], expected_walks, strict=True):
            actual = {row: sorted(seconds.tolist()) for row, seconds in index.iter_two_hop(node, cutoff, start=start)}
            assert actual == walks
        actual, _ = static_pagerank(index, cutoff)
        np.testing.assert_allclose(actual.cpu().numpy(), expected_rank, rtol=1e-12, atol=1e-14)
        batches = list(index.iter_events(stop=cutoff, batch_size=4096))
        for column, raw in zip((np.concatenate([batch[k] for batch in batches]) for k in range(4)),
                               (np.flatnonzero(time < cutoff), src_before, dst_before, time[time < cutoff]), strict=True):
            np.testing.assert_array_equal(column, raw)
        direct = index.iter_events(stop=cutoff, batch_size=173)
        np.testing.assert_allclose(temporal_pagerank(batches, n), temporal_pagerank(direct, n), rtol=0, atol=0)
    tiny = type("Edges", (), {"src": (0, 1), "dst": (1, 2)})()
    expected = np.array([0.15, 0.2775, 0.16_001_25])
    np.testing.assert_allclose(temporal_pagerank([tiny], 3), expected / expected.sum())


def read_counter(path, key):
    with open(path) as handle:
        for line in handle:
            name, _, value = line.partition(":")
            if name == key:
                return int(value.split()[0])
    raise RuntimeError(f"Missing Linux counter {key}")


def collect(path, workload, *, cold):
    gc.collect()
    if cold:
        for file in path.iterdir():
            with file.open("rb") as handle:
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    Path("/proc/self/clear_refs").write_text("5\n")
    resident = read_counter("/proc/self/status", "VmRSS")
    device = torch.cuda.memory_allocated()
    before = read_counter("/proc/self/io", "read_bytes")
    start = perf_counter()
    index = LinkStreamIndex(path, features=False, negatives=False)
    opened = perf_counter()
    view_ms = workload(index)
    torch.cuda.synchronize()
    end = perf_counter()
    return {
        "wall_ms": (end - start) * 1000, "open_ms": (opened - start) * 1000,
        "physical_read_bytes": read_counter("/proc/self/io", "read_bytes") - before,
        "rss_start_kib": resident, "rss_peak_kib": read_counter("/proc/self/status", "VmHWM"),
        "gpu_start_bytes": device, "gpu_peak_bytes": torch.cuda.max_memory_allocated(), "csr_view_ms": view_ms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--events", type=int, default=32768)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.cuda.get_device_name(0)
    data = interaction_subset(args.source, args.events)
    paths = {layout: args.workdir / layout for layout in ("flat", "paged")}
    for layout, path in paths.items():
        write_index(path, data, 32, index_layout=layout)
        for file in path.iterdir():
            with file.open("rb") as handle:
                os.fsync(handle.fileno())
    cutoff = data.time[-1].item() + 1
    width = cutoff - data.time[-2048].item()
    widths = (width / 2, width)
    recent = data.time >= cutoff - width
    active = torch.bincount(torch.cat((data.src[recent], data.dst[recent])), minlength=data.num_nodes)
    nodes = active.topk(32).indices.to("cuda")
    partners = nodes.roll(1)
    starts = nodes[:8].cpu().tolist()
    check_results(data, [LinkStreamIndex(p, features=False) for p in paths.values()], nodes, partners, cutoff, widths)
    print("Window features, exact walks, event stream and both rankings match", flush=True)

    def features(index):
        window_features(index, nodes, partners, cutoff, widths)

    def paths_query(index):
        two_hop_count(index, starts, cutoff - width, cutoff)

    def temporal(index):
        temporal_pagerank(index.iter_events(stop=cutoff, batch_size=4096), data.num_nodes)

    jobs = {"window_features": features, "exact_two_hop": paths_query,
            "pagerank": lambda index: static_pagerank(index, cutoff)[1], "temporal_pagerank": temporal}
    result = {"device": device, "events": data.num_edges, "nodes": data.num_nodes, "window_queries": 32,
              "two_hop_sources": 8, "window_widths": widths, "pagerank_iterations": 30,
              "exact_two_hop_walks": two_hop_count(LinkStreamIndex(paths["paged"], features=False),
                                                   starts, cutoff - width, cutoff),
              "snapshot_bytes": {layout: sum(f.stat().st_size for f in path.iterdir())
                                 for layout, path in paths.items()}, "runs": []}
    for name, job in jobs.items():
        for layout, path in paths.items():
            for cache in ("cold", "warm"):
                measurement = collect(path, job, cold=cache == "cold")
                result["runs"].append(dict(workload=name, layout=layout, cache=cache, **measurement))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
