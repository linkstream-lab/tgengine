"""Count valid temporal history slots for the indexed TGB random-negative workload on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

from tgengine.core.dataset import load_dataset


def count_histories(src, dst, times, num_nodes, max_k, chunk_size=250_000):
    degree = np.zeros(num_nodes, dtype=np.int64)
    in_pool = np.zeros(num_nodes, dtype=np.bool_)
    in_pool[dst] = True
    positives = np.zeros((2, max_k + 1), dtype=np.int64)
    negative_tail = np.zeros(max_k + 2, dtype=np.int64)
    negative_tail[0] = len(src) * in_pool.sum()
    start = 0
    while start < len(times):
        last = min(start + chunk_size, len(times)) - 1
        end = int(np.searchsorted(times, times[last], side="right"))
        nodes = np.column_stack((src[start:end], dst[start:end])).ravel()
        order = nodes.argsort(kind="stable")
        nodes = nodes[order]
        query_times = times[start:end]
        event_ends = np.searchsorted(query_times, query_times, side="right")[order // 2] + start
        positions = np.arange(len(order))
        new_node = np.r_[True, nodes[1:] != nodes[:-1]]
        node_starts = np.maximum.accumulate(np.where(new_node, positions, 0))
        previous = degree[nodes] + positions - node_starts
        # Equal-time incidences share their first position's strictly earlier degree.
        new_time = new_node | np.r_[True, event_ends[1:] != event_ends[:-1]]
        first_at_time = np.maximum.accumulate(np.where(new_time, positions, 0))
        visible = np.minimum(previous[first_at_time], max_k)
        for role in (0, 1):
            positives[role] += np.bincount(visible[order % 2 == role], minlength=max_k + 1)
        # Crossing threshold h adds this destination to every later negative query's tail P(H >= h).
        crossed = in_pool[nodes] & (previous < max_k)
        np.add.at(negative_tail, previous[crossed] + 1, len(times) - event_ends[crossed])
        final = np.r_[new_node[1:], True]
        degree[nodes[final]] = np.minimum(previous[final] + 1, max_k)
        start = end
    negative = negative_tail[:-1] - negative_tail[1:]
    return positives, negative, in_pool.sum()


def summarize(counts, k):
    bins = counts[:k + 1].copy()
    bins[k] = counts[k:].sum()
    total = int(bins.sum())
    mean = float(np.average(np.arange(k + 1), weights=bins))
    quantiles = np.searchsorted(bins.cumsum(), np.ceil(total * np.array([0.5, 0.9, 0.99])))
    return dict(mean=mean, utilization=mean / k, p50=int(quantiles[0]), p90=int(quantiles[1]),
                p99=int(quantiles[2]), empty_fraction=int(bins[0]) / total,
                full_fraction=int(bins[-1]) / total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--dataset', default='tgbl-comment')
    parser.add_argument('--lengths', nargs='+', type=int, default=[128, 256])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.lengths) < 1 or not args.dataset.startswith('tgbl-'):
        parser.error('Expected positive lengths and a chronological tgbl-* dataset')
    ds = load_dataset(args.dataset, args.data_root, load_features=False, load_eval_negatives=False)
    src, dst, times = (col[:ds.train_end].numpy() for col in (ds.src, ds.dst, ds.time))
    if not len(times) or np.any(times[1:] < times[:-1]):
        raise ValueError('Expected nonempty chronological training events')
    positives, negatives, pool_size = count_histories(src, dst, times, ds.num_nodes, max(args.lengths))
    assert all(int(row.sum()) == ds.train_end for row in positives)
    assert int(negatives.sum()) == ds.train_end * pool_size and np.all(negatives >= 0)
    roles = dict(src=positives[0], dst=positives[1], neg=negatives)
    statistics = {}
    for k in args.lengths:
        measures = {role: summarize(counts, k) for role, counts in roles.items()}
        utilization = sum(m['utilization'] for m in measures.values()) / len(measures)
        statistics[k] = dict(roles=measures, combined_utilization=utilization)
    report = dict(dataset=args.dataset, all_events=ds.num_edges, train_events=ds.train_end,
                  valid_negative_destinations=int(pool_size), max_history=max(args.lengths),
                  negative_weighting='All training queries crossed with all distinct training destinations, uniformly.',
                  statistics=statistics, capped_histograms={r: c.tolist() for r, c in roles.items()})
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
