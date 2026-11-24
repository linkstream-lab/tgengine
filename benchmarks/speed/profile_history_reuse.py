"""Measure input overlap for online one-hop prediction on a chronological training split."""

import argparse
import json

import torch

from tgengine.core import kernels
from tgengine.core.dataset import load_dataset
from tgengine.core.indexed_history import IndexedHistory


def profile(graph, batches, pool, k, width, seed):
    result = []
    for fraction in (0.1, 0.5, 0.9):
        first = int(len(batches) * fraction)
        rng = torch.Generator(device=graph.device).manual_seed(seed)
        distinct_history = set()
        queries = valid = distinct_per_step = identical_nonempty = 0
        window = batches[first:first + width]
        for batch in window:
            indices = torch.randint(len(pool), (batch.batch_size,), device=graph.device, generator=rng)
            neg = pool[indices]
            nodes = torch.cat((batch.src, batch.dst, neg))
            times = batch.time.repeat(3)
            rows, _, mask = kernels.indexed_recent(
                graph._offsets, graph.rows, graph.table[2], graph.counts, nodes, times, k,
            )
            used = rows[mask]
            distinct = used.unique().cpu().tolist()
            distinct_history.update(distinct)
            queries += nodes.numel()
            valid += used.numel()
            distinct_per_step += len(distinct)
            live = mask.any(1)
            # Use exact timestamp ranks so float conversion cannot merge different cutoffs.
            _, ranks = torch.unique(times, return_inverse=True)
            pairs = torch.stack((nodes[live], ranks[live]), dim=1)
            identical_nonempty += pairs.size(0) - pairs.unique(dim=0).size(0)
        result.append({
            "fraction": fraction,
            "steps": len(window),
            "k": k,
            "endpoint_queries": queries,
            "valid_slots": valid,
            "distinct_event_rows_summed_per_step": distinct_per_step,
            "distinct_event_rows_in_window": len(distinct_history),
            "repeated_nonempty_node_cutoffs_summed_per_step": identical_nonempty,
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--dataset', default='tgbl-comment')
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--batch-size', type=int, default=200)
    parser.add_argument('--k', type=int, nargs='+', default=[128, 256])
    args = parser.parse_args()
    if min(args.steps, args.batch_size, *args.k) < 1 or max(args.k) > 1024:
        parser.error('Use positive sizes and K up to 1024')
    ds = load_dataset(args.dataset, args.data_root, load_features=False, load_eval_negatives=False)
    ds.edge_feat = torch.empty(ds.num_edges, 0)
    pool = ds.dst[:ds.train_end].unique().cuda()
    graph, _, splits = IndexedHistory.from_dataset(ds, args.batch_size, 0, 'cuda')
    report = [row for k in args.k for row in profile(graph, splits[0], pool, k, args.steps, 42)]
    print(json.dumps(dict(dataset=args.dataset, batch_size=args.batch_size, seed=42, windows=report)))


if __name__ == '__main__':
    main()
