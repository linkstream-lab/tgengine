import numpy as np
import torch

from benchmarks.speed.profile_history_lengths import count_histories, summarize
from tgengine.core.dataset import TemporalDataset
from tgengine.core.indexed_history import IndexedHistory


def test_profile_matches_strict_sampler_and_all_negative_choices():
    src = torch.tensor([0, 1, 0, 0, 2, 1, 2, 2, 1, 4])
    dst = torch.tensor([1, 2, 0, 2, 1, 0, 2, 3, 5, 0])
    time = torch.tensor([1, 2, 2, 2, 3, 4, 4, 5, 8, 9], dtype=torch.float64)
    ds = TemporalDataset(src, dst, time, torch.ones(10, 1), None, 6, 10, 9, 9)
    graph, _, _ = IndexedHistory.from_dataset(ds, 2, 1, "cpu")
    src, dst, time = (col[:ds.train_end] for col in (src, dst, time))
    pool = dst.unique()
    positives, negatives, pool_size = count_histories(src.numpy(), dst.numpy(), time.numpy(), 6, 4, chunk_size=2)
    assert pool_size == len(pool)
    for k in [2, 4]:
        for nodes, cutoffs, bins in [
            (src, time, positives[0]),
            (dst, time, positives[1]),
            (pool.repeat(len(time)), time.repeat_interleave(len(pool)), negatives),
        ]:
            lengths = graph.recent(nodes, cutoffs, k).mask.sum(1).numpy()
            observed = np.bincount(lengths, minlength=k + 1)
            np.testing.assert_array_equal(bins[:k], observed[:k])
            assert bins[k:].sum() == observed[k]
            assert summarize(bins, k)["mean"] == lengths.mean()
