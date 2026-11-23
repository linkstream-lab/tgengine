"""Compare per-token counts with a broadcast reference on asymmetric temporal histories."""

import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tgengine.core import kernels


def broadcast_counts(a, b):
    def count(keys, history):
        matches = keys[:, :, None] == history[:, None, :]
        return matches.sum(-1).masked_fill(keys == -1, 0)

    return tuple(torch.stack((count(keys, a), count(keys, b)), dim=-1).float()
                 for keys in (a, b))


def median_ms(fn, a, b):
    for _ in range(5):
        fn(a, b)
    torch.cuda.synchronize()
    samples = []
    for _ in range(20):
        start = time.perf_counter()
        fn(a, b)
        torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - start))
    return statistics.median(samples)


def main():
    torch.manual_seed(42)
    kernels._ensure_cuda_ext()
    print(f"{torch.cuda.get_device_name()} | 200 pairs | FP32 counts")
    print("K\tID type\tbroadcast (ms)\tshared operator (ms)")
    for k in (32, 64, 256, 512):
        for dtype in (torch.int32, torch.int64):
            a, b = [torch.randint(0, 100, (200, k), dtype=dtype, device="cuda") for _ in range(2)]
            a[:, :k // 4] = -1
            b[:, :k // 3] = -1
            reference = broadcast_counts(a, b)
            for got, want in zip(kernels.pair_frequencies(a, b), reference):
                torch.testing.assert_close(got, want, atol=0, rtol=0)
            print(f"{k}\t{dtype}\t{median_ms(broadcast_counts, a, b):.3f}\t"
                  f"{median_ms(kernels.pair_frequencies, a, b):.3f}")


if __name__ == "__main__":
    main()
