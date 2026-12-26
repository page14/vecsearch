"""Write a random dataset in TEXMEX format, so vecsearch and hnswlib run on identical files.

    python3 bench/gen_random.py --n 100000 --dim 128 --queries 1000 --out data/rand100k

Creates <out>_base.fvecs, <out>_query.fvecs and <out>_groundtruth.ivecs (exact top 100).
"""
import argparse
import os

import numpy as np


def write_vecs(path, arr):
    """Each record: int32 dimension, then the row (float32 or int32)."""
    n, d = arr.shape
    rec = np.empty((n, d + 1), dtype=np.int32)
    rec[:, 0] = d
    rec[:, 1:] = arr.view(np.int32) if arr.dtype == np.float32 else arr
    rec.tofile(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="data/rand100k")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    base = rng.random((args.n, args.dim), dtype=np.float32)
    queries = rng.random((args.queries, args.dim), dtype=np.float32)

    # Exact top 100 by squared L2, in chunks of queries so memory stays small.
    k = min(100, args.n)
    base_sq = (base.astype(np.float64) ** 2).sum(1)
    gt = np.empty((args.queries, k), dtype=np.int32)
    for s in range(0, args.queries, 100):
        q = queries[s:s + 100].astype(np.float64)
        d = base_sq[None, :] - 2.0 * q @ base.T.astype(np.float64)
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(d, idx, 1).argsort(1)
        gt[s:s + 100] = np.take_along_axis(idx, order, 1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_vecs(args.out + "_base.fvecs", base)
    write_vecs(args.out + "_query.fvecs", queries)
    write_vecs(args.out + "_groundtruth.ivecs", gt)
    print(f"wrote {args.out}_{{base,query}}.fvecs and _groundtruth.ivecs "
          f"({args.n} x {args.dim}, {args.queries} queries)")


if __name__ == "__main__":
    main()
