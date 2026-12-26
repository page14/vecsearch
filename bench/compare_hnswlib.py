"""Run hnswlib on the same files and settings as bench_hnsw, and append to the same CSV.

    pip install hnswlib numpy
    python3 bench/compare_hnswlib.py data/rand100k_base.fvecs data/rand100k_query.fvecs \
        data/rand100k_groundtruth.ivecs --M 16 --efc 200 --csv bench/results.csv

Builds on one thread, like vecsearch, so build times are comparable.
"""
import argparse
import os
import time

import hnswlib
import numpy as np


def read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]
    rows = raw.reshape(-1, d + 1)[:, 1:]
    return rows.view(dtype) if dtype == np.float32 else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("query")
    ap.add_argument("gt")
    ap.add_argument("--n", type=int, default=0, help="use only the first n base vectors")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    base = read_vecs(args.base, np.float32)
    queries = read_vecs(args.query, np.float32)
    gt = read_vecs(args.gt, np.int32)
    if args.n and args.n < len(base):
        raise SystemExit("--n smaller than the file: the ground truth would not match")
    n, dim = base.shape
    k = args.k
    print(f"hnswlib {hnswlib.__version__ if hasattr(hnswlib, '__version__') else ''}: "
          f"{n} x {dim}, {len(queries)} queries, M={args.M}, ef_construction={args.efc}")

    index = hnswlib.Index(space="l2", dim=dim)
    index.init_index(max_elements=n, M=args.M, ef_construction=args.efc, random_seed=42)
    t0 = time.perf_counter()
    index.add_items(base, num_threads=1)
    build = time.perf_counter() - t0
    print(f"build: {build:.2f} s ({n / build:.0f} inserts/s)\n")

    print(f"  ef   recall@{k}    QPS 1 thread   QPS {args.threads} threads")
    rows = []
    for ef in [10, 20, 40, 80, 160, 320]:
        index.set_ef(ef)
        t0 = time.perf_counter()
        labels, _ = index.knn_query(queries, k=k, num_threads=1)
        dt1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        labels, _ = index.knn_query(queries, k=k, num_threads=args.threads)
        dtn = time.perf_counter() - t0
        hits = sum(len(set(labels[i]) & set(gt[i, :k])) for i in range(len(queries)))
        recall = hits / (len(queries) * k)
        q = len(queries)
        print(f"{ef:4d}   {recall:8.4f}   {q / dt1:12.0f}   {q / dtn:14.0f}")
        rows.append(f"hnswlib,{n},{dim},{args.M},{args.efc},{ef},{recall:.4f},"
                    f"{q / dt1:.0f},{q / dtn:.0f},{args.threads},{build:.2f}")

    if args.csv:
        new = not os.path.exists(args.csv) or os.path.getsize(args.csv) == 0
        with open(args.csv, "a") as f:
            if new:
                f.write("index,n,dim,M,ef_construction,ef,recall,qps_1t,qps_nt,threads,build_s\n")
            f.write("\n".join(rows) + "\n")
        print(f"\nappended results to {args.csv}")


if __name__ == "__main__":
    main()
