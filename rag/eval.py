"""How often does retrieval find the right paragraph, and what does approximate search cost?

    PYTHONPATH=python:. python3 -m rag.eval

Samples SQuAD dev questions (fixed seed) and checks where the labeled paragraph lands:
  hit@k  share of questions whose paragraph is in the top k
  MRR    mean of 1 / rank within the top 10 (0 if missing)
  recall share of the exact top 10 that the index also returned
Every index gets the same vectors, M = 16, ef_construction = 200, and 1 thread, one query
at a time. Latency is the index search only, not the embedding.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from rag import data
from rag.embed import EMBEDDERS
from vecsearch import Index

K = 10


def score(ids, right, exact):
    """ids: (n, K) results; right: (n,) labeled positions; exact: (n, K) true nearest."""
    match = ids == right[:, None]
    ranks = np.where(match.any(1), match.argmax(1) + 1, 0)       # 1-based, 0 = not found
    return {"hit@1": np.mean(ranks == 1), "hit@5": np.mean((ranks > 0) & (ranks <= 5)),
            "hit@10": np.mean(ranks > 0), "mrr": np.mean([1 / r if r else 0 for r in ranks]),
            "recall": np.mean([len(set(a) & set(b)) / K for a, b in zip(ids, exact)])}


def timed(search, queries):
    """Run search(q) -> K ids for each query. Returns (ids, per-query milliseconds)."""
    search(queries[0])                                           # warm-up
    ids, ms = np.full((len(queries), K), -1), []
    for i, q in enumerate(queries):
        t0 = time.perf_counter()
        got = search(q)
        ms.append((time.perf_counter() - t0) * 1000)
        ids[i, :len(got)] = got
    return ids, np.array(ms)


def searchers(vectors, folder, efs):
    """Yields (name, search function), building each comparison index when it is needed."""
    def exact(q):
        s = vectors @ q
        top = np.argpartition(-s, K)[:K]
        return top[np.argsort(-s[top])]
    yield "exact (numpy)", exact

    index = Index.load(Path(folder) / "index.vsi")
    for ef in efs:
        yield f"vecsearch ef={ef}", lambda q, ef=ef: index.search(q, k=K, ef=ef, threads=1)[0]

    n, dim = vectors.shape
    try:
        import hnswlib
        h = hnswlib.Index(space="cosine", dim=dim)
        h.init_index(max_elements=n, M=16, ef_construction=200, random_seed=42)
        h.add_items(vectors)
        for ef in efs:
            h.set_ef(ef)
            yield f"hnswlib ef={ef}", lambda q: h.knn_query(q, k=K, num_threads=1)[0][0]
    except ImportError:
        print("(hnswlib not installed, skipped)")
    try:
        import faiss
        f = faiss.IndexHNSWFlat(dim, 16, faiss.METRIC_INNER_PRODUCT)
        f.hnsw.efConstruction = 200
        f.add(vectors)
        faiss.omp_set_num_threads(1)
        for ef in efs:
            f.hnsw.efSearch = ef
            yield f"FAISS ef={ef}", lambda q: f.search(q[None], K)[1][0]
    except ImportError:
        print("(faiss not installed, skipped)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/rag")
    ap.add_argument("--questions", type=int, default=1000)
    ap.add_argument("--efs", default="16,64,256")
    ap.add_argument("--csv", default="rag/results.csv")
    args = ap.parse_args()

    vectors = np.load(Path(args.data) / "embeddings.npy")
    embedder = json.loads((Path(args.data) / "passages.json").read_text(encoding="utf-8"))["embedder"]
    _, questions = data.load(args.data)
    questions = [q for q in questions if q["passage"] < len(vectors)]   # when ingest used --limit
    if not questions:
        raise SystemExit("no labeled questions for these paragraphs: run ingest without --limit")
    pick = np.random.default_rng(0).permutation(len(questions))[:args.questions]
    questions = [questions[i] for i in pick]
    right = np.array([q["passage"] for q in questions])

    print(f"{len(vectors)} paragraphs, {len(questions)} questions, embedder {embedder}")
    if embedder != "minilm":
        print("NOTE: test embedder, not a real model. Do not report these hit rates.")
    queries = EMBEDDERS[embedder]()([q["question"] for q in questions])

    columns = ["hit@1", "hit@5", "hit@10", "mrr", "recall"]
    print(f"\n{'index':<18}{'hit@1':>8}{'hit@5':>8}{'hit@10':>8}{'MRR':>8}{'recall':>8}{'p50 ms':>9}{'p99 ms':>9}")
    rows, exact = ["index," + ",".join(columns) + ",p50_ms,p99_ms"], None
    for name, search in searchers(vectors, args.data, [int(e) for e in args.efs.split(",")]):
        ids, ms = timed(search, queries)
        exact = ids if exact is None else exact
        s = score(ids, right, exact)
        p50, p99 = np.percentile(ms, [50, 99])
        print(f"{name:<18}" + "".join(f"{s[c]:>8.3f}" for c in columns) + f"{p50:>9.3f}{p99:>9.3f}", flush=True)
        rows.append(name + "," + ",".join(f"{s[c]:.4f}" for c in columns) + f",{p50:.4f},{p99:.4f}")
    if args.csv:
        Path(args.csv).write_text("\n".join(rows) + "\n")
        print(f"\nsaved {args.csv}")


if __name__ == "__main__":
    main()
