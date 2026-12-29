"""Download the paragraphs, embed them, and build the vecsearch index.

    PYTHONPATH=python:. python3 -m rag.ingest

Writes to data/rag: index.vsi, passages.json, embeddings.npy (reused by eval.py).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from rag import data
from rag.embed import EMBEDDERS
from vecsearch import Index


def build(folder, embedder, limit=0):
    folder = Path(folder)
    passages, _ = data.load(folder)
    if limit:
        passages = passages[:limit]
    print(f"{len(passages)} paragraphs from {len({p['title'] for p in passages})} Wikipedia articles")

    t0 = time.perf_counter()
    vectors = embedder([p["text"] for p in passages], progress=True)
    print(f"embedded in {time.perf_counter() - t0:.1f} s ({vectors.shape[1]} dimensions)")

    t0 = time.perf_counter()
    index = Index(dim=vectors.shape[1], metric="cosine", M=16, ef_construction=200)
    index.add(vectors)                       # ids 0, 1, 2, ... match positions in passages
    print(f"indexed in {time.perf_counter() - t0:.1f} s")

    index.save(folder / "index.vsi")
    np.save(folder / "embeddings.npy", vectors)
    (folder / "passages.json").write_text(
        json.dumps({"embedder": embedder.name, "passages": passages}), encoding="utf-8")
    print(f"saved to {folder}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/rag")
    ap.add_argument("--embedder", choices=EMBEDDERS, default="minilm")
    ap.add_argument("--limit", type=int, default=0, help="only the first N paragraphs (quick try)")
    args = ap.parse_args()
    data.fetch(args.data)
    build(args.data, EMBEDDERS[args.embedder](), args.limit)


if __name__ == "__main__":
    main()
