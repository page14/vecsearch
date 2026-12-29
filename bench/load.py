"""Load test for the running service: throughput and p50/p99 latency at several concurrency levels.

    # terminal 1
    VECSEARCH_DIM=128 VECSEARCH_DATA=/tmp/vsload PYTHONPATH=python uvicorn service.app:app --port 8000
    # terminal 2
    python3 bench/load.py --dim 128 --seed-vectors 20000

Seeds the index if it is smaller than --seed-vectors, then sends --requests requests per
concurrency level: 95% searches, 5% inserts (a mixed read/write workload).
"""
import argparse
import asyncio
import random
import statistics
import time

import httpx
import numpy as np


async def seed(client, n, dim, existing):
    rng = np.random.default_rng(0)
    for start in range(existing, n, 1000):
        batch = [{"id": f"seed-{i}", "vector": rng.random(dim).tolist(),
                  "metadata": {"group": i % 10}} for i in range(start, min(n, start + 1000))]
        r = await client.post("/vectors", json=batch, timeout=120)
        r.raise_for_status()


async def run_level(client, concurrency, total, dim, write_share):
    rng = random.Random(concurrency)
    latencies, errors = [], 0
    queue = asyncio.Queue()
    for i in range(total):
        queue.put_nowait(i)

    async def worker():
        nonlocal errors
        while True:
            try:
                i = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            vector = [rng.random() for _ in range(dim)]
            t0 = time.perf_counter()
            if rng.random() < write_share:
                r = await client.post("/vectors", json={"id": f"load-{concurrency}-{i}", "vector": vector})
            else:
                r = await client.post("/search", json={"vector": vector, "k": 10, "ef": 64})
            latencies.append(time.perf_counter() - t0)
            if r.status_code != 200:
                errors += 1

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - t0
    ms = sorted(x * 1000 for x in latencies)
    return {"concurrency": concurrency, "rps": total / wall, "p50": statistics.median(ms),
            "p99": ms[int(0.99 * (len(ms) - 1))], "errors": errors}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--seed-vectors", type=int, default=20000)
    ap.add_argument("--requests", type=int, default=5000)
    ap.add_argument("--levels", default="1,8,32")
    ap.add_argument("--write-share", type=float, default=0.05)
    args = ap.parse_args()

    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
    async with httpx.AsyncClient(base_url=args.url, limits=limits, timeout=60) as client:
        stats = (await client.get("/stats")).json()
        if stats["dim"] != args.dim:
            raise SystemExit(f"server dimension is {stats['dim']}, pass --dim {stats['dim']}")
        if stats["live"] < args.seed_vectors:
            print(f"seeding {args.seed_vectors - stats['live']} vectors ...")
            await seed(client, args.seed_vectors, args.dim, stats["live"])
        stats = (await client.get("/stats")).json()
        print(f"index: {stats['live']} live vectors, dim {stats['dim']}, {stats['distance_kernels']}")
        print(f"{args.requests} requests per level, {args.write_share:.0%} inserts\n")
        print("concurrency   req/s    p50 ms   p99 ms   errors")
        for c in [int(x) for x in args.levels.split(",")]:
            r = await run_level(client, c, args.requests, args.dim, args.write_share)
            print(f"{r['concurrency']:>11} {r['rps']:>7.0f} {r['p50']:>9.2f} {r['p99']:>8.2f} {r['errors']:>8}")


if __name__ == "__main__":
    asyncio.run(main())
