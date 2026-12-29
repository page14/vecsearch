"""Where does a request's time go? Times each layer of the service on its own, one at a time.

    PYTHONPATH=python:. python3 bench/diagnose.py
"""
import os
import platform
import sys
import tempfile
import threading
import time

import httpx
import numpy as np
import uvicorn

from service.app import create_app
from service.store import Store
from vecsearch import Index

DIM, N = 128, 5000


def ms(fn, reps=300):
    """Median time of fn in milliseconds, after a short warm-up."""
    for _ in range(10):
        fn()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return sorted(t)[reps // 2] * 1000


def spin():
    x = 0
    for i in range(100000):
        x += i


def main():
    rng = np.random.default_rng(0)
    vecs = rng.random((N, DIM), dtype=np.float32)
    q, qlist = vecs[0], vecs[0].tolist()
    print(f"python {sys.version.split()[0]}, {os.cpu_count()} cpus, {platform.release()}")
    print(f"plain python loop (100k steps)   {ms(spin, 50):8.3f} ms")

    idx = Index(dim=DIM)
    idx.add(vecs)
    print(f"engine search, 1 thread          {ms(lambda: idx.search(q, threads=1)):8.3f} ms")
    print(f"engine search, all threads       {ms(lambda: idx.search(q, threads=0)):8.3f} ms")

    with tempfile.TemporaryDirectory(dir=os.path.expanduser("~")) as d:
        store = Store(os.path.join(d, "t.db"))
        for i in range(100):
            store.put(i, f"s{i}", {})
        print(f"sqlite lookup of 10 ids          {ms(lambda: store.lookup(list(range(10)))):8.3f} ms")
        n = iter(range(100, 10**9))
        print(f"sqlite insert (with commit)      {ms(lambda: store.put(next(n), f'i{next(n)}', {}), 50):8.3f} ms")
        store.close()

        app = create_app(data_dir=os.path.join(d, "svc"), dim=DIM)

        @app.get("/ping-async")
        async def ping_async():
            return 1

        @app.get("/ping-thread")
        def ping_thread():
            return 1

        server = uvicorn.Server(uvicorn.Config(app, port=8099, log_level="warning"))
        th = threading.Thread(target=server.run)
        th.start()
        while not server.started:
            time.sleep(0.05)
        with httpx.Client(base_url="http://127.0.0.1:8099", timeout=60) as c:
            c.post("/vectors", json=[{"id": f"v{i}", "vector": v.tolist()} for i, v in enumerate(vecs[:1000])])
            print(f"http, no work, no thread pool    {ms(lambda: c.get('/ping-async')):8.3f} ms")
            print(f"http, no work, thread pool       {ms(lambda: c.get('/ping-thread')):8.3f} ms")
            print(f"http, full search                {ms(lambda: c.post('/search', json={'vector': qlist})):8.3f} ms")
        server.should_exit = True
        th.join()


if __name__ == "__main__":
    main()
