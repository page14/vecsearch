"""vecsearch web service.

    pip install fastapi uvicorn
    make                                   # builds build/libvecsearch.so
    VECSEARCH_DIM=384 PYTHONPATH=python uvicorn service.app:app --port 8000

Settings (environment variables):
    VECSEARCH_DIM       vector dimension (required the first time; read from the file after)
    VECSEARCH_METRIC    l2 or cosine (default l2)
    VECSEARCH_DATA      folder for index.vsi and items.db (default ./vsdata)

Run ONE worker process: several workers would each load their own copy of the index.
Endpoints are plain `def`, so FastAPI runs them on its thread pool; the C index takes a
read lock for searches and a write lock for adds and deletes.

Durability: the index lives in memory and is written to disk on POST /snapshot and on
shutdown. After a crash, vectors added since the last snapshot are dropped on restart
(their SQLite rows are removed to match), and deletes are re-applied from SQLite.
"""
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from service.store import Store
from vecsearch import SIMD, Index


class VectorIn(BaseModel):
    id: str = Field(min_length=1, max_length=256)
    vector: List[float]
    metadata: Dict[str, Any] = {}


class SearchIn(BaseModel):
    vector: List[float]
    k: int = Field(10, ge=1, le=1000)
    ef: int = Field(64, ge=1, le=10000)
    filter: Dict[str, Any] = {}


class Hit(BaseModel):
    id: str
    distance: float
    metadata: Dict[str, Any]


def create_app(data_dir=None, dim=None, metric=None):
    data = Path(data_dir or os.environ.get("VECSEARCH_DATA", "vsdata"))
    dim = dim or (int(os.environ["VECSEARCH_DIM"]) if os.environ.get("VECSEARCH_DIM") else None)
    metric = metric or os.environ.get("VECSEARCH_METRIC", "l2")
    state = {}
    write_lock = threading.Lock()   # orders index + SQLite writes; searches do not take it

    def open_state():
        data.mkdir(parents=True, exist_ok=True)
        index_path = data / "index.vsi"
        store = Store(str(data / "items.db"))
        if index_path.exists():
            index = Index.load(index_path, writable=True)
        else:
            if dim is None:
                raise RuntimeError("set VECSEARCH_DIM for a new index")
            index = Index(dim=dim, metric=metric)
        # Reconcile after a crash: rows for vectors past the snapshot go; ids without a row
        # (deleted after the snapshot) are deleted in the index too.
        dropped = store.drop_from(len(index))
        live = np.zeros(len(index), dtype=bool)
        live[store.all_internal_ids()] = True
        for i in np.flatnonzero(~live):
            if not index.is_deleted(i):
                index.delete(int(i))
        state.update(index=index, store=store, index_path=index_path, dropped_on_start=dropped)

    def snapshot():
        t0 = time.perf_counter()
        with write_lock:
            state["index"].save(state["index_path"])
        return time.perf_counter() - t0

    @asynccontextmanager
    async def lifespan(app):
        open_state()
        yield
        snapshot()
        state["index"].close()
        state["store"].close()

    app = FastAPI(title="vecsearch", lifespan=lifespan)

    def check_dim(vec):
        if len(vec) != state["index"].dim:
            raise HTTPException(422, f"vector has {len(vec)} values, index dimension is {state['index'].dim}")

    @app.post("/vectors")
    def add_vectors(body: Union[VectorIn, List[VectorIn]]):
        items = body if isinstance(body, list) else [body]
        for it in items:
            check_dim(it.vector)
        index, store = state["index"], state["store"]
        out = []
        with write_lock:
            for it in items:
                old = store.get_internal(it.id)
                new_id = int(index.add(np.asarray(it.vector, dtype=np.float32))[0])
                store.put(new_id, it.id, it.metadata)     # index first, then SQLite
                if old is not None:
                    index.delete(old)                     # upsert: retire the old vector
                out.append({"id": it.id, "internal_id": new_id, "replaced": old is not None})
        return out

    @app.delete("/vectors/{external_id}", status_code=204)
    def delete_vector(external_id: str):
        with write_lock:
            old = state["store"].remove(external_id)
            if old is None:
                raise HTTPException(404, f"no vector with id {external_id!r}")
            state["index"].delete(old)
        return Response(status_code=204)

    @app.post("/search", response_model=List[Hit])
    def search(body: SearchIn):
        check_dim(body.vector)
        index, store = state["index"], state["store"]
        allow = None
        if body.filter:
            try:
                allowed = store.matching(body.filter)
            except ValueError as e:
                raise HTTPException(422, str(e))
            if not allowed:
                return []
            allow = np.asarray(allowed, dtype=np.int64)
        ids, dists = index.search(np.asarray(body.vector, dtype=np.float32), k=body.k,
                                  ef=body.ef, allow=allow, threads=1)
        rows = store.lookup(ids.tolist())
        return [Hit(id=rows[i][0], distance=float(d), metadata=rows[i][1])
                for i, d in zip(ids.tolist(), dists.tolist()) if i in rows]

    @app.get("/stats")
    def stats():
        index, path = state["index"], state["index_path"]
        return {"vectors": len(index), "deleted": index.deleted_count,
                "live": state["store"].count(), "dim": index.dim, "metric": index.metric,
                "distance_kernels": SIMD,
                "index_file_bytes": path.stat().st_size if path.exists() else 0,
                "dropped_on_start": state["dropped_on_start"]}

    @app.post("/snapshot")
    def take_snapshot():
        seconds = snapshot()
        return {"path": str(state["index_path"]), "seconds": round(seconds, 4)}

    return app


app = create_app()
