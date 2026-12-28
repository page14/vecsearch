"""Python bindings for vecsearch, through ctypes.

    import numpy as np
    from vecsearch import Index

    idx = Index(dim=128, metric="l2", M=16, ef_construction=200)
    ids = idx.add(np.random.rand(10000, 128))
    labels, dists = idx.search(np.random.rand(5, 128), k=10, ef=64)
    idx.save("my.vsi")
    idx2 = Index.load("my.vsi")          # mmap: instant, read-only

The C library is found at $VECSEARCH_LIB, or build/libvecsearch.so in the repo (run `make`).
"""
import ctypes
import os
from pathlib import Path

import numpy as np

__all__ = ["Index"]

_METRICS = {"l2": 0, "cosine": 1}
_NAMES = {v: k for k, v in _METRICS.items()}


def _load_library():
    path = os.environ.get("VECSEARCH_LIB") or str(
        Path(__file__).resolve().parents[2] / "build" / "libvecsearch.so")
    if not os.path.exists(path):
        raise ImportError(f"vecsearch C library not found at {path}; run `make` in the repo first")
    lib = ctypes.CDLL(path)

    # Declare every signature: without these, ctypes guesses int and 64-bit pointers get cut.
    vp, f32p, i64p = ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int64)
    sigs = {
        "vs_hnsw_create": (vp, [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]),
        "vs_hnsw_free": (None, [vp]),
        "vs_hnsw_size": (ctypes.c_size_t, [vp]),
        "vs_hnsw_dim": (ctypes.c_int, [vp]),
        "vs_hnsw_metric": (ctypes.c_int, [vp]),
        "vs_hnsw_is_readonly": (ctypes.c_int, [vp]),
        "vs_hnsw_add_batch": (ctypes.c_int, [vp, f32p, ctypes.c_size_t, i64p]),
        "vs_hnsw_search_batch_ids": (ctypes.c_int, [vp, f32p, ctypes.c_size_t, ctypes.c_int,
                                                    ctypes.c_int, i64p, f32p, ctypes.c_int]),
        "vs_hnsw_save": (ctypes.c_int, [vp, ctypes.c_char_p]),
        "vs_hnsw_load": (vp, [ctypes.c_char_p]),
        "vs_simd_name": (ctypes.c_char_p, []),
    }
    for name, (res, args) in sigs.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return lib


_lib = _load_library()
SIMD = _lib.vs_simd_name().decode()


def _f32(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _i64(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


class Index:
    """An HNSW index over float32 vectors of one fixed dimension."""

    def __init__(self, dim, metric="l2", M=16, ef_construction=200, seed=42):
        if metric not in _METRICS:
            raise ValueError(f"metric must be one of {list(_METRICS)}")
        self._h = _lib.vs_hnsw_create(int(dim), _METRICS[metric], int(M), int(ef_construction), int(seed))
        if not self._h:
            raise ValueError("invalid parameters (need dim > 0, M >= 2, ef_construction >= 1)")
        self.dim, self.metric = int(dim), metric

    @classmethod
    def load(cls, path):
        """Open a saved index with mmap. The result is read-only."""
        h = _lib.vs_hnsw_load(os.fsencode(path))
        if not h:
            raise ValueError(f"could not load index from {path!r} (missing, truncated or corrupt)")
        obj = cls.__new__(cls)
        obj._h = h
        obj.dim = _lib.vs_hnsw_dim(h)
        obj.metric = _NAMES[_lib.vs_hnsw_metric(h)]
        return obj

    def _matrix(self, x, what):
        """Convert to a C-contiguous float32 (n, dim) array; the C side cannot check shapes."""
        a = np.ascontiguousarray(x, dtype=np.float32)
        if a.ndim == 1:
            a = a.reshape(1, -1)
        if a.ndim != 2 or a.shape[1] != self.dim:
            raise ValueError(f"{what} must have shape (n, {self.dim}), got {np.shape(x)}")
        return a

    def add(self, vectors):
        """Add vectors (n, dim). Returns their ids as an int64 array."""
        self._check_open()
        a = self._matrix(vectors, "vectors")
        ids = np.empty(len(a), dtype=np.int64)
        if _lib.vs_hnsw_add_batch(self._h, _f32(a), len(a), _i64(ids)) != 0:
            if self.readonly:
                raise RuntimeError("this index was loaded from a file and is read-only")
            raise MemoryError("vs_hnsw_add_batch failed")
        return ids

    def search(self, queries, k=10, ef=64, threads=0):
        """k nearest neighbors of each query. Returns (ids, distances), each (nq, k).

        A 1-D query returns 1-D arrays. Missing results (index smaller than k) have id -1.
        threads=0 uses every core."""
        self._check_open()
        single = np.ndim(queries) == 1
        q = self._matrix(queries, "queries")
        ids = np.empty((len(q), k), dtype=np.int64)
        dists = np.empty((len(q), k), dtype=np.float32)
        rc = _lib.vs_hnsw_search_batch_ids(self._h, _f32(q), len(q), int(k), int(ef),
                                           _i64(ids), _f32(dists), int(threads))
        if rc != 0:
            raise MemoryError("vs_hnsw_search_batch_ids failed")
        return (ids[0], dists[0]) if single else (ids, dists)

    def save(self, path):
        self._check_open()
        if _lib.vs_hnsw_save(self._h, os.fsencode(path)) != 0:
            raise OSError(f"could not save index to {path!r}")

    @property
    def readonly(self):
        return bool(_lib.vs_hnsw_is_readonly(self._h))

    def __len__(self):
        return int(_lib.vs_hnsw_size(self._h)) if self._h else 0

    def __repr__(self):
        return f"Index(dim={self.dim}, metric={self.metric!r}, size={len(self)})"

    def close(self):
        if getattr(self, "_h", None):
            _lib.vs_hnsw_free(self._h)
            self._h = None

    def _check_open(self):
        if not self._h:
            raise ValueError("index is closed")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
