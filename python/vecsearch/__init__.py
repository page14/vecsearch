"""Python bindings for vecsearch, through ctypes.

    import numpy as np
    from vecsearch import Index

    idx = Index(dim=128, metric="l2", M=16, ef_construction=200)
    ids = idx.add(np.random.rand(10000, 128))
    labels, dists = idx.search(np.random.rand(5, 128), k=10, ef=64)
    idx.save("my.vsi")
    idx2 = Index.load("my.vsi")          # mmap: instant, read-only
    idx3 = Index.load("my.vsi", writable=True)   # copy into memory: accepts add/delete
    idx.delete([3, 7])
    labels, dists = idx.search(q, k=10, allow=mask)   # only ids where mask is True

The C library is found at $VECSEARCH_LIB, or build/libvecsearch.so in the repo (run `make`).
"""
import ctypes
import os
import threading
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
        "vs_hnsw_delete": (ctypes.c_int, [vp, ctypes.c_int64]),
        "vs_hnsw_is_deleted": (ctypes.c_int, [vp, ctypes.c_int64]),
        "vs_hnsw_deleted_count": (ctypes.c_size_t, [vp]),
        "vs_scratch_create": (vp, []),
        "vs_scratch_free": (None, [vp]),
        "vs_hnsw_search_filtered_ids": (ctypes.c_int, [vp, f32p, ctypes.c_int, ctypes.c_int,
                                                       ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
                                                       i64p, f32p, vp]),
        "vs_hnsw_load_writable": (vp, [ctypes.c_char_p, ctypes.c_uint64]),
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


def _bitset(allow, n):
    """Turn a boolean mask (length <= n) or an array of ids into the C uint64 bitset."""
    a = np.asarray(allow)
    if a.dtype == bool:
        mask = np.zeros(n, dtype=bool)
        mask[:min(len(a), n)] = a[:n]
    else:
        mask = np.zeros(n, dtype=bool)
        ids = a.astype(np.int64).ravel()
        mask[ids[(ids >= 0) & (ids < n)]] = True
    packed = np.packbits(mask, bitorder="little")          # bit i of byte j = id 8j + i
    packed = np.concatenate([packed, np.zeros((-len(packed)) % 8, dtype=np.uint8)])
    return np.ascontiguousarray(packed.view(np.uint64)) if len(packed) else np.zeros(1, np.uint64)


class Index:
    """An HNSW index over float32 vectors of one fixed dimension."""

    def __init__(self, dim, metric="l2", M=16, ef_construction=200, seed=42):
        if metric not in _METRICS:
            raise ValueError(f"metric must be one of {list(_METRICS)}")
        self._h = _lib.vs_hnsw_create(int(dim), _METRICS[metric], int(M), int(ef_construction), int(seed))
        if not self._h:
            raise ValueError("invalid parameters (need dim > 0, M >= 2, ef_construction >= 1)")
        self.dim, self.metric = int(dim), metric
        self._init_scratch()

    def _init_scratch(self):
        # One C search scratch per thread, reused across that thread's filtered searches.
        self._local = threading.local()
        self._scratches = []
        self._scratch_lock = threading.Lock()

    def _scratch(self):
        s = getattr(self._local, "s", None)
        if s is None:
            s = _lib.vs_scratch_create()
            if not s:
                raise MemoryError("vs_scratch_create failed")
            self._local.s = s
            with self._scratch_lock:
                self._scratches.append(s)
        return s

    @classmethod
    def load(cls, path, writable=False, seed=42):
        """Open a saved index. Default: mmap, instant and read-only.
        writable=True copies it into memory so it accepts add() and delete()."""
        p = os.fsencode(path)
        h = _lib.vs_hnsw_load_writable(p, int(seed)) if writable else _lib.vs_hnsw_load(p)
        if not h:
            raise ValueError(f"could not load index from {path!r} (missing, truncated or corrupt)")
        obj = cls.__new__(cls)
        obj._h = h
        obj.dim = _lib.vs_hnsw_dim(h)
        obj.metric = _NAMES[_lib.vs_hnsw_metric(h)]
        obj._init_scratch()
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

    def search(self, queries, k=10, ef=64, threads=0, allow=None):
        """k nearest neighbors of each query. Returns (ids, distances), each (nq, k).

        A 1-D query returns 1-D arrays. Missing results have id -1. Deleted ids are never
        returned. allow: a boolean mask over ids, or an array of ids; only those may be
        returned. threads=0 uses every core (unfiltered searches only)."""
        self._check_open()
        single = np.ndim(queries) == 1
        q = self._matrix(queries, "queries")
        ids = np.empty((len(q), k), dtype=np.int64)
        dists = np.empty((len(q), k), dtype=np.float32)
        if allow is None:
            rc = _lib.vs_hnsw_search_batch_ids(self._h, _f32(q), len(q), int(k), int(ef),
                                               _i64(ids), _f32(dists), int(threads))
            if rc != 0:
                raise MemoryError("vs_hnsw_search_batch_ids failed")
        else:
            bits = _bitset(allow, len(self))
            bp = bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
            s = self._scratch()
            for i in range(len(q)):
                got = _lib.vs_hnsw_search_filtered_ids(
                    self._h, _f32(q[i:i + 1]), int(k), int(ef), bp, len(bits),
                    _i64(ids[i:i + 1]), _f32(dists[i:i + 1]), s)
                if got < 0:
                    raise MemoryError("vs_hnsw_search_filtered_ids failed")
        return (ids[0], dists[0]) if single else (ids, dists)

    def delete(self, ids):
        """Delete one id or many. Deleted ids stay in the graph but are never returned."""
        self._check_open()
        for i in np.atleast_1d(np.asarray(ids, dtype=np.int64)):
            if _lib.vs_hnsw_delete(self._h, int(i)) != 0:
                if self.readonly:
                    raise RuntimeError("this index was loaded read-only; use load(..., writable=True)")
                raise KeyError(f"no vector with id {int(i)}")

    def is_deleted(self, i):
        return bool(_lib.vs_hnsw_is_deleted(self._h, int(i)))

    @property
    def deleted_count(self):
        return int(_lib.vs_hnsw_deleted_count(self._h)) if self._h else 0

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
            for s in getattr(self, "_scratches", []):
                _lib.vs_scratch_free(s)
            self._scratches = []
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
