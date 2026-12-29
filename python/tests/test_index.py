"""Tests for the Python bindings. Run with `make pytest` from the repo root."""
import numpy as np
import pytest

from vecsearch import Index


def brute_force(data, queries, k, metric="l2"):
    if metric == "cosine":
        data = data / np.linalg.norm(data, axis=1, keepdims=True)
        queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        d = -queries @ data.T
    else:
        d = (queries ** 2).sum(1)[:, None] - 2 * queries @ data.T + (data ** 2).sum(1)[None]
    return np.argsort(d, axis=1)[:, :k]


def recall(found, truth):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(found, truth)])


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    return rng.standard_normal((5000, 32)).astype(np.float32), \
        rng.standard_normal((100, 32)).astype(np.float32)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_recall_matches_brute_force(data, metric):
    base, queries = data
    idx = Index(dim=32, metric=metric, M=16, ef_construction=100)
    ids = idx.add(base)
    assert ids.tolist() == list(range(len(base)))
    assert len(idx) == len(base)
    found, dists = idx.search(queries, k=10, ef=100)
    assert found.shape == (100, 10) and dists.shape == (100, 10)
    assert np.all(np.diff(dists, axis=1) >= 0), "results sorted nearest first"
    assert recall(found, brute_force(base, queries, 10, metric)) > 0.95


def test_float64_and_lists_are_accepted(data):
    base, queries = data
    idx = Index(dim=32)
    idx.add(base.astype(np.float64)[:100])
    idx.add(base[100:101].tolist())
    assert len(idx) == 101


def test_single_query_returns_1d(data):
    base, queries = data
    idx = Index(dim=32)
    idx.add(base[:500])
    ids, dists = idx.search(queries[0], k=5)
    assert ids.shape == (5,) and dists.shape == (5,)


def test_wrong_shape_raises(data):
    base, _ = data
    idx = Index(dim=32)
    with pytest.raises(ValueError):
        idx.add(np.zeros((3, 31), dtype=np.float32))
    with pytest.raises(ValueError):
        idx.search(np.zeros((2, 33), dtype=np.float32))
    with pytest.raises(ValueError):
        Index(dim=0)
    with pytest.raises(ValueError):
        Index(dim=8, metric="manhattan")


def test_small_index_pads_with_minus_one():
    idx = Index(dim=4)
    idx.add(np.eye(4, dtype=np.float32)[:2])
    ids, _ = idx.search(np.ones(4, dtype=np.float32), k=5)
    assert sorted(ids[:2].tolist()) == [0, 1]
    assert ids[2:].tolist() == [-1, -1, -1]


def test_save_and_load(tmp_path, data):
    base, queries = data
    idx = Index(dim=32, metric="cosine")
    idx.add(base)
    path = tmp_path / "index.vsi"
    idx.save(path)
    loaded = Index.load(path)
    assert len(loaded) == len(idx) and loaded.dim == 32 and loaded.metric == "cosine"
    a, _ = idx.search(queries, k=10)
    b, _ = loaded.search(queries, k=10)
    assert np.array_equal(a, b)
    assert loaded.readonly
    with pytest.raises(RuntimeError):
        loaded.add(base[:1])


def test_load_bad_file_raises(tmp_path):
    bad = tmp_path / "bad.vsi"
    bad.write_bytes(b"not an index at all")
    with pytest.raises(ValueError):
        Index.load(bad)
    with pytest.raises(ValueError):
        Index.load(tmp_path / "missing.vsi")


def test_close_and_context_manager(data):
    base, queries = data
    with Index(dim=32) as idx:
        idx.add(base[:10])
    with pytest.raises(ValueError):
        idx.search(queries[0])


def test_delete(data):
    base, queries = data
    idx = Index(dim=32)
    idx.add(base)
    idx.delete(range(0, len(base), 2))           # every even id
    assert idx.deleted_count == len(base) // 2 and idx.is_deleted(0) and not idx.is_deleted(1)
    ids, _ = idx.search(queries, k=10)
    assert np.all(ids % 2 == 1), "deleted ids never come back"
    with pytest.raises(KeyError):
        idx.delete(len(base) + 5)


def test_filter_mask_and_ids(data):
    base, queries = data
    idx = Index(dim=32)
    idx.add(base)
    rng = np.random.default_rng(1)
    for share in (0.2, 0.005):                   # graph path and exact-scan path
        mask = rng.random(len(base)) < share
        ids, _ = idx.search(queries[:20], k=5, ef=200, allow=mask)
        assert np.all(mask[ids[ids >= 0]]), "every result passes the filter"
        truth = brute_force(base[mask], queries[:20], 5)
        allowed_ids = np.flatnonzero(mask)
        assert recall(ids, allowed_ids[truth]) > 0.9
    ids, _ = idx.search(queries[0], k=3, allow=[10, 20, 30])
    assert sorted(ids.tolist()) == [10, 20, 30]


def test_writable_load(tmp_path, data):
    base, queries = data
    idx = Index(dim=32)
    idx.add(base[:1000])
    idx.delete([1, 2])
    idx.save(tmp_path / "w.vsi")
    w = Index.load(tmp_path / "w.vsi", writable=True)
    assert not w.readonly and len(w) == 1000 and w.deleted_count == 2
    assert w.add(base[1000:1010]).tolist() == list(range(1000, 1010))
    w.delete(5)
    ro = Index.load(tmp_path / "w.vsi")
    with pytest.raises(RuntimeError):
        ro.delete(5)
