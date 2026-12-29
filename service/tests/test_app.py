"""Service tests: run in-process with FastAPI's TestClient (no server needed). `make pytest`."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from service.app import create_app

DIM = 8


def vec(seed):
    return np.random.default_rng(seed).random(DIM).tolist()


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(data_dir=tmp_path, dim=DIM)) as c:   # runs startup/shutdown
        yield c


def test_insert_and_search(client):
    r = client.post("/vectors", json=[{"id": f"doc-{i}", "vector": vec(i), "metadata": {"n": i}}
                                      for i in range(50)])
    assert r.status_code == 200 and len(r.json()) == 50
    hits = client.post("/search", json={"vector": vec(7), "k": 3}).json()
    assert hits[0]["id"] == "doc-7" and hits[0]["distance"] < 1e-6
    assert hits[0]["metadata"] == {"n": 7}


def test_single_insert_and_upsert(client):
    client.post("/vectors", json={"id": "a", "vector": vec(1), "metadata": {"v": 1}})
    r = client.post("/vectors", json={"id": "a", "vector": vec(2), "metadata": {"v": 2}})
    assert r.json()[0]["replaced"] is True
    hits = client.post("/search", json={"vector": vec(1), "k": 5}).json()
    assert [h["id"] for h in hits] == ["a"] and hits[0]["metadata"] == {"v": 2}
    stats = client.get("/stats").json()
    assert stats["live"] == 1 and stats["deleted"] == 1 and stats["vectors"] == 2


def test_delete(client):
    client.post("/vectors", json=[{"id": "x", "vector": vec(1)}, {"id": "y", "vector": vec(2)}])
    assert client.delete("/vectors/x").status_code == 204
    assert client.delete("/vectors/x").status_code == 404
    hits = client.post("/search", json={"vector": vec(1), "k": 5}).json()
    assert [h["id"] for h in hits] == ["y"]


def test_metadata_filter(client):
    client.post("/vectors", json=[{"id": f"d{i}", "vector": vec(i),
                                   "metadata": {"source": "wiki" if i % 3 == 0 else "news"}}
                                  for i in range(60)])
    hits = client.post("/search", json={"vector": vec(1), "k": 10, "filter": {"source": "wiki"}}).json()
    assert len(hits) == 10 and all(h["metadata"]["source"] == "wiki" for h in hits)
    assert client.post("/search", json={"vector": vec(1), "filter": {"source": "none"}}).json() == []
    bad = client.post("/search", json={"vector": vec(1), "filter": {"a') OR 1=1 --": 1}})
    assert bad.status_code == 422


def test_wrong_dimension_is_422(client):
    assert client.post("/vectors", json={"id": "a", "vector": [1.0, 2.0]}).status_code == 422
    assert client.post("/search", json={"vector": [1.0]}).status_code == 422


def test_restart_keeps_data(tmp_path):
    with TestClient(create_app(data_dir=tmp_path, dim=DIM)) as c:
        c.post("/vectors", json=[{"id": f"p{i}", "vector": vec(i)} for i in range(20)])
        c.delete("/vectors/p3")
    with TestClient(create_app(data_dir=tmp_path)) as c:          # dim comes from the file
        s = c.get("/stats").json()
        assert s["vectors"] == 20 and s["live"] == 19 and s["deleted"] == 1
        assert c.post("/search", json={"vector": vec(5), "k": 1}).json()[0]["id"] == "p5"
        c.post("/vectors", json={"id": "new", "vector": vec(99)})  # writable after restart
        assert c.get("/stats").json()["live"] == 20


def test_crash_reconciliation(tmp_path):
    """Simulate a crash: vectors added after the snapshot vanish from the index, so their
    SQLite rows must go; a delete after the snapshot must be re-applied to the index."""
    app = create_app(data_dir=tmp_path, dim=DIM)
    with TestClient(app) as c:
        c.post("/vectors", json=[{"id": f"q{i}", "vector": vec(i)} for i in range(10)])
        c.post("/snapshot")
        c.post("/vectors", json={"id": "late", "vector": vec(50)})   # after the snapshot
        c.delete("/vectors/q2")                                       # after the snapshot
        # "Crash": put the snapshot back as if the shutdown save never happened.
        snap = (tmp_path / "index.vsi").read_bytes()
    (tmp_path / "index.vsi").write_bytes(snap)
    with TestClient(create_app(data_dir=tmp_path)) as c:
        s = c.get("/stats").json()
        assert s["dropped_on_start"] == 1 and s["live"] == 9 and s["vectors"] == 10
        ids = [h["id"] for h in c.post("/search", json={"vector": vec(2), "k": 10}).json()]
        assert "q2" not in ids and "late" not in ids
