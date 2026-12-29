"""RAG tests: tiny dataset, word-matching embedder and a fake Ollama, so no downloads needed."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from rag import data
from rag.answer import Retriever, ask_ollama, build_prompt
from rag.embed import Hash
from rag.eval import score
from rag.ingest import build


def article(title, *paras):
    return {"title": title, "paragraphs": [{"context": c, "qas": [{"question": q}]} for c, q in paras]}


@pytest.fixture
def folder(tmp_path):
    train = [article("Eiffel_Tower", ("The tower was finished in Paris during 1889.", "When finished?"))]
    dev = [article("Volcano", ("Volcanoes erupt molten magma from chambers.", "What do volcanoes erupt?"),
                   ("Volcanoes erupt molten magma from chambers.", "Where is magma stored?")),
           article("Bees", ("Honey bees dance to share where flowers are.", "Why do honey bees dance?"))]
    for name, d in (("train-v1.1.json", train), ("dev-v1.1.json", dev)):
        (tmp_path / name).write_text(json.dumps({"data": d}))
    return tmp_path


def test_load_removes_duplicates_and_labels_questions(folder):
    passages, questions = data.load(folder)
    assert [p["title"] for p in passages] == ["Eiffel Tower", "Volcano", "Bees"]
    assert [q["passage"] for q in questions] == [1, 1, 2]      # dev questions only


def test_ingest_then_retrieve(folder):
    build(folder, Hash())
    hits = Retriever(folder)("Why do honey bees dance?", k=2)
    assert hits[0]["title"] == "Bees" and hits[0]["score"] > hits[1]["score"]


def test_score():
    ids = np.array([[5, 1, 2] + [90] * 7, [3, 4, 6] + [91] * 7, [7, 8, 9] + [92] * 7])
    s = score(ids, np.array([5, 6, 0]), ids)                   # ranks: 1, 3, not found
    assert s["hit@1"] == pytest.approx(1 / 3) and s["hit@5"] == pytest.approx(2 / 3)
    assert s["mrr"] == pytest.approx((1 + 1 / 3) / 3)


def test_ollama_request_and_errors():
    seen = {}

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))), path=self.path)
            missing = seen["model"] == "missing"
            self.send_response(404 if missing else 200)
            self.end_headers()
            self.wfile.write(json.dumps({"error": "model not found"} if missing else
                                        {"message": {"content": " In 1889 [1]. "}}).encode())

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    passages = [{"title": "Eiffel Tower", "text": "Finished in 1889."}]
    assert ask_ollama("When?", passages, "m", url) == "In 1889 [1]."
    assert seen["path"] == "/api/chat" and seen["stream"] is False
    assert seen["messages"][1]["content"] == build_prompt("When?", passages)
    with pytest.raises(SystemExit, match="ollama pull missing"):
        ask_ollama("When?", passages, "missing", url)
    server.shutdown()
    server.server_close()
    with pytest.raises(SystemExit, match="cannot reach Ollama"):
        ask_ollama("When?", passages, "m", url)
