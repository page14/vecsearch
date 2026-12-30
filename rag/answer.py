"""Ask a question: retrieve paragraphs with vecsearch, then let a local model answer from them.

    PYTHONPATH=python:. python3 -m rag.answer "When was the Eiffel Tower built?"
    PYTHONPATH=python:. python3 -m rag.answer            # keeps asking for questions

Needs Ollama running with the model pulled (ollama pull llama3.2:3b). --no-llm shows only
the retrieved paragraphs.
"""
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from rag.embed import EMBEDDERS
from vecsearch import Index

SYSTEM = ("Answer the question directly, in your own words, using only the numbered passages. Do not just quote a passage. Cite the passage you used "
          "like [1]. If the passages do not contain the answer, say you could not find it. "
          "Keep it to one or two sentences.")


class Retriever:
    def __init__(self, folder="data/rag", embedder=None):
        folder = Path(folder)
        if not (folder / "index.vsi").exists():
            raise SystemExit("no index yet: run  PYTHONPATH=python:. python3 -m rag.ingest")
        saved = json.loads((folder / "passages.json").read_text(encoding="utf-8"))
        self.passages = saved["passages"]
        self.index = Index.load(folder / "index.vsi")
        # Questions must be embedded by the same model as the paragraphs.
        self.embed = embedder or EMBEDDERS[saved["embedder"]]()

    def __call__(self, question, k=5, ef=64):
        """The k closest paragraphs: [{"title", "text", "score"}], best first (score 1 = identical)."""
        ids, dists = self.index.search(self.embed([question])[0], k=k, ef=ef, threads=1)
        return [{**self.passages[i], "score": 1.0 - float(d)} for i, d in zip(ids, dists) if i >= 0]


def build_prompt(question, passages):
    blocks = [f"[{i}] {p['title']}: {p['text']}" for i, p in enumerate(passages, 1)]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def ask_ollama(question, passages, model, url):
    body = {"model": model, "stream": False, "options": {"temperature": 0, "num_ctx": 4096},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": build_prompt(question, passages)}]}
    req = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["message"]["content"].strip()
    except urllib.error.HTTPError as e:              # e.g. the model was never pulled
        raise SystemExit(f"Ollama error {e.code}: {e.read().decode(errors='replace')}\n"
                         f"Try: ollama pull {model}")
    except urllib.error.URLError as e:
        raise SystemExit(f"cannot reach Ollama at {url} ({e.reason}). Is it running? Try: ollama serve")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--data", default="data/rag")
    ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    retrieve = Retriever(args.data)

    def answer(question):
        t0 = time.perf_counter()
        found = retrieve(question, k=args.k)
        t1 = time.perf_counter()
        if not args.no_llm:
            print("\n" + ask_ollama(question, found, args.model, args.url))
        t2 = time.perf_counter()
        print("\nPassages:")
        for i, p in enumerate(found, 1):
            print(f"  [{i}] {p['score']:.3f}  {p['title']}: {p['text'][:110]}...")
        print(f"\nretrieval {(t1 - t0) * 1000:.0f} ms" +
              ("" if args.no_llm else f", answer {t2 - t1:.1f} s ({args.model})"))

    if args.question:
        answer(args.question)
        return
    while True:
        try:
            question = input("\nQuestion (Enter to quit): ").strip()
        except EOFError:
            return
        if not question:
            return
        answer(question)


if __name__ == "__main__":
    main()
