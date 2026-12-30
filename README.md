# vecsearch

[![CI](https://github.com/page14/vecsearch/actions/workflows/ci.yml/badge.svg)](https://github.com/page14/vecsearch/actions/workflows/ci.yml)

A vector search engine in C: an HNSW index with SIMD distances, Python bindings, a web service and a question-answering demo.

On 20,958 Wikipedia paragraphs it puts the right paragraph in the top 5 for **77.6%** of questions, against 78.5% for exact search, 77.7% for hnswlib and 77.8% for FAISS.

**[Read the full report](https://page14.github.io/vecsearch/)**

![Recall against queries per second for vecsearch and hnswlib](bench/recall_qps.png)

*20,000 random 128-dimension vectors, M = 16, one thread. Further right is more accurate, higher is faster.*

## Quick start

Needs Linux or WSL, gcc and Python 3.

```bash
git clone https://github.com/page14/vecsearch && cd vecsearch
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make && make test && make pytest
```

```python
# run with PYTHONPATH=python
import numpy as np
from vecsearch import Index

idx = Index(dim=128, metric="cosine")
idx.add(np.random.rand(10_000, 128))
ids, distances = idx.search(np.random.rand(128), k=10, ef=64)

idx.delete(ids[0])
idx.save("my.vsi")
same = Index.load("my.vsi")        # opened with mmap, read-only
```

## Ask Wikipedia a question

This embeds the paragraphs, searches them with vecsearch, and has a local model answer from what it found. The answers need [Ollama](https://ollama.com).

```bash
pip install -r requirements-rag.txt
PYTHONPATH=python:. python3 -m rag.ingest     # about 125 MB of downloads, then a few minutes
PYTHONPATH=python:. python3 -m rag.eval       # the table below
ollama pull llama3.2:3b
PYTHONPATH=python:. python3 -m rag.answer "What instrument did Chopin play?"
```

Leave out the question to keep asking. Real replies from Llama 3.2 3B, with the paragraph it cited in brackets:

| Question | Answer |
| --- | --- |
| What instrument did Chopin play? | Chopin played the piano. [2] |
| What did Beyonce release in 2003? | Beyoncé released her debut album, Dangerously in Love, in 2003. [5] |
| What is the best pizza in Hamilton? | I couldn't find any information about Hamilton in the provided passages. |

## Results

Measured on a 20-thread PC running Ubuntu under WSL2.

**Finding the right paragraph** (SQuAD, 1,000 questions, `ef` = 64, one thread):

| Index | Right paragraph in top 5 | Recall@10 vs exact | Median search |
| --- | --- | --- | --- |
| Exact (NumPy) | 78.5% | 100% | 0.253 ms |
| **vecsearch** | **77.6%** | **99.1%** | **0.110 ms** |
| hnswlib | 77.7% | 99.0% | 0.090 ms |
| FAISS | 77.8% | 99.0% | 0.087 ms |

**What SIMD and memory reuse bought** (one thread, same recall before and after):

| | Before | After | |
| --- | --- | --- | --- |
| Exact search, 100k vectors | 195 queries/s | 409 queries/s | 2.1× |
| HNSW build, 20k vectors | 8.10 s | 3.37 s | 2.4× |
| HNSW search, `ef` = 10 | 29,342 queries/s | 87,805 queries/s | 3.0× |
| HNSW search, `ef` = 320 | 2,126 queries/s | 3,929 queries/s | 1.8× |

## How it fits together

```
rag/       questions -> embeddings -> search -> answer from a local model
service/   FastAPI: string ids, metadata filters, deletes; SQLite beside the index
python/    ctypes bindings, NumPy in and out
src/       C core: HNSW, exact index, SIMD kernels, locking, save and load
```

## Design decisions

- **Level 0 is one block of memory.** Nearly all links live there and every search ends there, so it is laid out for the cache.
- **Links are chosen for direction, not only distance.** Linking just the nearest nodes can split clustered data into islands.
- **Deleted vectors stay in the graph.** Searches can still pass through them, but they are never returned.
- **Narrow filters switch to an exact scan.** Under 2% of vectors allowed, it checks only those. The 2% is a rule of thumb, not tuned.
- **The lock lets waiting writers go first.** With the default Linux lock, steady searches blocked an insert forever.
- **Files are checked before use.** Loading rejects truncated or corrupt files, and saving writes a temporary file and renames it.

## Testing

12 C test programs and 23 Python tests, run by GitHub Actions on every push along with AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer.

```bash
make test      # C tests
make asan      # memory errors and undefined behavior
make tsan      # data races
make pytest    # Python bindings, service and demo
```

## Limitations

- Searches take about 20 to 25% longer than hnswlib and FAISS on the Wikipedia data at `ef` = 64.
- Building is 1.6× slower than hnswlib at M = 32 (8.95 s against 5.52 s), and uses one thread.
- The web service handled 243 requests/s at 8 concurrent clients and 112 at 32. It runs as a single Python process.
- Vectors added since the last snapshot are lost if the service crashes.
- Tested up to 100,000 vectors, not millions.

## Credits

The HNSW algorithm is from [Malkov and Yashunin](https://arxiv.org/abs/1603.09320). The paragraphs and questions are from [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0).
