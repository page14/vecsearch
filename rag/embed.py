"""Turn text into unit-length vectors.

"minilm" is the real model: all-MiniLM-L6-v2 (384 dimensions), run on the CPU by fastembed.
"hash" is a crude word-matching stand-in with no download, for tests only.
"""
import re
import zlib
from pathlib import Path

import numpy as np


def _unit(a):
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


class MiniLM:
    name = "minilm"

    def __init__(self):
        try:
            from fastembed import TextEmbedding
        except ImportError:
            raise SystemExit("fastembed is missing: pip install -r requirements-rag.txt")
        # The default cache is in /tmp, which is emptied on restart; keep the 90 MB model instead.
        self._model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2",
                                    cache_dir=str(Path.home() / ".cache" / "vecsearch"))

    def __call__(self, texts, progress=False):
        out = []
        for i, v in enumerate(self._model.embed(list(texts), batch_size=64), 1):
            out.append(v)
            if progress and i % 1000 == 0:
                print(f"  embedded {i}/{len(texts)}", flush=True)
        return _unit(out)


class Hash:
    """Each word adds a fixed pseudo-random direction, so texts sharing words are close."""
    name = "hash"
    dim = 384

    def __init__(self):
        self._words = {}

    def _word(self, w):
        if w not in self._words:
            self._words[w] = np.random.default_rng(zlib.crc32(w.encode())).standard_normal(self.dim)
        return self._words[w]

    def __call__(self, texts, progress=False):
        rows = []
        for t in texts:
            words = [w for w in set(re.findall(r"[a-z0-9]+", t.lower())) if len(w) > 3]
            rows.append(np.sum([self._word(w) for w in words], axis=0) if words else np.zeros(self.dim))
        return _unit(rows)


EMBEDDERS = {"minilm": MiniLM, "hash": Hash}
