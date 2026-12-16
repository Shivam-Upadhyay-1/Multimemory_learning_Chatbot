"""Embeddings (TRD §IV.5). Local sentence-transformers replaces Ollama's nomic-embed-text.

Every vector is stamped with `model_name` (NFR9); changing the model means a reindex from SQLite.
Vectors are L2-normalised, so dot product == cosine.
"""
from __future__ import annotations

import hashlib
import re
import threading
from typing import Optional, Protocol

import numpy as np

from .store_sqlite import SQLiteStore, content_hash


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_docs(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model: str, query_prefix: str = "", doc_prefix: str = "", batch_size: int = 32,
                 cache: Optional[SQLiteStore] = None):
        from sentence_transformers import SentenceTransformer  # heavy import, lazy

        self._model = SentenceTransformer(model, device="cpu")
        self.model_name = model
        get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self.qp, self.dp, self.bs = query_prefix, doc_prefix, batch_size
        self.cache = cache
        self._lock = threading.Lock()
        self._qcache: dict[str, np.ndarray] = {}

    def for_store(self, cache: Optional[SQLiteStore]) -> "SentenceTransformerEmbedder":
        """The same loaded model with its own embedding cache (one per user's store: no text or vector of one user
        is ever cached in another user's database)."""
        twin = object.__new__(SentenceTransformerEmbedder)
        twin.__dict__.update(self.__dict__)
        twin.cache, twin._qcache = cache, {}
        return twin

    def _encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            v = self._model.encode(texts, batch_size=self.bs, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)
        return v.astype(np.float32)

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        full = [self.dp + t for t in texts]
        hashes = [content_hash(t) for t in full]
        cached = self.cache.cache_get(list(set(hashes)), self.model_name) if self.cache else {}
        missing = [i for i, h in enumerate(hashes) if h not in cached]
        if missing:
            fresh = self._encode([full[i] for i in missing])
            new = {hashes[i]: fresh[j] for j, i in enumerate(missing)}
            if self.cache:
                self.cache.cache_put(new, self.model_name)
            cached.update(new)
        return np.stack([cached[h] for h in hashes])

    def embed_query(self, text: str) -> np.ndarray:
        if text not in self._qcache:
            if len(self._qcache) > 512:
                self._qcache.clear()
            self._qcache[text] = self._encode([self.qp + text])[0]
        return self._qcache[text]


_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("a an the is are was were be been i you we my your our me to of in on at for and or it this that "
            "what which who do did does have has had with about from by as".split())


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder for offline tests (no model download)."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.model_name = f"hash-bow-{dim}"

    def for_store(self, cache=None) -> "HashEmbedder":
        return self                                  # stateless, nothing cached

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = [t for t in _WORD.findall(text.lower()) if t not in _STOP]
        for t in toks:
            stem = t[:-1] if t.endswith("s") and len(t) > 3 else t
            h = int(hashlib.md5(stem.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def build_embedder(settings, store: Optional[SQLiteStore] = None) -> Embedder:
    e = settings.embedding
    if e.backend == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(e.model, e.query_prefix, e.doc_prefix, e.batch_size, cache=store)
