"""Meaning-based ("semantic") search with Gemini embeddings.

Keyword search (BM25 in retrieval.py) only finds pages that use the same words as the
question, so "dorm" misses "residence hall" and "fix my heater" misses "work order".
Embeddings turn every chunk and every question into a vector of numbers that captures its
meaning; similar meanings get similar vectors even when the words differ.

- scripts/build_embeddings.py embeds every knowledge-base chunk once and saves
  data/kb/embeddings.npz (re-running it only embeds new or changed chunks).
- At question time one small API call embeds the question, and we compare it with every
  saved vector (a fast matrix multiply).

If there is no embeddings file, no API key, or the call fails, search silently falls back
to keyword-only, exactly like before.
"""
from __future__ import annotations

import hashlib
import logging
import os
from functools import lru_cache
from pathlib import Path

import httpx

logger = logging.getLogger("retrieverpath.embeddings")

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-embedding-2"
DIMENSIONS = 768
FILENAME = "embeddings.npz"


def embed_model() -> str:
    return os.getenv("EMBED_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def api_key() -> str:
    return (os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()


def enabled() -> bool:
    return os.getenv("SEMANTIC_SEARCH", "on").strip().lower() not in {"off", "0", "false", "no"}


def chunk_fingerprint(chunk: dict) -> str:
    """Changes whenever the chunk's text changes, so stale vectors are re-embedded."""
    raw = f"{chunk.get('chunk_id')}|{chunk.get('title', '')}|{chunk.get('text', '')}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _format(text: str, kind: str, title: str = "") -> str:
    # gemini-embedding-2 takes the task as a text prefix instead of a taskType field.
    if kind == "query":
        return f"task: search result | query: {text}"
    return f"title: {title or 'none'} | text: {text}"


def embed_texts(texts: list[str], kind: str = "document", titles: list[str] | None = None,
                key: str | None = None, model: str | None = None, client: httpx.Client | None = None,
                timeout: float = 60.0) -> list[list[float]]:
    """Embed up to 100 texts in one request. kind is "query" or "document"."""
    key = key or api_key()
    model = model or embed_model()
    if not key:
        raise RuntimeError("No Gemini API key for embeddings")
    titles = titles or [""] * len(texts)
    body = {"requests": [{"model": f"models/{model}",
                          "content": {"parts": [{"text": _format(t[:8000], kind, ti)}]},
                          "outputDimensionality": DIMENSIONS}
                         for t, ti in zip(texts, titles)]}
    url = f"{API_ROOT}/{model}:batchEmbedContents"
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    if client is None:
        with httpx.Client(timeout=timeout) as http:
            resp = http.post(url, headers=headers, json=body)
    else:
        resp = client.post(url, headers=headers, json=body)
    resp.raise_for_status()
    vectors = [row.get("values") or [] for row in resp.json().get("embeddings", [])]
    if len(vectors) != len(texts) or any(not v for v in vectors):
        raise RuntimeError("Embedding response was incomplete")
    return vectors


class SemanticIndex:
    """Vectors for the knowledge base, loaded from data/kb/embeddings.npz."""

    def __init__(self, ids, fingerprints, matrix):
        import numpy as np
        self.np = np
        self.row = {str(cid): i for i, cid in enumerate(ids)}
        self.fingerprints = list(fingerprints)
        matrix = matrix.astype("float32")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = matrix / norms

    @classmethod
    def load(cls, path: Path) -> "SemanticIndex | None":
        try:
            import numpy as np
            data = np.load(path, allow_pickle=False)
            return cls(data["ids"], data["fingerprints"], data["vectors"])
        except Exception as exc:  # missing numpy, corrupt file, ...
            logger.warning("Semantic index unavailable: %s", exc)
            return None

    def similarities(self, query_vector: list[float]) -> dict[str, float]:
        np = self.np
        q = np.asarray(query_vector, dtype="float32")
        norm = float(np.linalg.norm(q)) or 1.0
        scores = self.matrix @ (q / norm)
        return {cid: float(scores[i]) for cid, i in self.row.items()}


@lru_cache(maxsize=4)
def _load_index(path: str, mtime: float) -> SemanticIndex | None:
    return SemanticIndex.load(Path(path))


def current_index() -> SemanticIndex | None:
    if not enabled():
        return None
    from src.store import kb_directory
    folder = kb_directory()
    if folder is None:
        return None
    path = folder / FILENAME
    if not path.is_file():
        return None
    return _load_index(str(path), path.stat().st_mtime)


_QUERY_CACHE: dict[tuple[str, str], tuple[float, ...]] = {}


def _query_vector(question: str, model: str) -> tuple[float, ...] | None:
    """Embed the question (successes are cached; failures are retried once and never cached,
    so a short network blip doesn't turn off smart search for that question)."""
    key = (question, model)
    if key in _QUERY_CACHE:
        return _QUERY_CACHE[key]
    for attempt in range(2):
        try:
            vector = tuple(embed_texts([question], kind="query", model=model, timeout=15.0)[0])
            if len(_QUERY_CACHE) > 1000:
                _QUERY_CACHE.clear()
            _QUERY_CACHE[key] = vector
            return vector
        except Exception as exc:
            if attempt == 0:
                import time
                time.sleep(1.5)
                continue
            logger.warning("Question embedding failed, using keyword search only: %s", exc)
    return None


def semantic_scores(question: str) -> dict[str, float]:
    """chunk_id -> cosine similarity, or {} when semantic search is unavailable."""
    index = current_index()
    if index is None or not api_key():
        return {}
    vector = _query_vector(question.strip()[:2000], embed_model())
    if vector is None:
        return {}
    return index.similarities(list(vector))
