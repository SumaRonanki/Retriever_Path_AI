"""Dependency-free BM25 retrieval over the local UMBC knowledge base.

The index is built once per corpus and cached, so tens of thousands of scraped
chunks can be searched in milliseconds.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from src.router import STOP, TOKEN_NORMALIZE

K1, B = 1.4, 0.75


def _stem(word: str) -> str:
    word = TOKEN_NORMALIZE.get(word, word)
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def terms(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+(?:/[0-9]+)?", str(text).lower())
    return [_stem(w) for w in raw if w not in STOP]


class Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.tf: list[Counter] = []
        self.lengths: list[int] = []
        df: Counter = Counter()
        for c in chunks:
            words = terms(c.get("text", "")) + terms(c.get("title", "")) * 2
            counts = Counter(words)
            self.tf.append(counts)
            self.lengths.append(len(words))
            df.update(counts.keys())
        n = max(1, len(chunks))
        self.avg = sum(self.lengths) / n if chunks else 1.0
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, counts in enumerate(self.tf):
            for w in counts:
                self.postings.setdefault(w, []).append(i)

    def search(self, question: str, allowed=None) -> list[tuple[float, float, int]]:
        """Return (bm25 score, fraction of query terms matched, chunk index)."""
        query = list(dict.fromkeys(terms(question)))
        if not query:
            return []
        scores: dict[int, float] = {}
        matched: Counter = Counter()
        for w in query:
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i in self.postings[w]:
                if allowed is not None and i not in allowed:
                    continue
                f = self.tf[i][w]
                denom = f + K1 * (1 - B + B * self.lengths[i] / self.avg)
                scores[i] = scores.get(i, 0.0) + idf * f * (K1 + 1) / denom
                matched[i] += 1
        return [(s, matched[i] / len(query), i, matched[i]) for i, s in scores.items()]


_CACHE: dict[int, Index] = {}


def _index_for(chunks: list[dict]) -> Index:
    key = hash(tuple(str(c.get("chunk_id", i)) + str(len(c.get("text", ""))) for i, c in enumerate(chunks)))
    if key not in _CACHE:
        if len(_CACHE) > 4:
            _CACHE.clear()
        _CACHE[key] = Index(chunks)
    return _CACHE[key]


def retrieve(question, k=5, chunks=None, service_ids=None, resource_ids=None,
             boost_service_ids=None, source_kind=None, semantic=None):
    """Top-k chunks for a question.

    service_ids / resource_ids: hard filters (legacy routing behaviour).
    boost_service_ids: soft preference for routed services.
    source_kind: "official" (umbc.edu pages) or "community" (r/UMBC threads only).
    semantic: chunk_id -> similarity from src.embeddings (computed automatically when None;
    pass {} to force keyword-only search).
    """
    corpus = chunks or []
    if not corpus:
        return []
    index = _index_for(corpus)

    def keep(c):
        if service_ids and c.get("service_id") not in service_ids:
            return False
        if resource_ids and c.get("resource_id") not in resource_ids:
            return False
        if source_kind == "community":
            return c.get("source_kind") == "community"
        if source_kind == "official":
            return c.get("source_kind") != "community"
        return True

    allowed = {i for i, c in enumerate(corpus) if keep(c)}
    if not allowed and service_ids:
        # Unknown legacy service names should not hide valid evidence.
        return retrieve(question, k, corpus, None, resource_ids, boost_service_ids, source_kind, semantic)
    hits = index.search(question, allowed)
    boost = set(boost_service_ids or [])
    ranked = []
    for score, coverage, i, n_matched in hits:
        chunk = corpus[i]
        # Coverage rewards chunks that mention most of the question's words.
        final = score * (0.5 + coverage)
        if boost and chunk.get("service_id") in boost:
            final *= 1.25
        ranked.append((final, coverage, i, n_matched))
    ranked.sort(reverse=True)

    if semantic is None:
        from src.embeddings import semantic_scores
        semantic = semantic_scores(question)
    if semantic:
        # Hybrid search: merge keyword ranking and meaning ranking (reciprocal rank fusion),
        # so a page that uses different words than the question can still be found.
        by_id = {str(c.get("chunk_id")): i for i, c in enumerate(corpus) if i in allowed}
        sem_ranked = sorted(((sim, by_id[cid]) for cid, sim in semantic.items() if cid in by_id),
                            reverse=True)[:40]
        keyword_info = {i: (coverage, n_matched) for _, coverage, i, n_matched in ranked}
        fused: dict[int, float] = {}
        for rank, (_, _, i, _) in enumerate(ranked[:40]):
            fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
        for rank, (_, i) in enumerate(sem_ranked):
            fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
        ranked = []
        for i, f in fused.items():
            if boost and corpus[i].get("service_id") in boost:
                f *= 1.1
            coverage, n_matched = keyword_info.get(i, (0.0, 0))
            ranked.append((f, coverage, i, n_matched))
        ranked.sort(reverse=True)

    out, per_resource = [], Counter()
    for final, coverage, i, n_matched in ranked:
        chunk = corpus[i]
        rid = chunk.get("resource_id")
        if per_resource[rid] >= 2:  # keep results diverse
            continue
        per_resource[rid] += 1
        row = {**chunk, "score": round(final, 4), "coverage": round(coverage, 3), "matched": n_matched}
        sim = (semantic or {}).get(str(chunk.get("chunk_id")))
        if sim is not None:
            row["similarity"] = round(sim, 4)
        out.append(row)
        if len(out) >= k:
            break
    return out


def is_relevant(row: dict, best_similarity: float | None = None) -> bool:
    """Is a retrieved chunk real evidence, not a one-word coincidence?

    Keyword hits need most of the question's words; semantic hits need a similarity close
    to the best one found and above an absolute floor (SEMANTIC_MIN_SIMILARITY, default 0.6).
    """
    import os
    if row.get("coverage", 0) >= 0.5 or row.get("matched", 0) >= 4:
        return True
    sim = row.get("similarity")
    if sim is None:
        return False
    try:
        floor = float(os.getenv("SEMANTIC_MIN_SIMILARITY", "0.6"))
    except ValueError:
        floor = 0.6
    top = best_similarity if best_similarity is not None else sim
    return sim >= floor and sim >= top - 0.08
