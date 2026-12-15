"""Read both the existing RetrieverPath corpus and bundled, cited examples.

No network calls; sources are local snapshots that can become outdated.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def kb_directory() -> Path | None:
    """Folder written by scripts/build_kb.py and scripts/fetch_reddit.py (any *_chunks.json / *_resources.json pair in it is loaded).

    Set RETRIEVER_KB_DIR to another folder, or to "off" to use only the bundled examples.
    """
    value = os.getenv("RETRIEVER_KB_DIR", str(ROOT / "data" / "kb"))
    if value.strip().lower() in {"", "off", "none", "0"}:
        return None
    path = Path(value).expanduser().resolve()
    return path if path.is_dir() else None


def _kb_files(suffix: str) -> tuple[tuple[str, float], ...]:
    folder = kb_directory()
    if folder is None:
        return ()
    return tuple((str(p), p.stat().st_mtime) for p in sorted(folder.glob(f"*_{suffix}.json")))


@lru_cache(maxsize=8)
def _read_kb(files: tuple[tuple[str, float], ...]) -> list:
    rows = []
    for path, _mtime in files:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        except (ValueError, OSError):
            continue
        rows.extend(payload if isinstance(payload, list) else [])
    return rows


def data_directories() -> list[Path]:
    values = [os.getenv("RETRIEVER_DATA_DIR", ""), str(ROOT / "data"), str(ROOT)]
    return list(dict.fromkeys(Path(v).expanduser().resolve() for v in values if v))


def read_json(filename: str, default=None):
    for root in data_directories():
        path = root / filename
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8-sig"))
            except (ValueError, OSError) as exc:
                raise ValueError(f"Could not load {path}: {exc}") from exc
    return default


def _resource_list(payload):
    if isinstance(payload, dict):
        payload = payload.get("resources", payload.get("sources", payload))
        if isinstance(payload, dict):
            return [dict(value, resource_id=value.get("resource_id", key))
                    for key, value in payload.items() if isinstance(value, dict)]
    return payload if isinstance(payload, list) else []


def load_resources() -> dict:
    resources = {}
    # Built-in examples provide a basic, independently testable corpus.
    for filename in ("sources.json", "resources.json", "source_registry.json", "resources_registry.json", "official_sources.json"):
        for source in _resource_list(read_json(filename, [])):
            if not isinstance(source, dict):
                continue
            source_id = source.get("resource_id") or source.get("id")
            if not source_id:
                continue
            resources[str(source_id)] = {**source, "resource_id": str(source_id)}
    # Scraped knowledge base (umbc.edu pages from build_kb.py + r/UMBC threads from fetch_reddit.py).
    for source in _read_kb(_kb_files("resources")):
        if isinstance(source, dict) and source.get("resource_id") and source["resource_id"] not in resources:
            resources[str(source["resource_id"])] = source
    return resources


def _chunk_list(payload):
    if isinstance(payload, dict):
        payload = payload.get("chunks", payload.get("documents", []))
    return payload if isinstance(payload, list) else []


def load_chunks() -> list[dict]:
    chunks = []
    for filename in ("chunks.json", "source_chunks.json", "processed/chunks.json", "knowledge_chunks.json"):
        for i, chunk in enumerate(_chunk_list(read_json(filename, []))):
            if not isinstance(chunk, dict):
                continue
            text = chunk.get("text") or chunk.get("content") or chunk.get("page_content")
            if not text:
                continue
            chunks.append({**chunk, "text": str(text), "resource_id": str(chunk.get("resource_id", chunk.get("source_id", ""))),
                           "chunk_id": str(chunk.get("chunk_id") or chunk.get("id") or f"{filename}:{i}")})
    for chunk in _read_kb(_kb_files("chunks")):
        if isinstance(chunk, dict) and chunk.get("text") and chunk.get("resource_id"):
            chunks.append(chunk)
    resources = load_resources()
    present = {c["resource_id"] for c in chunks}
    for rid, source in resources.items():
        if rid in present:
            continue
        full_text = source.get("text") or source.get("content") or source.get("excerpt")
        if not full_text:
            continue
        if isinstance(full_text, list):
            full_text = "\n".join(str(p) for p in full_text)
        chunks.append({"chunk_id": f"{rid}:source", "resource_id": rid,
                       "title": source.get("title", rid), "text": str(full_text), "service_id": source.get("service_id")})
    return chunks


def kb_version() -> str:
    """Changes whenever the knowledge base files change (used to expire cached answers)."""
    folder = kb_directory()
    if folder is None:
        return "bundled"
    stamps = [f"{p.name}:{p.stat().st_mtime:.0f}" for p in sorted(folder.glob("*.json*")) + sorted(folder.glob("*.npz"))]
    import hashlib
    return hashlib.sha1("|".join(stamps).encode()).hexdigest()[:12] if stamps else "empty"


def source_date(resource: dict) -> str | None:
    """When a saved page was fetched (YYYY-MM-DD), if known."""
    for key in ("verified_against_official_site", "fetched", "posted"):
        value = str(resource.get(key) or "")[:10]
        if len(value) == 10 and value[4] == "-":
            return value
    return None
