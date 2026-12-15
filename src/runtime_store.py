"""Small local database (SQLite, built into Python) for the answer cache, usage limits and logs.

Everything lives in data/runtime/ (ignored by git). Set RUNTIME_DIR to put it elsewhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_LOCK = threading.Lock()


def runtime_dir() -> Path:
    path = Path(os.getenv("RUNTIME_DIR", str(ROOT / "data" / "runtime"))).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(runtime_dir() / "retrieverpath.sqlite", timeout=10)
    con.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, created REAL, question TEXT, result TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS usage (day TEXT PRIMARY KEY, questions INTEGER)")
    return con


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


# ---------- answer cache ----------

def _normalize(question: str) -> str:
    q = re.sub(r"[^a-z0-9 ]+", " ", question.lower())
    return re.sub(r"\s+", " ", q).strip()


def cache_key(question: str, **settings) -> str:
    from src.store import kb_version
    blob = json.dumps({"q": _normalize(question), "kb": kb_version(), **settings}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def cache_enabled() -> bool:
    return _env_number("CACHE_TTL_DAYS", 7) > 0


def cache_get(key: str) -> dict | None:
    if not cache_enabled():
        return None
    ttl = _env_number("CACHE_TTL_DAYS", 7) * 86400
    with _LOCK, _connect() as con:
        row = con.execute("SELECT created, result FROM cache WHERE key = ?", (key,)).fetchone()
    if not row or time.time() - row[0] > ttl:
        return None
    try:
        return json.loads(row[1])
    except ValueError:
        return None


def cache_put(key: str, question: str, result: dict) -> None:
    if not cache_enabled():
        return
    keep = {k: v for k, v in result.items() if k != "stream"}
    with _LOCK, _connect() as con:
        con.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?)",
                    (key, time.time(), question[:500], json.dumps(keep, ensure_ascii=False, default=str)))


CACHEABLE_PATHS = {"hybrid: UMBC knowledge base + Gemini", "hybrid: Gemini web-grounded UMBC search",
                   "hybrid: general Gemini"}


def cacheable(result: dict) -> bool:
    """Only cache good, complete answers. Never news, live/time-sensitive answers, errors,
    fallbacks, or answers to step follow-ups."""
    return (result.get("status") == "answered" and not result.get("provider_error")
            and result.get("path") in CACHEABLE_PATHS)


def cache_clear() -> None:
    with _LOCK, _connect() as con:
        con.execute("DELETE FROM cache")


# ---------- usage limit (protects your API bill when the app is public) ----------

def daily_limit() -> int:
    return int(_env_number("DAILY_QUESTION_LIMIT", 0))


def questions_today() -> int:
    with _LOCK, _connect() as con:
        row = con.execute("SELECT questions FROM usage WHERE day = ?", (date.today().isoformat(),)).fetchone()
    return int(row[0]) if row else 0


def count_question() -> None:
    with _LOCK, _connect() as con:
        con.execute("INSERT INTO usage VALUES (?, 1) ON CONFLICT(day) DO UPDATE SET questions = questions + 1",
                    (date.today().isoformat(),))


def over_daily_limit() -> bool:
    limit = daily_limit()
    return limit > 0 and questions_today() >= limit


# ---------- logs for improving the bot ----------

def _append(filename: str, record: dict) -> None:
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
    with _LOCK, (runtime_dir() / filename).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_feedback(question: str, answer: str, rating: str, path: str | None, sources: list[dict]) -> None:
    _append("feedback.jsonl", {"rating": rating, "question": question[:1000], "answer": answer[:1500],
                               "path": path, "sources": [s.get("url") for s in sources or []][:8]})


def is_unanswered(result: dict) -> bool:
    path = str(result.get("path", ""))
    return (result.get("status") in {"unsupported", "error", "unavailable"} or "unverified" in path
            or "failed" in path or "non-official" in path)


def log_unanswered(question: str, result: dict) -> None:
    _append("unanswered.jsonl", {"question": question[:1000], "status": result.get("status"),
                                 "path": result.get("path"), "error": result.get("provider_error")})


def read_log(filename: str) -> list[dict]:
    path = runtime_dir() / filename
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows
