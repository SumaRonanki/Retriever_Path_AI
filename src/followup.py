"""Understand follow-up questions ("what about grad students?", "how much does it cost?").

Search only sees the words of the latest message, so a follow-up on its own finds the wrong
pages. If the message looks like a follow-up, we rewrite it as a standalone question using
the conversation (one short Gemini call), and search for that instead.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger("retrieverpath.followup")

_FOLLOWUP = re.compile(
    r"^\s*(and|also|but|so|what about|how about|same for|what if|then|ok(ay)?|and if|is that|does that|"
    r"can they|can i also|why|where is (it|that)|when is (it|that)|how much|how long)\b"
    r"|\b(it|its|it's|that|this|those|these|they|them|there|he|she|the same|that one|this one|above|"
    r"you mentioned|you said|previous|earlier|instead)\b", re.I)


def _last_user_message(conversation: list[dict] | None) -> str | None:
    for row in reversed(conversation or []):
        if row.get("role") == "user" and str(row.get("content", "")).strip():
            return str(row["content"])
    return None


def looks_like_followup(question: str, conversation: list[dict] | None) -> bool:
    if not _last_user_message(conversation):
        return False
    words = re.findall(r"[a-zA-Z0-9']+", question)
    if len(words) > 25:
        return False  # long questions are self-contained
    return bool(_FOLLOWUP.search(question)) or len(words) <= 4


def standalone_question(question: str, conversation: list[dict] | None, adapter=None) -> str:
    """Return the question rewritten to stand on its own (or unchanged if it already does)."""
    if not looks_like_followup(question, conversation):
        return question
    if adapter is not None and getattr(adapter, "configured", False) and hasattr(adapter, "rewrite_followup"):
        try:
            return adapter.rewrite_followup(question, conversation)
        except Exception as exc:  # never block an answer on the rewrite
            logger.warning("Follow-up rewrite failed: %s", exc)
    # No model: search with the previous question's words too.
    return f"{question} ({_last_user_message(conversation)[:300]})"
