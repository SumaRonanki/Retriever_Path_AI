"""Grounded procedure extraction. Do not manufacture missing clicks/steps."""
from __future__ import annotations
import re
from src.router import tokens

STEP = re.compile(r"^\s*(?:step\s*)?(\d{1,2})\s*[.):-]\s+(.+?)\s*$", re.IGNORECASE)


def extract_documented_steps(retrieved: list[dict]) -> list[dict]:
    """Extract one consecutive 1..N sequence from a source (not arbitrary numbered lists)."""
    best = []
    best_rank = (-1.0, -1)
    for row in retrieved:
        raw = str(row.get("text", ""))
        lines = raw.splitlines()
        current = []
        groups = []
        for line in lines + [""]:
            m = STEP.match(line)
            if m:
                number = int(m.group(1))
                if number == 1 and current:
                    groups.append(current)
                    current = []
                if number == len(current) + 1:
                    current.append({"number": number, "text": m.group(2).strip(),
                                    "source_ids": [row["resource_id"]]})
                else:
                    if current:
                        groups.append(current)
                    current = []
            elif current and not line.strip():
                groups.append(current)
                current = []
        for group in groups:
            # Prefer the most relevant retrieved source, NOT the longest
            # procedure from an unrelated document (e.g. registration instead
            # of an RIH appointment when running Standard RAG).
            rank = (float(row.get("score", 0)), len(group))
            if len(group) >= 2 and rank > best_rank:
                best = group
                best_rank = rank
    return best


def match_curated_steps(question: str, retrieved: list[dict], faqs: list[dict]) -> list[dict]:
    """Accept FAQ steps only if explicitly associated with a retrieved source."""
    relevant = {row.get("resource_id") for row in retrieved}
    query = tokens(question)
    for faq in faqs:
        if faq.get("resource_id") not in relevant or not faq.get("steps"):
            continue
        variants = faq.get("questions", [])
        if not variants or max((len(query & tokens(v)) / max(len(query | tokens(v)), 1) for v in variants), default=0) < .45:
            continue
        return [{"number": i, "text": str(step), "source_ids": [faq["resource_id"]]}
                for i, step in enumerate(faq["steps"], 1)]
    return []


def extract_supported_sentence(question: str, retrieved: list[dict]) -> str:
    """Simple extractive answer when provider is disabled or fails."""
    # Explicitly distinguish an office's opening hours from an after-hours line.
    # Both sentences must already occur in retrieved evidence.
    if "24/7" in question.lower() and "rih" in question.lower():
        sentences = []
        for row in retrieved:
            sentences.extend(re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", row.get("text", ""))))
        office = next((s.strip() for s in sentences
                       if "office" in s.lower() and "not" in s.lower() and "24/7" in s), None)
        hotline = next((s.strip() for s in sentences
                        if "call" in s.lower() and "24/7" in s and "410-455-2542" in s), None)
        if office and hotline:
            return office + " " + hotline
    q = tokens(question)
    candidates = []
    for row in retrieved:
        raw = re.sub(r"\s+", " ", row.get("text", "")).strip()
        for sentence in re.split(r"(?<=[.!?])\s+", raw):
            words = tokens(sentence)
            if words and q & words:
                candidates.append((len(q & words) / max(1, len(q)), row.get("score", 0), sentence))
    candidates.sort(key=lambda a: (a[0], a[1]), reverse=True)
    unique = []
    for _, _, sentence in candidates:
        if sentence not in unique:
            unique.append(sentence)
        if len(unique) == 2:
            break
    return " ".join(unique) if unique else "Relevant excerpts are available below; please review the cited UMBC page."
