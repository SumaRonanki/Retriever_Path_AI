"""Retrieval and generation orchestration with supported procedural steps."""
from __future__ import annotations

import os
import time
import re
from typing import Any
from src.model import ProviderError
from src.router import route
from src.retrieval import is_relevant, retrieve
from src.store import load_chunks, load_resources, read_json, source_date
from src.procedures import extract_documented_steps, extract_supported_sentence, match_curated_steps


def result_base(started, question, routed, path, **fields):
    return {"status": "answered", "answer": "", "steps": [], "sources": [], "retrieved": [],
            "route": routed, "path": path, "mode": "source excerpts",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1), **fields}


def _source_cards(resource_ids, resources):
    seen = set()
    cards = []
    for rid in resource_ids:
        if rid in seen:
            continue
        seen.add(rid)
        item = resources.get(rid, {})
        if not item:
            continue
        cards.append({"resource_id": rid, "title": item.get("title") or rid,
                      "url": item.get("final_url") or item.get("url"),
                      "review_status": item.get("human_review_status", "unreviewed"),
                      "provenance_type": item.get("provenance_type", "source_excerpt"),
                      "community": item.get("provenance_type") == "community_reddit",
                      "saved_on": source_date(item)})
    return cards


def _is_procedure(question):
    return bool(re.search(r"\b(how (?:do|can|should) i|walk me through|steps?|process|apply|register|replace|submit|sign up|make an appointment)\b", question.lower()))


def _privacy_question(question):
    q = question.lower()
    # Only block requests to READ a private record ("what is my GPA?"), not questions that
    # merely mention one ("would a W affect my GPA?").
    return bool(re.search(
        r"\b(show|tell|check|access|view|look up|pull up|get|what(?:'s| is| are| was| were)?)\s+(?:me\s+)?(?:my|mine)\s+"
        r"(?:current\s+|final\s+|official\s+)?(grades?|gpa|transcript|account balance|balance|financial aid award|"
        r"class schedule|schedule|medical records?|health records?|social security number|ssn)\b", q))


def _followup(question, context, started):
    if not context or not context.get("procedure_steps"):
        return None
    q = question.lower().strip()
    steps = context["procedure_steps"]
    chosen = None
    if re.search(r"\b(next step|next documented navigation step)\b", q):
        number = int(context.get("active_step") or 0) + 1
        chosen = next((s for s in steps if s.get("number") == number), None)
    elif re.search(r"\b(explain step|step number)\s*(\d+)\b", q):
        number = int(re.search(r"\b(?:explain step|step number)\s*(\d+)\b", q).group(1))
        chosen = next((s for s in steps if s.get("number") == number), None)
    elif "walk me through" in q:
        chosen = steps[0]
    else:
        return None
    if chosen:
        return result_base(started, question, {}, "conversation: documented steps", status="answered",
                           answer=f"Step {chosen['number']}: {chosen['text']}", steps=[chosen],
                           sources=context.get("procedure_sources", []), mode="previously cited procedure")
    return result_base(started, question, {}, "conversation: end of steps", status="answered",
                       answer="There are no more documented steps in the sources I used. Check the official link for any additional actions.",
                       sources=context.get("procedure_sources", []))


def _relevant(rows):
    best = max((row["similarity"] for row in rows if "similarity" in row), default=None)
    return [row for row in rows if is_relevant(row, best)]


def _retrieve_best(query, chunks, boost, generator=None):
    """Find the best evidence for a question.

    Without Gemini: one hybrid (keyword + meaning) search, as before.
    With Gemini (when the adapter supports it):
      1. extra search phrasings using UMBC's official terms (multi-query),
      2. a wide candidate pool from all phrasings,
      3. Gemini reads the candidates and keeps only the ones that answer the question (reranking),
      4. each kept excerpt is widened with the text around it on the same page.
    """
    notes = {}
    k = 10 if len(query) > 300 else 6
    queries = [query]
    smart = os.getenv("SMART_RETRIEVAL", "on").strip().lower() not in {"off", "0", "false", "no"}
    if not smart:
        generator = None  # keep the plain hybrid search (faster, fewer API calls)
    if generator is not None and hasattr(generator, "search_queries") and len(query) <= 600:
        try:
            queries += [q for q in generator.search_queries(query) if q.lower() != query.lower()]
            notes["kb_search_queries"] = queries[1:]
        except Exception as exc:  # never block an answer on a helper call
            notes["search_queries_error"] = type(exc).__name__
    wide = generator is not None and hasattr(generator, "rerank")
    pool: dict[str, dict] = {}
    for qi, q in enumerate(queries):
        rows = _relevant(retrieve(q, k=16 if wide else k, chunks=chunks, boost_service_ids=boost, source_kind="official"))
        for rank, row in enumerate(rows):
            cid = str(row.get("chunk_id"))
            entry = pool.setdefault(cid, {**row, "_fused": 0.0})
            entry["_fused"] += 1.0 / (60 + rank) * (1.0 if qi == 0 else 0.8)
            for key in ("coverage", "matched", "similarity"):
                if row.get(key) is not None and (entry.get(key) is None or row[key] > entry[key]):
                    entry[key] = row[key]
    official = sorted(pool.values(), key=lambda r: r["_fused"], reverse=True)
    community = retrieve(query, k=2, chunks=chunks, source_kind="community")
    best_c = max((row["similarity"] for row in community if "similarity" in row), default=None)
    community = [row for row in community
                 if row.get("coverage", 0) >= 0.5 or (row.get("similarity") is not None and is_relevant(
                     {**row, "coverage": 0, "matched": 0}, best_c))]
    if wide and official:
        candidates = official[:20] + community
        try:
            keep = generator.rerank(query, candidates, keep=k)
            by_id = {str(r.get("chunk_id")): r for r in candidates}
            reranked = [by_id[cid] for cid in keep if cid in by_id]
            notes["reranked"] = True
            strong = [r for r in official[:3] if r.get("coverage", 0) >= 0.75 or (r.get("similarity") or 0) >= 0.7]
            if not reranked and strong:
                # The reranker can be over-strict; strong keyword/meaning matches still go to the
                # answer model, which says "not answerable" itself if they don't fit.
                reranked = strong
                notes["rerank_overruled"] = True
            found = reranked
        except Exception as exc:
            notes["rerank_error"] = type(exc).__name__
            found = official[:k] + community
    else:
        found = official[:k] + community
    for row in found:
        row.pop("_fused", None)
    if wide:
        found = expand_context(found, chunks)
    return found, notes


def expand_context(rows, chunks, max_chars=4500):
    """Add the chunks just before and after each hit (same page), so a numbered list or a
    "who to contact" line that spilled into the next chunk isn't cut off."""
    by_id = {str(c.get("chunk_id")): c for c in chunks}
    used = {str(r.get("chunk_id")) for r in rows}
    out = []
    for row in rows:
        cid = str(row.get("chunk_id", ""))
        base, _, num = cid.rpartition(":")
        if not base or not num.isdigit():
            out.append(row)
            continue
        n = int(num)
        before = by_id.get(f"{base}:{n - 1}")
        after = by_id.get(f"{base}:{n + 1}")
        text = str(row.get("text", ""))
        if after and f"{base}:{n + 1}" not in used and len(text) + len(after.get("text", "")) <= max_chars:
            text = text + "\n\n" + str(after["text"])
            used.add(f"{base}:{n + 1}")
        if before and f"{base}:{n - 1}" not in used and len(text) + len(before.get("text", "")) <= max_chars:
            text = str(before["text"]) + "\n\n" + text
            used.add(f"{base}:{n - 1}")
        out.append({**row, "text": text})
    return out


def answer_question(question: str, system: str = "routing", generator: Any = None,
                    chunks: list[dict] | None = None, resources: dict | None = None,
                    conversation: list[dict] | None = None, context: dict | None = None,
                    search_question: str | None = None) -> dict:
    """search_question: the follow-up rewritten as a standalone question (used for search and
    shown to the model alongside the original wording)."""
    started = time.perf_counter()
    question = str(question or "").strip()
    if not question or len(question) > 4000:
        return result_base(started, question, {}, "validation", status="invalid",
                           answer="Enter a question between 1 and 4,000 characters.")
    if system not in {"standard", "routing"}:
        raise ValueError("system must be 'standard' or 'routing'")
    prior_step = _followup(question, context, started)
    if prior_step is not None:
        return prior_step
    routed = route(search_question or question)
    path = "Standard RAG: all documents" if system == "standard" else "Routing-Aware RAG: service -> evidence"
    if _privacy_question(question):
        return result_base(started, question, routed, "privacy guard", status="private_data",
                           answer="I cannot access your private student account or health information. Please use your official UMBC account or contact the appropriate office.")
    if re.search(r"\b(book|submit|pay|cancel) my\b", question.lower()) and not re.search(
            r"\b(how|what|where|when|can i|steps?|process)\b", question.lower()):
        return result_base(started, question, routed, "action guard", status="action_unavailable",
                           answer="I cannot complete this action for you. I can explain documented steps or direct you to the official UMBC service.")
    resources = load_resources() if resources is None else resources
    chunks = load_chunks() if chunks is None else chunks
    # Recover service IDs for legacy chunks that omit service_id.
    chunks = [{**c, "service_id": c.get("service_id") or resources.get(c.get("resource_id"), {}).get("service_id")}
              for c in chunks]
    boost = None
    if system == "routing" and routed["service_id"] != "unknown":
        boost = routed["candidate_services"] if routed["uncertain"] else [routed["service_id"]]
    # Official pages first; up to two r/UMBC threads, only when they clearly match.
    query = search_question or question
    found, quality_notes = _retrieve_best(query, chunks, boost, generator)
    if not found:
        return result_base(started, question, routed, path, status="unsupported",
                           answer=("I couldn't find this in my saved UMBC pages. "
                                   + ("Turn on **Gemini answers** and **Use Google Search** in the sidebar so I can look it up, "
                                      "or build the knowledge base with build_knowledge_base.bat."
                                      if generator is None else
                                      "Try rephrasing, turn on live search, or rebuild the knowledge base.")))
    valid_ids = list(dict.fromkeys(str(row["resource_id"]) for row in found if row.get("resource_id") in resources))
    if not valid_ids:
        return result_base(started, question, routed, path, status="unsupported", retrieved=found,
                           answer="Relevant text was found, but its official source record is missing. Please check the corpus resource IDs.")
    answer = ""
    steps = []
    citations = valid_ids
    mode = "source excerpts"
    provider_error = None
    follow_up = None
    answerable = True
    if generator is not None:
        try:
            asked = question if not search_question or search_question == question else (
                f"{question}\n(Meaning, given the conversation: {search_question})")
            generated = generator.generate(asked, found, conversation=conversation)
            answer = generated["answer"]
            citations = generated["source_ids"]
            steps = generated.get("steps", [])
            follow_up = generated.get("follow_up")
            answerable = generated.get("answerable", True)
            mode = "generative RAG (evidence validated)"
        except Exception as exc:
            # Only expose errors from our sanitized provider wrapper; never raw secrets.
            safe = str(exc)[:180] if isinstance(exc, ProviderError) else "Internal model processing error"
            provider_error = f"{type(exc).__name__}: {safe}"
            mode = "retrieval fallback after provider error"
    # Even with generation enabled, use source-extracted steps when model returns none.
    if _is_procedure(question) and not steps:
        # Only take a procedural sequence from the TOP matching document.
        # A lower-ranked page may describe a completely different process.
        # Only if the top page clearly matches the question; otherwise we'd show another process's steps.
        steps = extract_documented_steps(found[:1]) if found[0].get("coverage", 0) >= 0.75 else []
        if steps:
            mode = "documented steps from retrieved source" if generator is None else mode + " + extracted steps"
        elif generator is None or provider_error:
            faqs = read_json("faq_guidance.json", [])
            steps = match_curated_steps(question, found, faqs if isinstance(faqs, list) else [])
            if steps:
                mode = "curated FAQ steps"
    if steps and (not answer or provider_error):
        answer = "Here are the steps documented in the UMBC source:"
        citations = list(dict.fromkeys(sid for step in steps for sid in step["source_ids"]))
    elif not answer or provider_error:
        answer = extract_supported_sentence(question, found)
        if _is_procedure(question) and not steps:
            answer += " The retrieved excerpts do not establish a complete verified procedure; please consult the official page for missing steps."
    if steps:
        citations = list(dict.fromkeys([*citations, *(sid for step in steps for sid in step.get("source_ids", []))]))
    source_cards = _source_cards(citations, resources)
    status = "answered" if answerable else "unsupported"
    return result_base(started, question, routed, path, status=status, answer=answer,
                       steps=steps, sources=source_cards, retrieved=found, mode=mode,
                       follow_up=follow_up, provider_error=provider_error, **quality_notes)
