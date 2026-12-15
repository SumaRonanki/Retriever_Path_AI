"""Open-ended orchestration: general model, grounded online campus answers, local RAG fallback."""
from __future__ import annotations

from datetime import date

from src.followup import standalone_question
from src.hybrid_router import hybrid_route, kb_suggests_campus
from src.live_news import answer_live_news
from src.model import ProviderError
from src.rag import answer_question


def _base(answer, path, mode, status="answered", **more):
    return {"status": status, "answer": answer, "steps": [], "sources": [],
            "retrieved": [], "route": {}, "path": path, "mode": mode, **more}


def _short_reason(error: str) -> str:
    if "402" in error:
        return "Gemini billing/credit issue: the Google API account needs billing turned on or more credit"
    if "429" in error:
        return "Google's search quota is used up for now; wait a few minutes"
    if "401" in error or "403" in error:
        return "the API key was rejected"
    if "404" in error:
        return "the model name in .env is wrong"
    if "no sources" in error or "no identifiable" in error:
        return "the search returned no usable sources"
    if "timed out" in error or "took too long" in error:
        return "Google took too long to answer"
    if "network" in error.lower():
        return "a network problem reaching Google"
    return error.split(": ", 1)[-1][:120]


def _unverified_answer(adapter, question, conversation, error):
    """Last resort when live search is down: a clearly-labelled answer from Gemini's general
    knowledge, without search. Never presented as verified."""
    if not hasattr(adapter, "generate_general"):
        return None
    prompt = (question + "\n\n(Live web search is unavailable. Answer from general knowledge only. "
              "Do NOT state specific dates, deadlines, fees or URLs unless you are certain; instead say which "
              "official office or page to check. Mark anything uncertain as 'Not verified'.)")
    try:
        general = adapter.generate_general(prompt, conversation=conversation)
    except ProviderError:
        return None
    warning = (f"> ⚠️ **Not verified.** Live search is unavailable ({_short_reason(error)}), so this answer comes from "
               "the AI's general knowledge, not from current UMBC pages. Confirm every policy and deadline with the "
               "official office before acting.\n\n")
    return _base(warning + general["answer"], "hybrid: live search failed -> unverified general answer",
                 "general Gemini (unverified)", provider_error=f"ProviderError: {error[:180]}")


def _live_sources(sources):
    today = date.today().isoformat()
    return [{**src, "checked_live": today} for src in sources or []]


def friendly_error(error: str | None) -> str:
    """One plain sentence for the yellow warning under an answer."""
    return _short_reason(str(error or ""))


def _clean_fallback(result: dict) -> dict:
    """Gemini failed: show ONE clean thing (the official steps, or the single best page) with a clear
    notice, instead of stitching sentences from unrelated pages together."""
    if not result.get("provider_error") or result.get("status") != "answered":
        return result
    reason = _short_reason(result["provider_error"])
    notice = f"⚠️ **AI answers are unavailable right now** ({reason}).\n\n"
    if result.get("steps"):
        ids = {sid for step in result["steps"] for sid in step.get("source_ids", [])}
        result["sources"] = [s for s in result.get("sources", []) if s.get("resource_id") in ids] or result.get("sources", [])[:1]
        result["answer"] = notice + "Here are the steps from the official UMBC page:"
        return result
    found = result.get("retrieved") or []
    if not found:
        return result
    top = found[0]
    try:
        from .store import load_resources
        item = load_resources().get(top.get("resource_id"), {})
    except Exception:
        item = {}
    title = item.get("title") or top.get("title") or "Official UMBC page"
    url = item.get("final_url") or item.get("url") or top.get("url") or ""
    text = " ".join(str(top.get("text", "")).split())
    if len(text) > 420:
        cut = text[:420]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        text = (cut[:end + 1] if end > 150 else cut.rstrip() + "…")
    link = f"[{title}]({url})" if url.startswith("http") else title
    result["answer"] = (notice + f"The closest match in my saved UMBC pages is **{link}**. "
                        "Here is what it says:\n\n> " + text.replace("$", "\\$") +
                        "\n\nOpen that page for the full, current details.")
    result["sources"] = [s for s in result.get("sources", []) if s.get("resource_id") == top.get("resource_id")]
    if not result["sources"] and url.startswith("http"):
        result["sources"] = [{"resource_id": top.get("resource_id"), "title": title, "url": url}]
    result["steps"] = []
    result["follow_up"] = None
    return result


def answer_open(question, adapter, use_generation=True, live_search=True,
                conversation=None, context=None, stream=False, progress=None):
    """Answer arbitrary topics when configured, while grounding university-specific facts.

    Without API access, campus questions use the local supported evidence only;
    general questions transparently indicate that Gemini needs configuration.

    stream=True: general (non-UMBC) answers come back as result["stream"], a generator of
    text pieces for the app to show live. progress: optional callback(str) for status text.
    """
    def note(text):
        if progress is not None:
            try:
                progress(text)
            except Exception:
                pass

    question = str(question or "").strip()
    if not question or len(question) > 4000:
        return _base("Enter a question between 1 and 4,000 characters.", "validation", "validation", "invalid")
    # Harmful / self-harm / off-topic messages: instant reply, no search, no Gemini, no retries.
    from src.safety import safety_result
    safe = safety_result(question)
    if safe is not None:
        return safe
    # Protect private records: the bot is not connected to user accounts.
    from src.rag import _privacy_question, _followup
    if _privacy_question(question):
        return _base("I can't access your private UMBC student records. Please use your official student portal or contact the relevant UMBC office.",
                     "privacy boundary", "private data unavailable", "private_data")
    previous = _followup(question, context, __import__("time").perf_counter())
    if previous is not None:
        return previous
    # Follow-ups ("what about grad students?") are rewritten into a full question first.
    standalone = standalone_question(question, conversation,
                                     adapter if use_generation and getattr(adapter, "configured", False) else None)
    if standalone != question:
        note(f"Understood as: {standalone}")
    kind = hybrid_route(standalone)["type"]
    if kind == "general" and kb_suggests_campus(standalone):
        kind = "campus_rag"  # e.g. "where can I print?" matches a UMBC page closely
    extra = {"standalone_question": standalone} if standalone != question else {}
    result = _answer_by_kind(kind, question, standalone, adapter, use_generation, live_search,
                             conversation, context, stream, note)
    result.update(extra)
    result.setdefault("route_kind", kind)
    return result


def _answer_by_kind(kind, question, standalone, adapter, use_generation, live_search,
                    conversation, context, stream, note):
    search_q = standalone if standalone != question else None
    if kind == "umbc_news":
        note("Checking UMBC news…")
        return answer_live_news(standalone)
    if not use_generation or not adapter.configured:
        if kind == "campus_rag":
            return answer_question(question, system="routing", context=context, search_question=search_q)
        return _base("To answer open-ended questions, add your Gemini key to .env and enable 'Gemini answers' in Settings. Without a key, I can only use saved UMBC information and the live UMBC Story Explorer.",
                     "model not configured", "no generative model", "unavailable")
    if kind == "campus_rag":
        # 1) Scraped UMBC knowledge base + Gemini (fast, cites umbc.edu pages, shows steps).
        note("Searching saved UMBC pages…")
        local = answer_question(question, system="routing", generator=adapter,
                                conversation=conversation, context=context, search_question=search_q)
        err = str(local.get("provider_error") or "")
        if local.get("retrieved") and err and not any(w in err for w in ("HTTP", "too long", "timed out")):
            # Gemini answered but its answer failed a check (no citation, bad format): try once more
            # on the good saved excerpts before falling back to slow live search.
            note("Checking the answer again…")
            local = answer_question(question, system="routing", generator=adapter,
                                    conversation=conversation, context=context, search_question=search_q)
        if local.get("status") == "answered" and not local.get("provider_error"):
            local["path"] = "hybrid: UMBC knowledge base + Gemini"
            return local
        if not live_search:
            return _clean_fallback(local)
        # 2) Not covered locally (or generation failed): live Google Search grounding.
        note("Not fully covered by saved pages. Searching current umbc.edu pages…")
        try:
            grounded = adapter.generate_grounded(standalone, conversation=conversation, campus=True,
                                                 **({"excerpts": local["retrieved"]} if local.get("retrieved") else {}))
            # Google may return search-redirect URLs, but the title still indicates source.
            trusted = [src for src in grounded["sources"] if src.get("official", False)]
            if trusted:
                return _base(grounded["answer"], "hybrid: Gemini web-grounded UMBC search",
                             "live Gemini Search grounding", sources=_live_sources(trusted),
                             search_queries=grounded.get("search_queries", []))
            if grounded["sources"]:
                # Search worked but found no umbc.edu/.gov page (e.g. a dining vendor site): show the
                # searched answer with its real sources, clearly flagged, instead of discarding it.
                warning = ("> ⚠️ I couldn't find an official umbc.edu page for this, so the sources below are "
                        "other websites. Double-check details with the UMBC office.\n\n")
                return _base(warning + grounded["answer"], "hybrid: Gemini web search (non-official sources)",
                             "live Gemini Search grounding", sources=_live_sources(grounded["sources"]),
                             search_queries=grounded.get("search_queries", []))
            raise ProviderError("Search returned no sources")
        except ProviderError as exc:
            # If Gemini failed on the local excerpts too, fall back to plain extracted text/steps.
            fallback = (answer_question(question, system="routing", context=context, search_question=search_q)
                        if local.get("provider_error") else local)
            fallback["provider_error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            fallback["path"] = "hybrid: live search failed -> local UMBC evidence"
            fallback = _clean_fallback(fallback)
            if fallback.get("status") == "unsupported":
                unverified = _unverified_answer(adapter, standalone, conversation, str(exc))
                if unverified is not None:
                    return unverified
                fallback["answer"] = ("I couldn't verify this UMBC-specific answer from current official sources. "
                                      f"Live search failed ({_short_reason(str(exc))}), and my saved UMBC pages don't cover it. "
                                      "Try again later, or check the relevant UMBC office website.")
            return fallback
    # General topics and live non-campus questions: no forced UMBC routing.
    try:
        if kind == "live":
            if not live_search:
                return _base("Turn on 'Use Google Search for current answers' to answer time-sensitive questions with sources.",
                             "general: live search disabled", "live information unavailable", "unavailable")
            note("Searching the web…")
            grounded = adapter.generate_grounded(standalone, conversation=conversation, campus=False)
            return _base(grounded["answer"], "hybrid: Gemini Search",
                         "live Gemini Search grounding", sources=_live_sources(grounded.get("sources", [])),
                         search_queries=grounded.get("search_queries", []))
        if stream and hasattr(adapter, "stream_general"):
            return _base("", "hybrid: general Gemini", "general Gemini",
                         stream=adapter.stream_general(question, conversation=conversation))
        note("Writing an answer…")
        general = adapter.generate_general(question, conversation=conversation)
        return _base(general["answer"], "hybrid: general Gemini", "general Gemini")
    except ProviderError as exc:
        return _base(f"⚠️ **AI answers are unavailable right now** ({_short_reason(str(exc))}). "
                     "Please try again later.",
                     "hybrid: general Gemini failed", "provider error", "error",
                     provider_error=f"{type(exc).__name__}: {str(exc)[:180]}")
