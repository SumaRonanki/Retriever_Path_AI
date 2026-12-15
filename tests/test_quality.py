"""Offline tests for the answer-quality upgrades: model fallback chain, thinking setting,
multi-query search, AI reranking and wider page context. No live API calls."""
import json

import httpx

from src import model as model_mod
from src.grounded_model import generate_grounded
from src.model import ChatCompletionAdapter
from src.open_answer import answer_open
from src.rag import _retrieve_best, answer_question, expand_context
from src.store import load_chunks


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload or {}
        self.request = httpx.Request("POST", "https://x")

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=self.request, response=httpx.Response(self.status_code))


def test_model_chain_falls_back_and_drops_unsupported_thinking(monkeypatch):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append((json["model"], json.get("reasoning_effort")))
        if json["model"] == "gemini-4-argon":
            return FakeResponse(429)
        if json.get("reasoning_effort"):
            return FakeResponse(400)
        return FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(model_mod.httpx, "post", fake_post)
    monkeypatch.setattr(model_mod.time, "sleep", lambda s: None)
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "gemini-3.8-flash, gemini-3.6-flash")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "high")
    adapter = ChatCompletionAdapter(api_key="k", model="gemini-4-argon")
    assert adapter.model_chain == ["gemini-4-argon", "gemini-3.8-flash", "gemini-3.6-flash"]
    assert adapter.generate_general("hi")["answer"] == "ok"
    # 429: one short wait and retry on the same model, then the next model in the chain.
    assert calls == [("gemini-4-argon", "high"), ("gemini-4-argon", "high"), ("gemini-3.8-flash", "high"),
                     ("gemini-3.8-flash", None)]
    assert adapter.used_model == "gemini-3.8-flash"


def test_key_errors_do_not_walk_the_chain(monkeypatch):
    calls = []
    monkeypatch.setattr(model_mod.httpx, "post", lambda url, **kw: calls.append(1) or FakeResponse(403))
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "gemini-3.8-flash")
    adapter = ChatCompletionAdapter(api_key="k", model="gemini-4-argon")
    try:
        adapter.generate_general("hi")
        raise AssertionError("should fail")
    except model_mod.ProviderError as exc:
        assert "403" in str(exc)
    assert len(calls) == 1


def test_grounded_search_falls_back_to_next_model(monkeypatch):
    seen = []

    def handler(request):
        seen.append((request.url.path.rsplit("/", 1)[-1], json.loads(request.content).get("generationConfig")))
        if "gemini-4-argon" in request.url.path:
            return httpx.Response(404)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Use the portal."}]},
                              "groundingMetadata": {"groundingChunks": [{"web": {
                                  "uri": "https://reslife.umbc.edu/", "title": "Residential Life"}}]}}]})

    monkeypatch.setenv("LLM_FALLBACK_MODELS", "gemini-3.8-flash")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "high")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = ChatCompletionAdapter(api_key="k", model="gemini-4-argon")
        result = generate_grounded(adapter, "How do I apply for housing?", client=client)
    assert result["answer"].startswith("Use the portal")
    assert [s[0] for s in seen] == ["gemini-4-argon:generateContent", "gemini-3.8-flash:generateContent"]
    assert seen[1][1]["thinkingConfig"] == {"thinkingLevel": "medium"}  # live search thinks less, for speed
    assert seen[1][1]["maxOutputTokens"] >= 8192
    assert adapter.used_model == "gemini-3.8-flash"


def test_multi_query_and_rerank_pick_the_right_page():
    chunks = load_chunks()

    class Fake:
        configured = True
        asked = []
        def search_queries(self, q):
            return ["Residential Life maintenance work order heat"]
        def rerank(self, q, rows, keep=6):
            self.asked.append([r["resource_id"] for r in rows])
            return [str(r["chunk_id"]) for r in rows if r["resource_id"] == "reslife_maintenance"]

    fake = Fake()
    found, notes = _retrieve_best("my dorm radiator is cold", chunks, None, fake)
    assert notes["kb_search_queries"] == ["Residential Life maintenance work order heat"]
    assert notes["reranked"] is True
    assert [r["resource_id"] for r in found] == ["reslife_maintenance"]
    assert "reslife_maintenance" in fake.asked[0]


def test_unanswerable_saved_pages_send_question_to_live_search():
    class Fake:
        configured = True
        def search_queries(self, q):
            return []
        def rerank(self, q, rows, keep=6):
            return []
        def generate(self, question, retrieved, conversation=None):
            return {"answer": "Not covered.", "source_ids": [retrieved[0]["resource_id"]],
                    "steps": [], "answerable": False}
        def generate_grounded(self, question, conversation=None, campus=True, **kw):
            return {"answer": "Live answer.", "search_queries": [],
                    "sources": [{"title": "reslife.umbc.edu", "url": "https://reslife.umbc.edu/", "official": True}]}
    r = answer_open("How do I apply for UMBC housing?", Fake(), True, True)
    assert r["path"] == "hybrid: Gemini web-grounded UMBC search"


def test_rerank_failure_keeps_normal_results():
    class Fake:
        configured = True
        def search_queries(self, q):
            raise model_mod.ProviderError("down")
        def rerank(self, q, rows, keep=6):
            raise model_mod.ProviderError("down")
        def generate(self, question, retrieved, conversation=None):
            return {"answer": "Apply in the portal.", "source_ids": [retrieved[0]["resource_id"]],
                    "steps": [], "answerable": True}
    r = answer_question("How do I apply for UMBC housing?", generator=Fake())
    assert r["status"] == "answered" and r["rerank_error"] == "ProviderError"


def test_smart_retrieval_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("SMART_RETRIEVAL", "off")

    class Fake:
        def search_queries(self, q):
            raise AssertionError("should not be called")
        def rerank(self, *a, **k):
            raise AssertionError("should not be called")
    found, notes = _retrieve_best("How do I apply for UMBC housing?", load_chunks(), None, Fake())
    assert found and notes == {}


def test_expand_context_adds_neighbouring_chunks():
    chunks = [{"chunk_id": "p:0", "resource_id": "p", "text": "Intro."},
              {"chunk_id": "p:1", "resource_id": "p", "text": "1. Log in.\n2. Pick a room."},
              {"chunk_id": "p:2", "resource_id": "p", "text": "3. Pay the deposit. Contact reslife@umbc.edu."}]
    out = expand_context([chunks[1]], chunks)
    assert out[0]["text"] == "Intro.\n\n1. Log in.\n2. Pick a room.\n\n3. Pay the deposit. Contact reslife@umbc.edu."


def test_live_search_uses_fast_search_model_first_and_has_a_time_limit(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(503)

    monkeypatch.setenv("LLM_SEARCH_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "gemini-3.6-flash")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = ChatCompletionAdapter(api_key="k", model="gemini-4-argon")
        try:
            generate_grounded(adapter, "q", client=client)
        except model_mod.ProviderError:
            pass
    assert seen[0] == "gemini-3.8-flash:generateContent"

    monkeypatch.setenv("LIVE_SEARCH_TIMEOUT", "1")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        try:
            generate_grounded(adapter, "q", client=client)
            raise AssertionError("should time out")
        except model_mod.ProviderError as exc:
            assert "timed out" in str(exc)


def test_overstrict_reranker_is_overruled_by_a_strong_match():
    class Fake:
        def search_queries(self, q):
            return []
        def rerank(self, q, rows, keep=6):
            return []
    found, notes = _retrieve_best("How do I apply for UMBC housing?", load_chunks(), None, Fake())
    assert found and notes.get("rerank_overruled")


def test_404_model_is_skipped_on_later_questions(monkeypatch):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json["model"])
        if json["model"] == "gemini-4-argon":
            return FakeResponse(404)
        return FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(model_mod.httpx, "post", fake_post)
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "gemini-3.8-flash")
    adapter = ChatCompletionAdapter(api_key="k", model="gemini-4-argon")
    adapter.generate_general("first")
    adapter.generate_general("second")
    assert calls == ["gemini-4-argon", "gemini-3.8-flash", "gemini-3.8-flash"]


def test_unsupported_specifics_are_flagged_and_self_labels_removed():
    from src.grounded_model import UNVERIFIED_TAG, flag_unsupported
    answer = "\n".join([
        "## Parking",
        "* Hourly Cost: $2.00 per hour via ParkMobile [3]. Verified (UMBC Parking Services – Visitor Lots) [11].",
        "* Maryland MTA Bus: rides cost $2.00 per one-way ride. Verified (Maryland MTA).",
        "* Fire Lane Violation: $150.00.",
        "* Visitors can use the guest Wi-Fi network.",
    ])
    out = flag_unsupported(answer).splitlines()
    assert out[0] == "## Parking"
    assert "Verified" not in out[1] and "[3]" in out[1] and "[11]" in out[1] and UNVERIFIED_TAG not in out[1]
    assert "Verified" not in out[2] and out[2].endswith(UNVERIFIED_TAG)
    assert out[3].endswith(UNVERIFIED_TAG)
    assert out[4] == "* Visitors can use the guest Wi-Fi network."


def test_network_blip_is_retried_once(monkeypatch):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("getaddrinfo failed")
        return FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(model_mod.httpx, "post", fake_post)
    monkeypatch.setattr(model_mod.time, "sleep", lambda s: None)
    adapter = ChatCompletionAdapter(api_key="k", model="gemini-3.8-flash")
    assert adapter.generate_general("hi")["answer"] == "ok"
    assert len(calls) == 2


def test_failed_question_embedding_is_not_cached(monkeypatch):
    from src import embeddings
    attempts = []

    def flaky(texts, kind="document", **kw):
        attempts.append(1)
        if len(attempts) <= 2:
            raise RuntimeError("getaddrinfo failed")
        return [[1.0, 0.0]]

    monkeypatch.setattr(embeddings, "embed_texts", flaky)
    monkeypatch.setattr("time.sleep", lambda s: None)
    embeddings._QUERY_CACHE.clear()
    assert embeddings._query_vector("financial aid", "m") is None
    assert embeddings._query_vector("financial aid", "m") == (1.0, 0.0)


def test_tidy_sources_keeps_cited_dedupes_and_drops_portal_noise():
    from src.grounded_model import tidy_sources
    result = {"answer": "Drop it in myUMBC [1][3]. Fees apply [4]. See advising [2][5].",
              "sources": [
                  {"number": 1, "url": "https://registrar.umbc.edu/drop/"},
                  {"number": 2, "url": "https://my3.my.umbc.edu/groups/x/posts/1"},
                  {"number": 3, "url": "https://registrar.umbc.edu/drop"},
                  {"number": 4, "url": "https://sbs.umbc.edu/drop-and-withdrawal/"},
                  {"number": 5, "url": "https://advising.umbc.edu/"},
                  {"number": 6, "url": "https://professionalprograms.umbc.edu/unrelated.pdf"}]}
    out = tidy_sources(result)
    assert [s["url"] for s in out["sources"]] == ["https://registrar.umbc.edu/drop/", "https://sbs.umbc.edu/drop-and-withdrawal/",
                                                  "https://advising.umbc.edu/"]
    assert out["answer"] == "Drop it in myUMBC [1]. Fees apply [2]. See advising [3]."


def test_length_limit_is_disclosed():
    from src.grounded_model import parse_grounded_response
    payload = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "Step one is to"}]},
                               "groundingMetadata": {"groundingChunks": [{"web": {"uri": "https://registrar.umbc.edu/", "title": "Registrar"}}]}}]}
    assert "may be incomplete" in parse_grounded_response(payload)["answer"]
