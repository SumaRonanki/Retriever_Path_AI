"""Offline tests for the upgrades: semantic search, follow-ups, campus detection, PDFs,
streaming, cache, usage limits, logs and source dates. No live API calls."""
import json

import httpx
import numpy as np
import pytest

from scripts import build_kb
from src import embeddings, runtime_store, store
from src.followup import looks_like_followup, standalone_question
from src.hybrid_router import hybrid_route, kb_suggests_campus
from src.model import ChatCompletionAdapter
from src.open_answer import answer_open
from src.retrieval import is_relevant, retrieve

DORM = {"chunk_id": "rh:0", "resource_id": "rh", "title": "Residence hall work orders", "url": "https://reslife.umbc.edu/fix/",
        "source_kind": "official", "text": "Submit a work order through the Residential Life portal for heating problems."}
PRINT = {"chunk_id": "pr:0", "resource_id": "pr", "title": "Printing on campus", "url": "https://doit.umbc.edu/print/",
         "source_kind": "official", "text": "Students can print at the library and computer labs using their print quota."}
OTHER = {"chunk_id": "ot:0", "resource_id": "ot", "title": "Parking", "url": "https://parking.umbc.edu/",
         "source_kind": "official", "text": "Parking permits are sold online."}


@pytest.fixture
def kb(tmp_path, monkeypatch):
    chunks = [DORM, PRINT, OTHER]
    (tmp_path / "umbc_chunks.json").write_text(json.dumps(chunks))
    (tmp_path / "umbc_resources.json").write_text(json.dumps([
        {"resource_id": c["resource_id"], "title": c["title"], "url": c["url"],
         "provenance_type": "official_page_crawl", "verified_against_official_site": "2026-11-20"} for c in chunks]))
    monkeypatch.setenv("RETRIEVER_KB_DIR", str(tmp_path))
    monkeypatch.setenv("RUNTIME_DIR", str(tmp_path / "runtime"))
    return tmp_path


# ---------- 1. semantic search ----------

def test_semantic_hit_found_when_keywords_dont_match(kb):
    chunks = store.load_chunks()
    question = "my dorm radiator is broken who do I tell"
    assert not [r for r in retrieve(question, chunks=chunks, semantic={}) if r["resource_id"] == "rh"]
    hits = retrieve(question, chunks=chunks, semantic={"rh:0": 0.82, "pr:0": 0.41, "ot:0": 0.30})
    rh = next(r for r in hits[:2] if r["resource_id"] == "rh")  # top 2, next to the keyword match
    assert rh["similarity"] == 0.82
    best = rh["similarity"]
    assert is_relevant(rh, best)
    assert not is_relevant(next(r for r in hits if r["resource_id"] == "pr"), best)


def test_embed_request_shape_and_index_roundtrip(kb, monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 0.0]}, {"values": [0.0, 1.0]}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        vecs = embeddings.embed_texts(["a", "b"], kind="query", key="k", model="gemini-embedding-2", client=client)
    assert vecs == [[1.0, 0.0], [0.0, 1.0]]
    assert seen["url"].endswith("gemini-embedding-2:batchEmbedContents")
    assert seen["body"]["requests"][0]["content"]["parts"][0]["text"].startswith("task: search result | query:")

    np.savez(kb / "embeddings.npz", ids=np.array(["rh:0", "pr:0"]), fingerprints=np.array(["x", "y"]),
             vectors=np.array([[1, 0], [0, 1]], dtype="float16"))
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setattr(embeddings, "_query_vector", lambda q, m: (0.9, 0.1))
    scores = embeddings.semantic_scores("dorm heat")
    assert scores["rh:0"] > 0.9 > scores["pr:0"]


def test_build_embeddings_only_embeds_new_chunks(kb, monkeypatch):
    from scripts import build_embeddings
    calls = []

    def fake_embed(texts, kind="document", titles=None, **kw):
        calls.append(len(texts))
        return [[float(len(t)), 1.0] for t in texts]

    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setattr(embeddings, "embed_texts", fake_embed)
    monkeypatch.setattr(build_embeddings.time, "sleep", lambda s: None)
    assert build_embeddings.main([]) == 0
    first = sum(calls)
    assert first >= 3
    assert build_embeddings.main([]) == 0
    assert sum(calls) == first  # nothing changed, nothing re-embedded
    data = np.load(kb / "embeddings.npz")
    assert "rh:0" in list(data["ids"])


# ---------- 2. follow-ups ----------

def test_followup_detection_and_rewrite():
    history = [{"role": "user", "content": "How do I apply for UMBC housing?"},
               {"role": "assistant", "content": "Use the housing portal."}]
    assert looks_like_followup("what about grad students?", history)
    assert not looks_like_followup("what about grad students?", [])
    assert not looks_like_followup("How do I buy a parking permit at UMBC as a commuter student?", history)

    class Fake:
        configured = True
        def rewrite_followup(self, q, conv):
            return "How do graduate students apply for UMBC housing?"
    assert standalone_question("what about grad students?", history, Fake()) == \
        "How do graduate students apply for UMBC housing?"
    # Without a model the previous question is added for search.
    assert "apply for UMBC housing" in standalone_question("what about grad students?", history, None)


def test_followup_is_routed_as_campus_question():
    history = [{"role": "user", "content": "How do I apply for UMBC housing?"},
               {"role": "assistant", "content": "Use the housing portal."}]

    class Fake:
        configured = True
        def rewrite_followup(self, q, conv):
            return "Can graduate students apply for UMBC housing?"
        def generate(self, question, retrieved, conversation=None):
            assert "graduate students" in question
            return {"answer": "Yes, through the portal.", "source_ids": [retrieved[0]["resource_id"]],
                    "steps": [], "answerable": True}
        def generate_general(self, *a, **k):
            raise AssertionError("should not be treated as a general question")
    r = answer_open("what about grad students?", Fake(), True, False, conversation=history)
    assert r["path"] == "hybrid: UMBC knowledge base + Gemini"
    assert r["standalone_question"] == "Can graduate students apply for UMBC housing?"


# ---------- 3. campus detection ----------

def test_campus_questions_without_umbc_keyword(kb):
    assert hybrid_route("Where is the Commons?")["type"] == "campus_rag"
    assert hybrid_route("Where can I print?")["type"] == "general"
    assert kb_suggests_campus("Where can I print?")
    assert not kb_suggests_campus("Explain how printing presses work")
    assert not kb_suggests_campus("Write a python function to print a list")


# ---------- 4. PDFs ----------

def _make_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


def test_pdf_text_and_crawl_includes_pdfs(tmp_path, monkeypatch):
    pdf = _make_pdf("Housing Cancellation Form: submit by June 1 to avoid a fee. " * 5)
    title, text = build_kb.pdf_to_text(pdf, "https://reslife.umbc.edu/docs/housing-cancellation_form.pdf")
    assert title == "Housing Cancellation Form" and "submit by June 1" in text

    html = ('<html><main><h1>Forms</h1><p>' + "Housing forms for students. " * 12 +
            '</p><a href="/docs/cancel.pdf">Cancel</a></main></html>')

    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\n")
        if request.url.path == "/":
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        if request.url.path == "/docs/cancel.pdf":
            return httpx.Response(200, content=pdf, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    real_client = httpx.Client
    monkeypatch.setattr(build_kb.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(build_kb, "SEEDS", ["https://reslife.umbc.edu/"])
    monkeypatch.setattr(build_kb, "KB_DIR", tmp_path)
    build_kb.crawl(max_pages=10, delay=0, resume=False, per_host=10)
    resources = json.loads((tmp_path / "umbc_resources.json").read_text())
    titles = {r["title"] for r in resources}
    assert "Cancel (PDF)" in titles


# ---------- 5. streaming ----------

def test_stream_general_yields_pieces():
    sse = ('data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
           'data: {"choices":[{"delta":{"content":"world"}}]}\n\ndata: [DONE]\n\n')
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=sse))) as client:
        adapter = ChatCompletionAdapter(api_key="k")
        assert "".join(adapter.stream_general("hi", client=client)) == "Hello world"


def test_general_answer_returned_as_stream():
    class Fake:
        configured = True
        def stream_general(self, q, conversation=None):
            yield "A "
            yield "B"
    r = answer_open("Explain a Gaussian distribution", Fake(), True, True, stream=True)
    assert "".join(r["stream"]) == "A B"


# ---------- 6-8. logs, dates, cache, limits ----------

def test_cache_and_limits_and_logs(kb, monkeypatch):
    key = runtime_store.cache_key("How do I apply for housing?", mode="Hybrid AI")
    assert key == runtime_store.cache_key("how do i apply for housing", mode="Hybrid AI")
    assert runtime_store.cache_get(key) is None
    good = {"status": "answered", "answer": "Use the portal", "path": "hybrid: UMBC knowledge base + Gemini"}
    assert runtime_store.cacheable(good)
    assert not runtime_store.cacheable({**good, "provider_error": "x"})
    assert not runtime_store.cacheable({**good, "path": "hybrid: Gemini Search"})
    runtime_store.cache_put(key, "q", good)
    assert runtime_store.cache_get(key)["answer"] == "Use the portal"
    monkeypatch.setenv("CACHE_TTL_DAYS", "0")
    assert runtime_store.cache_get(key) is None

    monkeypatch.setenv("DAILY_QUESTION_LIMIT", "2")
    runtime_store.count_question()
    assert not runtime_store.over_daily_limit()
    runtime_store.count_question()
    assert runtime_store.over_daily_limit()

    runtime_store.log_feedback("q1", "a1", "down", "path", [{"url": "https://x.umbc.edu"}])
    runtime_store.log_unanswered("q2", {"status": "unsupported", "path": "p"})
    assert runtime_store.read_log("feedback.jsonl")[0]["rating"] == "down"
    assert runtime_store.read_log("unanswered.jsonl")[0]["question"] == "q2"
    assert runtime_store.is_unanswered({"status": "unsupported"})
    assert not runtime_store.is_unanswered({"status": "answered", "path": "hybrid: UMBC knowledge base + Gemini"})


def test_source_cards_carry_saved_date(kb):
    r = answer_open("How do I submit a work order for heating in a residence hall?",
                    type("NoKey", (), {"configured": False})(), use_generation=False, live_search=False)
    assert r["sources"][0]["saved_on"] == "2026-11-20"


def test_app_runs_and_answers_offline(kb, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("LLM_API_KEY", "")
    at = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not at.exception
    at.chat_input[0].set_value("How do I submit a work order for heating in a residence hall?").run()
    assert not at.exception
    assert any("work order" in m.markdown[0].value.lower() for m in at.chat_message if m.markdown)


# ---------- 10. evaluation ----------

def test_eval_judge_and_followup_items(monkeypatch):
    from scripts import evaluate
    items = json.loads(open(evaluate.ROOT / "data" / "eval_questions.json", encoding="utf-8").read())
    assert len(items) >= 100 and any(i.get("history") for i in items)

    class Fake:
        def _chat(self, messages, json_mode=False):
            assert "UMBC" in messages[0]["content"]
            return '{"score": 4, "critique": "Clear steps, one missing link."}'
    grade, critique = evaluate.judge(Fake(), {"q": "How do I park?"}, {"answer": "Buy a permit.", "sources": []})
    assert grade == 4 and "Clear steps" in critique
