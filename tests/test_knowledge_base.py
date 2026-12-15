"""Offline tests for the UMBC scraper, KB loading, BM25 retrieval and relaxed step checks."""
import json

import httpx
import pytest

from scripts import build_kb
from src import store
from src.model import validate_grounded_response
from src.open_answer import answer_open
from src.retrieval import retrieve

PAGE = """<html><head><title>Parking Permits | Parking Services | UMBC</title></head><body>
<nav><a href="/nav">Menu</a></nav>
<main><h1>Buying a Parking Permit</h1>
<p>All vehicles parked on campus need a valid permit.</p>
<h2>How to buy</h2>
<ol><li>Log in to the parking portal with your myUMBC ID.</li><li>Register your vehicle.</li>
<li>Choose a permit type and pay online.</li></ol>
<p><a href="/rates/">Rates</a> <a href="https://evil.example.com/x">x</a> <a href="/file.pdf">pdf</a></p>
</main><footer>Footer junk</footer></body></html>"""


def test_html_to_text_keeps_numbered_steps_and_drops_chrome():
    title, text = build_kb.html_to_text(PAGE)
    assert title == "Buying a Parking Permit"
    assert "1. Log in to the parking portal" in text and "3. Choose a permit type" in text
    assert "Footer junk" not in text and "Menu" not in text


def test_normalize_only_public_umbc_pages():
    assert build_kb.normalize("https://parking.umbc.edu/rates/#top") == "https://parking.umbc.edu/rates/"
    assert build_kb.normalize("https://evil.example.com/x") is None
    assert build_kb.normalize("https://parking.umbc.edu/file.pdf") == "https://parking.umbc.edu/file.pdf"
    assert build_kb.normalize("https://parking.umbc.edu/photo.jpg") is None
    assert build_kb.normalize("https://my.umbc.edu/anything") is None
    assert build_kb.normalize("https://reslife.umbc.edu/wp-login.php") is None


def test_chunks_have_context_and_size_limit():
    text = "\n\n".join(f"## Section {i}\n\n" + ("word " * 120) for i in range(8))
    pieces = build_kb.chunk_text(text, "Big Page", size=800)
    assert len(pieces) > 3
    assert all(len(p) <= 1700 for p in pieces)
    assert all(p.startswith(("## Section", "Big Page")) for p in pieces)


def test_crawl_end_to_end_with_fake_site(tmp_path, monkeypatch):
    pages = {"/": PAGE, "/rates/": "<html><main><h1>Rates</h1><p>" + "Annual permits cost money. " * 20 + "</p></main></html>"}

    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private/\n")
        if request.url.host == "parking.umbc.edu" and request.url.path in pages:
            return httpx.Response(200, text=pages[request.url.path], headers={"content-type": "text/html"})
        return httpx.Response(404)

    real_client = httpx.Client
    monkeypatch.setattr(build_kb.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(build_kb, "SEEDS", ["https://parking.umbc.edu/"])
    monkeypatch.setattr(build_kb, "KB_DIR", tmp_path)
    build_kb.crawl(max_pages=10, delay=0, resume=False, per_host=10)
    resources = json.loads((tmp_path / "umbc_resources.json").read_text())
    chunks = json.loads((tmp_path / "umbc_chunks.json").read_text())
    assert {r["url"] for r in resources} == {"https://parking.umbc.edu/", "https://parking.umbc.edu/rates/"}
    assert all(r["service_id"] == "parking_transit" for r in resources)
    assert any("1. Log in to the parking portal" in c["text"] for c in chunks)


@pytest.fixture
def kb(tmp_path, monkeypatch):
    official = [{"chunk_id": "p:0", "resource_id": "p", "title": "Parking permits", "url": "https://parking.umbc.edu/",
                 "service_id": "parking_transit", "source_kind": "official",
                 "text": "How to buy a parking permit\n1. Log in to the parking portal.\n2. Register your vehicle.\n3. Pay online."}]
    (tmp_path / "umbc_chunks.json").write_text(json.dumps(official))
    (tmp_path / "umbc_resources.json").write_text(json.dumps([{"resource_id": "p", "title": "Parking permits",
                                                              "url": "https://parking.umbc.edu/", "provenance_type": "official_page_crawl"}]))
    monkeypatch.setenv("RETRIEVER_KB_DIR", str(tmp_path))
    return tmp_path


def test_kb_is_loaded_and_searched(kb):
    chunks = store.load_chunks()
    assert "p" in {c["resource_id"] for c in chunks}
    assert "p" in store.load_resources()
    assert retrieve("How do I buy a parking permit?", chunks=chunks)[0]["resource_id"] == "p"


def test_offline_answer_gives_scraped_steps(kb):
    class NoKey:
        configured = False
    r = answer_open("How do I get a parking permit at UMBC?", NoKey(), use_generation=False, live_search=False)
    assert r["status"] == "answered"
    assert [s["number"] for s in r["steps"]] == [1, 2, 3]
    assert r["sources"][0]["url"] == "https://parking.umbc.edu/"


def test_paraphrased_step_accepted_but_invented_step_rejected():
    retrieved = [{"resource_id": "p", "text": "1. Log in to the parking portal with your myUMBC ID.\n2. Register your vehicle."}]
    parsed = validate_grounded_response({"answer": "Here is how", "source_ids": ["p"], "steps": [
        {"text": "Sign in to the parking portal using your myUMBC ID", "source_ids": ["p"]},
        {"text": "Email your password to the dean", "source_ids": ["p"]},
        {"text": "Register your vehicle", "source_ids": ["p"], "evidence_quote": "Register your vehicle."},
    ]}, retrieved)
    assert [s["text"] for s in parsed["steps"]] == ["Sign in to the parking portal using your myUMBC ID", "Register your vehicle"]


def test_kb_not_covering_question_falls_through_to_live_search():
    class Fake:
        configured = True
        def generate(self, question, retrieved, conversation=None):
            return {"answer": "The excerpts don't cover this.", "source_ids": [retrieved[0]["resource_id"]],
                    "steps": [], "answerable": False}
        def generate_grounded(self, question, conversation=None, campus=True, **kw):
            return {"answer": "1. Go to the UMBC housing site.", "search_queries": [],
                    "sources": [{"title": "reslife.umbc.edu", "url": "https://reslife.umbc.edu/", "official": True}]}
    r = answer_open("How do I cancel my UMBC housing contract?", Fake(), True, True)
    assert r["path"] == "hybrid: Gemini web-grounded UMBC search"


def test_kb_answer_used_first_when_it_covers_question():
    class Fake:
        configured = True
        def generate(self, question, retrieved, conversation=None):
            return {"answer": "Apply through the housing portal.", "source_ids": [retrieved[0]["resource_id"]],
                    "steps": [], "answerable": True}
        def generate_grounded(self, *a, **k):
            raise AssertionError("live search should not be needed")
    r = answer_open("How do I apply for UMBC housing?", Fake(), True, True)
    assert r["path"] == "hybrid: UMBC knowledge base + Gemini"
    assert r["answer"] == "Apply through the housing portal."


def test_reddit_threads_are_retrieved_separately_and_labelled(kb, monkeypatch):
    from scripts.fetch_reddit import thread_record, clean
    resource, chunk = thread_record({"id": "abc", "title": "Is a parking permit worth it?", "selftext": "Commuter here.",
                                     "score": 40, "created_utc": 1767225600, "permalink": "/r/UMBC/comments/abc/x/"},
                                    ["(+12) Buy the commuter parking permit early, lots fill up by 9am."])
    (kb / "reddit_chunks.json").write_text(json.dumps([chunk]))
    (kb / "reddit_resources.json").write_text(json.dumps([resource]))
    assert clean("call 410-555-1234 or a@b.com") == "call [phone removed] or [email removed]"
    chunks = store.load_chunks()
    assert retrieve("parking permit", chunks=chunks, source_kind="official")[0]["resource_id"] == "p"
    assert retrieve("parking permit", chunks=chunks, source_kind="community")[0]["resource_id"] == "reddit_abc"

    class NoKey:
        configured = False
    r = answer_open("How do I get a parking permit at UMBC?", NoKey(), use_generation=False, live_search=False)
    assert r["steps"][0]["source_ids"] == ["p"]  # steps always come from the official page
    assert any(row["resource_id"] == "reddit_abc" for row in r["retrieved"])
