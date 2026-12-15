"""Mock-based tests for open-ended routing and native Gemini search. No live API used."""
import httpx
from src.model import ChatCompletionAdapter
from src.grounded_model import generate_grounded, parse_grounded_response
from src.hybrid_router import hybrid_route
from src.open_answer import answer_open


def test_housing_broad_coverage_without_key():
    adapter = ChatCompletionAdapter(api_key="")
    expected = [
        ("How do I apply for UMBC housing?", "reslife_housing_application"),
        ("How do I change my roommate during the semester?", "reslife_room_change"),
        ("How do I report a broken heater in my dorm?", "reslife_maintenance"),
        ("How can I stay on campus in winter break?", "reslife_9_month"),
        ("How do I get a campus job?", "career_campus_jobs"),
        ("Where is the transit?", ("transit_routes", "transit_tracker")),
        ("Can I get an SSN as an international student?", "ssn_international"),
    ]
    for question, sid in expected:
        result = answer_open(question, adapter, use_generation=False, live_search=False)
        assert result["status"] == "answered", question
        assert result["sources"], question
        assert result["sources"][0]["resource_id"] in (sid if isinstance(sid, tuple) else (sid,)), (question, result["sources"])


def test_misrouting_fixed():
    assert hybrid_route("What is the effect of a housing bubble on prices?")["type"] == "general"
    assert hybrid_route("Explain a Gaussian distribution")["type"] == "general"
    assert hybrid_route("How do I get a campus job?")["type"] == "campus_rag"
    assert hybrid_route("Can I get an SSN as an international student?")["type"] == "campus_rag"
    assert hybrid_route("Where is the transit?")["type"] == "campus_rag"
    assert hybrid_route("What's the weather this weekend?")["type"] == "live"


def test_search_grounding_parsed_and_source_verified():
    payload = {"candidates": [{"content": {"parts": [{"text": "Read the UMBC housing portal."}]},
                "groundingMetadata": {"webSearchQueries": ["UMBC housing portal"],
                                      "groundingChunks": [{"web": {
                                          "uri": "https://reslife.umbc.edu/apply/", "title": "UMBC Residential Life"}}]}}]}
    result = parse_grounded_response(payload)
    assert result["sources"][0]["official"]
    assert result["answer"].startswith("Read")


def test_model_native_request_uses_google_search():
    captured = {}
    def handler(req):
        captured["url"] = str(req.url)
        captured["body"] = req.content
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Housing info"}]},
                                    "groundingMetadata": {"groundingChunks": [{"web": {
                                        "uri": "https://reslife.umbc.edu/apply/", "title": "UMBC Housing"}}]}}]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = ChatCompletionAdapter(api_key="fake-testing-key", model="gemini-3.6-flash")
        result = generate_grounded(adapter, "How do I apply for housing?", client=client)
    assert result["answer"] == "Housing info"
    assert captured["url"].endswith("gemini-3.6-flash:generateContent")
    assert b'"google_search"' in captured["body"]


def test_private_student_records_not_sent_to_model():
    class Fake:
        configured = True
        def generate_grounded(self, *args, **kwargs):
            raise AssertionError("must not send private-record question to API")
    r = answer_open("What is my account balance?", Fake(), True, True)
    assert r["status"] == "private_data"


def test_general_question_uses_llm_without_seven_topic_limit():
    class Fake:
        configured = True
        def generate_general(self, question, conversation=None):
            return {"answer": "A Gaussian distribution is a continuous bell-shaped distribution."}
    r = answer_open("Explain a Gaussian distribution", Fake(), True, False)
    assert r["status"] == "answered"
    assert "Gaussian" in r["answer"]


def test_failed_grounded_search_falls_back_to_relevant_housing():
    from src.model import ProviderError
    class Fake:
        configured = True
        def generate_grounded(self, *args, **kwargs):
            raise ProviderError("Gemini Search HTTP 429")
    r = answer_open("How do I request a room change at UMBC?", Fake(), True, True)
    assert "429" in r["provider_error"]
    assert r["sources"][0]["resource_id"] == "reslife_room_change"


def test_long_multi_part_question_is_accepted_and_not_blocked():
    q = ("I am an F-1 graduate student at UMBC with 9 credits and an on-campus job. " * 4 +
         "1. Can I withdraw to 6 credits? 2. Would a W grade affect my GPA? 3. Which offices must I contact?")
    assert len(q) > 300
    class Fake:
        configured = True
        def generate(self, question, retrieved, conversation=None):
            return {"answer": "partial", "source_ids": [retrieved[0]["resource_id"]], "steps": [], "answerable": False}
        def generate_grounded(self, question, conversation=None, campus=True, excerpts=None):
            return {"answer": "## 1. Withdrawing", "search_queries": [],
                    "sources": [{"title": "ice.gov", "url": "https://vertexaisearch.cloud.google.com/x", "official": True}]}
    r = answer_open(q, Fake(), True, True)
    assert r["status"] == "answered"
    assert r["path"] == "hybrid: Gemini web-grounded UMBC search"


def test_federal_gov_sources_count_as_official():
    from src.grounded_model import _is_official
    assert _is_official("https://vertexaisearch.cloud.google.com/x", "studyinthestates.dhs.gov", True)
    assert not _is_official("https://vertexaisearch.cloud.google.com/x", "reddit.com", True)


def test_search_quota_error_gives_labelled_unverified_answer():
    from src.model import ProviderError
    class Fake:
        configured = True
        def generate(self, *a, **k):
            raise ProviderError("Provider HTTP 429")
        def generate_grounded(self, *a, **k):
            raise ProviderError("Gemini Search HTTP 429: quota")
        def generate_general(self, question, conversation=None):
            return {"answer": "Talk to your ISSS advisor before dropping below full time."}
    r = answer_open("Can an F-1 student at UMBC drop to 6 credits?", Fake(), True, True)
    assert "Not verified" in r["answer"] and "quota" in r["answer"]
    assert "ISSS advisor" in r["answer"]


def test_grounded_search_retries_once_on_429(monkeypatch):
    import src.grounded_model as gm
    monkeypatch.setattr(gm.time, "sleep", lambda s: None)
    calls = []
    def handler(req):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "1"})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "OK"}]},
                                  "groundingMetadata": {"groundingChunks": []}}]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = ChatCompletionAdapter(api_key="k", model="gemini-3.6-flash")
        assert generate_grounded(adapter, "q", client=client)["answer"] == "OK"
    assert len(calls) == 2


def test_grounded_answer_gets_numbered_citations_and_todays_date():
    captured = {}
    answer = "Withdrawal deadline passed — see registrar. Talk to ISSS first."
    first_end = len("Withdrawal deadline passed — see registrar.".encode("utf-8"))
    def handler(req):
        captured["body"] = req.content.decode()
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": answer}]},
            "groundingMetadata": {
                "groundingChunks": [{"web": {"uri": "https://registrar.umbc.edu/calendar/", "title": "umbc.edu"}},
                                    {"web": {"uri": "https://isss.umbc.edu/", "title": "umbc.edu"}}],
                "groundingSupports": [{"segment": {"endIndex": first_end}, "groundingChunkIndices": [0]},
                                      {"segment": {"endIndex": len(answer.encode())}, "groundingChunkIndices": [1]}]}}]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = ChatCompletionAdapter(api_key="k", model="gemini-3.6-flash")
        result = generate_grounded(adapter, "When is the withdrawal deadline at UMBC?", client=client)
    assert result["answer"] == "Withdrawal deadline passed — see registrar. [1] Talk to ISSS first. [2]"
    assert [s["number"] for s in result["sources"]] == [1, 2]
    from src.grounded_model import today_text
    assert "TODAY'S DATE is " + today_text() in captured["body"]


def test_search_with_only_non_official_sources_is_shown_with_warning():
    class Fake:
        configured = True
        def generate(self, *a, **k):
            return {"answer": "x", "source_ids": [], "steps": [], "answerable": False}
        def generate_grounded(self, *a, **k):
            return {"answer": "True Grit's is the main dining hall.", "search_queries": [],
                    "sources": [{"title": "dineoncampus.com", "url": "https://dineoncampus.com/umbc", "official": False}]}
    r = answer_open("Where is UMBC dining services?", Fake(), True, True)
    assert r["status"] == "answered"
    assert "official umbc.edu page" in r["answer"] and "True Grit" in r["answer"]
    assert r["sources"][0]["url"] == "https://dineoncampus.com/umbc"
