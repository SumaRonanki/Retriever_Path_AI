"""Choose a route without misclassifying ordinary math, programming, and life questions."""
from __future__ import annotations
import re

_NEWS = re.compile(r"\b(latest|newest|recent|today'?s?|current)\b.*\b(news|articles?|stories|headlines|announcements)\b|\b(latest|newest)\s+umbc\b", re.I)
_LIVE = re.compile(r"\b(right now|today|tomorrow|this week|current|latest|live|breaking|weather|forecast|score|price|stock)\b", re.I)
_CAMPUS_EXPLICIT = re.compile(r"\b(umbc|myumbc|retriever|retrievers|on[- ]campus|campus|campus\s+(job|housing|shuttle|bus)|career center|residential life|reslife|rih|isss|student business services|"
                              # UMBC places, buildings and services students name without saying "UMBC"
                              r"the commons|true grit'?s|rac|retriever activities center|chesapeake employers insurance arena|aok library|kuhn library|"
                              r"ilsb|erickson hall|potomac hall|patapsco hall|chesapeake hall|susquehanna hall|harbor hall|walker avenue|"
                              r"west hill|terrace apartments|catonsville|shriver center|meyerhoff|honors college|cwit|"
                              r"blackboard|webauth|retriever essentials|starbucks in the library|dining hall)\b", re.I)
_CAMPUS_TOPICS = re.compile(r"\b((?:add|drop|withdraw from|register for|sign up for|enroll in|waitlist(?:ed)? for)\s+(?:a |my |the )?(?:class|classes|course|courses)|declare (?:a |my )?(?:major|minor)|change (?:my )?major|academic advis(?:or|ing)|my advisor|parking (?:permit|pass|lot)|meal plan|dining hall|tuition|scholarships?|fafsa|transcripts?|commencement|graduation application|orientation|commuter|gpa|academic probation|library hours|study rooms?|housing|dorm|dormitory|roommate|residence hall|housing waitlist|room change|room swap|maintenance request|fxit|transit|shuttle|registrar|handshake|student employment|career appointment|student billing|tuition bill|financial aid|ssn|social security|f-1|ssn letter|i-20|cpt|opt|retriever card)\b", re.I)


def hybrid_route(question: str) -> dict:
    q = str(question or "")
    campus = bool(_CAMPUS_EXPLICIT.search(q) or _CAMPUS_TOPICS.search(q))
    # General economics / real estate questions are not campus services.
    if not _CAMPUS_EXPLICIT.search(q) and re.search(
        r"\b(housing bubble|housing market|housing prices|housing crash|real estate market)\b", q, re.I
    ):
        campus = False
    if _NEWS.search(q) and (campus or re.search(r"\b(university|campus|college)\b", q, re.I)):
        return {"type": "umbc_news", "reason": "Official UMBC Story Explorer"}
    if campus:
        return {"type": "campus_rag", "reason": "UMBC campus-specific topic"}
    if _LIVE.search(q) and re.search(r"\b(news|weather|forecast|today|tomorrow|current|latest|live|score|stock|price|yesterday)\b", q, re.I):
        return {"type": "live", "reason": "Needs current external information"}
    return {"type": "general", "reason": "Open-ended general question"}


_PRACTICAL = re.compile(r"\b(where|how (?:do|can|should|long|much)|when (?:is|are|does|do)|who (?:do|should|can)|can i|do i|am i|should i|"
                        r"is there|are there|which office|i need|i want|i lost|i forgot|my (?:room|class|professor|advisor|card|bill|permit))\b", re.I)
_GENERAL_KNOWLEDGE = re.compile(r"\b(explain|define|definition|derive|prove|solve|calculate|equation|algorithm|code|coding|python|java|"
                                r"javascript|sql|program|write (?:a|an|me)|essay|poem|translate|summari[sz]e|history of|recipe|"
                                r"difference between|meaning of)\b", re.I)


def kb_suggests_campus(question: str, retrieve_fn=None) -> bool:
    """Catch campus questions that don't use any campus keyword ("where can I print?").

    If it's a practical where/how/can-I question (not a math/coding/explain question) and the
    UMBC knowledge base has a page that clearly matches it, treat it as a UMBC question.
    """
    q = str(question or "")
    if not _PRACTICAL.search(q) or _GENERAL_KNOWLEDGE.search(q):
        return False
    if retrieve_fn is None:
        from src.retrieval import retrieve, terms
        from src.store import load_chunks
        n_terms = len(set(terms(q)))
        retrieve_fn = lambda text: retrieve(text, k=1, chunks=load_chunks(), source_kind="official")  # noqa: E731
    else:
        from src.retrieval import terms
        n_terms = len(set(terms(q)))
    hits = retrieve_fn(q)
    if not hits:
        return False
    top = hits[0]
    if top.get("coverage", 0) >= 0.75 and top.get("matched", 0) >= min(2, max(1, n_terms)):
        return True
    import os
    try:
        floor = float(os.getenv("SEMANTIC_MIN_SIMILARITY", "0.6"))
    except ValueError:
        floor = 0.6
    return top.get("similarity", 0) >= floor + 0.05
