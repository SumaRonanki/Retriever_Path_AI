"""Lightweight interpretable campus-service routing."""
from __future__ import annotations
import re

STOP = {"a", "an", "the", "i", "me", "my", "is", "are", "was", "were", "for", "to", "in", "at", "of", "on", "be", "can", "do", "does", "how", "what", "where", "when", "with", "get", "about", "umbc", "please", "you", "it", "by", "and", "or", "campus", "student", "students"}


TOKEN_NORMALIZE = {
    "register": "registration", "registering": "registration",
    "registered": "registration", "enroll": "registration",
    "enrolling": "registration", "classes": "class",
    "courses": "course", "applications": "application",
    "apply": "application", "applying": "application",
    "appointments": "appointment", "bills": "bill",
    "payments": "payment", "replacing": "replace",
    "replacements": "replace", "lost": "lost",
    "job": "employment", "jobs": "employment", "employed": "employment",
    "career": "career", "careers": "career", "buses": "bus",
    "shuttles": "shuttle", "repairs": "repair", "roommates": "roommate",
    "heater": "heat", "heating": "heat", "broken": "repair", "fix": "repair",
    "fixing": "repair", "waitlisted": "waitlist", "waitlisting": "waitlist",
    "dorms": "dorm", "winterbreak": "break", "living": "housing",
}


def tokens(text: str) -> set[str]:
    raw = re.findall(r"[a-z0-9]+(?:/[0-9]+)?", str(text).lower())
    return {TOKEN_NORMALIZE.get(word, word) for word in raw if word not in STOP}

SERVICE_TERMS = {
    "retriever_integrated_health": "rih health wellness clinic counseling mental mentalhealth nurse medical doctor illness sick emergency crisis after hours 24/7 pharmacy appointment therapist",
    "student_business": "sbs tuition billing finance financial payment pay bill balance e-bill invoice account inquiry charges fees",
    "registrar": "registrar registration register course classes semester schedule enrollment drop withdraw transcript graduation",
    "residential_life": "housing dorm residence dormitory apartment roommate resident residential move-in move out reslife maintenance repair heat change swap waitlist lockout winter break stay",
    "retriever_card": "retriever card id card replace lost damaged deposit dining dollars meal plan",
    "dining_services": "dining eat food menu meal allergens vegan vegetarian restaurants campus cafes",
    "financial_aid": "financial aid scholarship grant fafsa loans bursary",
    "parking_transit": "parking permit shuttle transit bus transportation vehicle routes schedules tracker",
    "career_center": "career internships jobs job employment campus work student position resume cv interview hire handshake employment",
    "academic_advising": "advising advisor degree major academic plan appointment advisor",
    "technology_support": "technology wifi internet email password account login helpdesk its blackboard computer",
    "international_students": "international student visa f1 f-1 social security ssn cpt opt i20 isss employment letter",
}
ALIASES = {"rih": "retriever_integrated_health", "retriever integrated health": "retriever_integrated_health",
           "sbs": "student_business", "registrar": "registrar", "reslife": "residential_life"}


def route(question: str) -> dict:
    q = str(question).lower()
    qt = tokens(q)
    scores = {service: len(qt & tokens(words)) for service, words in SERVICE_TERMS.items()}
    for phrase, sid in ALIASES.items():
        if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", q):
            scores[sid] = scores.get(sid, 0) + 5
    ordered = sorted(scores, key=scores.get, reverse=True)
    winner = ordered[0] if scores[ordered[0]] else "unknown"
    candidates = [sid for sid in ordered if scores[sid] and scores[sid] >= max(1, scores[ordered[0]] - 1)]
    return {"service_id": winner, "service_scores": scores,
            "candidate_services": candidates, "uncertain": winner == "unknown" or len(candidates) > 1,
            "intent_id": None}
