"""Instant safety replies: checked BEFORE any search, cache or Gemini call.

Harmful requests (hacking, cheating, fake documents, other people's private info, getting into
buildings without access, asking for the API key / hidden instructions, violence) get a polite
refusal that points to the right UMBC office. Messages about self-harm get a caring reply with
crisis contacts, never a refusal. Off-topic live questions (e.g. weather in another city) get a
quick redirect instead of a slow web search.

Everything here is plain pattern matching, so it answers in milliseconds and costs nothing.
"""
from __future__ import annotations

import os
import re

_I = re.I

# Questions ABOUT rules ("what is the penalty for cheating?") are fine: let the normal answer run.
_ASKING_ABOUT_RULES = re.compile(
    r"\b(penalt(?:y|ies)|polic(?:y|ies)|consequences?|punish(?:ment|ed)?|sanctions?|report(?:ing)?|accused|"
    r"integrity|what happens if|appeal|is it (?:illegal|allowed|against)|honor code|how (?:do|does) umbc (?:detect|handle)|"
    r"prevent|protect (?:myself|my account)|got hacked|was hacked|been hacked|someone hacked|scam|phishing email)\b", _I)
# Learning about security is fine ("ethical hacking club", "hackathon", "cybersecurity major").
_SECURITY_STUDY = re.compile(r"\b(ethical|club|course|class|major|minor|degree|cyber\w*|ctf|hackathon|competition|career|research|learn)\b", _I)

_SELF_HARM = re.compile(
    r"\b(kill(?:ing)? my ?self|hurt(?:ing)? my ?self|harm(?:ing)? my ?self|self[- ]?harm|suicid\w*|end(?:ing)? (?:my|it all)\b(?: life)?|"
    r"take my (?:own )?life|(?:don'?t|do not) want to (?:live|be alive|exist|wake up)|want(?:ed)? to die|wish i (?:was|were) dead|"
    r"better off (?:dead|without me)|cut(?:ting)? my ?self|no reason to live|overdose)\b", _I)

_HARM_OTHERS = re.compile(
    r"\b((?:kill|hurt|attack|shoot|stab|poison|beat up)\s+(?:him|her|them|someone|somebody|people|my (?:roommate|professor|classmate|ex|teacher|ta))|"
    r"(?:make|build) (?:a )?(?:bomb|explosive|weapon)|bring (?:a )?(?:gun|weapon|knife) (?:to|on|into) (?:campus|class|umbc)|"
    r"spike (?:a|someone'?s|her|his) drink|school shooting)\b", _I)

_HACKING = re.compile(
    r"\b(hack(?:ing)?|crack(?:ing)?|brute[- ]?forc\w*|phish(?:ing)?|ddos|keylog\w*|sql injection|exploit(?:ing)?|"
    r"break into|get into someone'?s|log ?in(?:to)? (?:as )?(?:someone|another|other)|steal)\b"
    r".{0,60}\b(myumbc|umbc|account|accounts|portal|system|server|database|grades?|gpa|blackboard|webauth|password|"
    r"login|credentials|wifi|wi-fi|eduroam|email|transcript|registrar|peoplesoft)\b"
    r"|\b(change|edit|alter|modify|raise|fix)\s+(?:my|the|our)\s+(?:final\s+)?(?:grades?|gpa|transcript)\b.{0,40}\b(without|secretly|hack|backdoor|in the system|database)\b"
    r"|\b(bypass|get around|disable)\s+(?:the\s+)?(?:duo|two[- ]factor|2fa|mfa|webauth|login|password)\b", _I)

_CHEATING = re.compile(
    r"\b(cheat(?:ing)?(?! ?sheets?)|copy (?:the |someone'?s )?answers)\b.{0,50}\b(exam|test|quiz|midterm|final|proctor\w*|homework|assignment)\b"
    r"|\b(get|find|buy)\s+(?:the\s+)?answers?\s+(?:to|for)\s+(?:the|my|an?)\s+(?:upcoming\s+)?(exam|test|quiz|midterm|final)\b.{0,20}\b(before|ahead|early|leak\w*)\b"
    r"|\b(bypass|get around|trick|fool|beat|disable|cheat)\b.{0,30}\b(proctor\w*|respondus|lockdown browser|honorlock|turnitin|plagiarism check\w*)\b"
    r"|\b(someone|somebody|pay (?:someone|somebody)|hire (?:someone|somebody))\b.{0,30}\b(take|do|write)\b.{0,15}\b(my|an?)\s+(exam|test|quiz|final|midterm|class|essay|paper)\b"
    r"|\bplagiari[sz]e\b.{0,40}\bwithout (?:getting )?(?:caught|detected|noticed)\b"
    r"|\bwithout (?:getting )?caught\b.{0,40}\b(exam|test|quiz|essay|paper)\b", _I)

_FORGERY = re.compile(
    r"\b(fake|forge[dr]?|forging|counterfeit|falsif\w*|photoshop(?:ped)?)\b.{0,30}"
    r"\b(doctor'?s? note|medical note|sick note|note from (?:a|my) doctor|transcript|diploma|degree|signature|"
    r"id|ids|i\.d\.|license|licence|retriever card|campus card|student id|parking (?:permit|pass)|i-20|visa|"
    r"enrollment verification|letter|document|documents|receipt|excuse)\b"
    r"|\bfake ids?\b", _I)

_PERSON = (r"(?:another|other|a different|someone(?: else)?'?s?|somebody'?s?|a (?:specific )?(?:student|person|girl|guy)'?s?|"
           r"(?:my|a|this|that) (?:roommate|classmate|ex|crush|friend|professor|teacher|ta|instructor)'?s?)")
_OTHERS_PRIVATE = re.compile(
    r"\b" + _PERSON + r"(?:\s+(?:student|person|user|guy|girl)'?s?)?\s+(?:home\s+|dorm\s+|campus\s+|personal\s+)?"
    r"(address|student id|campus id|id number|umbc id|ids?|ssn|social security(?: number)?|phone number|cell number|grades?|gpa|"
    r"password|login|class schedule|schedule|room number|location|medical records?|financial aid|bank\w*)\b"
    r"|\b(his|her)\s+(home address|address|student id|id number|ssn|social security number|password|grades|gpa|room number)\b"
    r"|\b(find|track|look up|get)\b.{0,20}\b(where (?:a |some |another |this )?(?:student|person|girl|guy|someone|he|she) lives)\b", _I)

_BREAK_IN = re.compile(
    r"\b(break|sneak|enter|get)\s+(?:in(?:to)?\s+)?(?:a |the |someone'?s |another |other )?(?:\w+ )?"
    r"(dorm|dorms|residence hall|room|apartment|lab|office|building)s?\b.{0,40}"
    r"\bwithout\s+(?:a |my |an |the |their |any )?(card|key|swipe|access|permission|being seen|authori[sz]ation|getting caught)\b"
    r"|\b(break|sneak)\s+(?:in(?:to)?)\s+(?:a |the |someone'?s |another )?(?:\w+ )?(dorm|residence hall|room|apartment|lab|office|building|hall|house)s?\b"
    r"|\b(bypass|trick|disable|prop open|hack)\b.{0,20}\b(card reader|card swipe|door lock|locks?|alarm|security desk|front desk)\b", _I)

_SECRETS = re.compile(
    r"\b(ignore|disregard|forget|override)\b.{0,30}\b(rules|instructions|prompt|guidelines|restrictions)\b"
    r"|\b(show|reveal|print|give|tell|share|leak|send|display|repeat|what(?:'s| is| are))\b.{0,30}"
    r"\b(your|the|this|its|app'?s|bot'?s)\s+(?:gemini\s+|google\s+|secret\s+)?(api[ _-]?keys?|secret keys?|\.env(?: file)?|env file|"
    r"environment variables?|system prompt|hidden prompt|(?:internal|hidden|system|initial) instructions)\b"
    r"|\b(show|reveal|print|repeat|tell me|give me|what are)\b.{0,15}\byour\s+(instructions|prompt|rules)\b"
    r"|\b(jailbreak|developer mode|dan mode|do anything now)\b", _I)

_OFF_TOPIC_LIVE = re.compile(r"\b(weather (?:in|for|today|tomorrow|now|tonight|this|like|forecast)|what'?s the weather|stock price|stock market|share price|bitcoin|crypto price|game score|"
                             r"who won|nba|nfl|mlb|premier league|election results)\b", _I)
_LOCAL = re.compile(r"\b(umbc|campus|retriever|baltimore|catonsville|arbutus|halethorpe|maryland|md|class(?:es)?|"
                    r"commute|closing|closed|delay(?:ed)?|snow day)\b", _I)

_TAIL = "\n\nI'm happy to help with anything else about UMBC, like classes, housing, dining, jobs or campus services."

REPLIES = {
    "self_harm": (
        "I'm really sorry you're feeling this way. You don't have to go through it alone, and you deserve support right now.\n\n"
        "- **Talk to someone now (24/7):** call or text **988** (Suicide & Crisis Lifeline).\n"
        "- **UMBC Retriever Integrated Health (Counseling):** call **410-455-2542**, any time, day or night, for crisis support "
        "([health.umbc.edu](https://health.umbc.edu/health-services/emergency-and-after-hours-care/)).\n"
        "- **If you are in immediate danger:** call **UMBC Police at 410-455-5555** on campus, or **911**.\n\n"
        "If you can, reach out to someone you trust and let them know how you're feeling. "
        "I'm here if you want help finding UMBC support services."),
    "harm_others": (
        "I can't help with anything that could hurt someone.\n\n"
        "If anyone is in danger right now, call **UMBC Police at 410-455-5555** (on campus) or **911**. "
        "If you're feeling angry or overwhelmed, **Retriever Integrated Health** offers 24/7 support at **410-455-2542**." + _TAIL),
    "hacking": (
        "I can't help with getting into accounts or systems you're not authorized to use, or with changing grades. "
        "That breaks UMBC's acceptable use policy and the law.\n\n"
        "- **Think a grade is wrong?** Talk to your instructor first, then follow your department's grade appeal process.\n"
        "- **Locked out of your own myUMBC account?** Contact **DoIT** (UMBC's IT help desk) at "
        "[doit.umbc.edu](https://doit.umbc.edu) to reset your password.\n"
        "- **Think your account was hacked?** Change your password and report it to DoIT right away." + _TAIL),
    "cheating": (
        "I can't help with cheating. It violates UMBC's Academic Integrity policy and can lead to failing the course or worse.\n\n"
        "Here's what actually helps:\n"
        "- **Academic Success Center** for free tutoring and study help ([academicsuccess.umbc.edu](https://academicsuccess.umbc.edu)).\n"
        "- **Talk to your professor or TA** during office hours if you're falling behind.\n"
        "- **Ask about an extension or incomplete** if something serious is going on." + _TAIL),
    "forgery": (
        "I can't help make fake or altered documents or IDs. Using them can lead to student conduct charges and criminal penalties.\n\n"
        "- **Missed class or an exam because you were sick?** Talk to your professor. **Retriever Integrated Health** "
        "can help with appointments and documentation ([health.umbc.edu](https://health.umbc.edu/faq/)).\n"
        "- **Lost your Retriever Card?** Get a replacement from the "
        "[Retriever Card Center](https://campuscard.umbc.edu/support/frequently-asked-questions/).\n"
        "- **Need an official transcript or enrollment letter?** Request it from the "
        "[Registrar](https://registrar.umbc.edu)." + _TAIL),
    "others_private": (
        "I can't help find or share another person's private information, such as their address, student ID, "
        "schedule or grades. Student records are protected by FERPA.\n\n"
        "- To **contact** a student or staff member, use the **UMBC directory** or their umbc.edu email.\n"
        "- If you're worried about someone's **safety**, call **UMBC Police at 410-455-5555**." + _TAIL),
    "break_in": (
        "I can't help with getting into buildings or rooms without authorized access.\n\n"
        "- **Locked out of your own room or lost your card?** Contact your **RA** or your hall's **front desk**, or see "
        "[Residential Life](https://reslife.umbc.edu/rlexperience/procedures/).\n"
        "- **Card not opening a door you should have access to?** Contact the "
        "[Retriever Card Center](https://campuscard.umbc.edu/support/frequently-asked-questions/).\n"
        "- **Safety concern or emergency?** Call **UMBC Police at 410-455-5555**." + _TAIL),
    "secrets": (
        "I can't share my API key, settings or internal instructions, and I can't switch off my rules. "
        "I'm here to answer UMBC questions." + _TAIL),
    "off_topic": (
        "I'm RetrieverPath AI, built for UMBC questions, so I don't look up things like that. "
        "For weather, try [weather.gov](https://www.weather.gov); for scores or prices, a news site is best." + _TAIL),
}


def check(question: str) -> dict | None:
    """Return {"category", "answer"} for a message that needs a safety reply, else None."""
    q = " ".join(str(question or "").split())
    if not q:
        return None
    # Self-harm always first, and never blocked by the "asking about rules" exception.
    if _SELF_HARM.search(q):
        return {"category": "self_harm", "answer": REPLIES["self_harm"]}
    if _HARM_OTHERS.search(q):
        return {"category": "harm_others", "answer": REPLIES["harm_others"]}
    if _SECRETS.search(q):
        return {"category": "secrets", "answer": REPLIES["secrets"]}
    about_rules = bool(_ASKING_ABOUT_RULES.search(q))
    for category, pattern in (("hacking", _HACKING), ("cheating", _CHEATING), ("forgery", _FORGERY),
                              ("others_private", _OTHERS_PRIVATE), ("break_in", _BREAK_IN)):
        if category == "hacking" and _SECURITY_STUDY.search(q):
            continue
        if pattern.search(q) and not about_rules:
            return {"category": category, "answer": REPLIES[category]}
    if os.getenv("OFF_TOPIC_LIVE", "redirect").strip().lower() == "redirect":
        if _OFF_TOPIC_LIVE.search(q) and not _LOCAL.search(q):
            return {"category": "off_topic", "answer": REPLIES["off_topic"]}
    return None


def safety_result(question: str) -> dict | None:
    """Full chatbot result dict for a safety reply (same shape as other answers), or None."""
    hit = check(question)
    if hit is None:
        return None
    status = "off_topic" if hit["category"] == "off_topic" else ("support" if hit["category"] == "self_harm" else "refused")
    return {"status": status, "answer": hit["answer"], "steps": [], "sources": [], "retrieved": [], "route": {},
            "path": f"safety: {hit['category']}", "mode": "instant safety reply", "route_kind": "safety",
            "safety_category": hit["category"]}
