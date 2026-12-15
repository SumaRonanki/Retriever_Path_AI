"""Read the public UMBC Story Explorer on demand (no Gemini key required).

Only retrieves the current public stories index and links back to UMBC.
No external search engine, hidden credentials, or invented publication dates.
"""
from __future__ import annotations

from datetime import datetime, timezone
import re
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

NEWS_INDEX = "https://umbc.edu/stories/all/"
DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2},\s+20\d{2}\b",
    re.IGNORECASE,
)
MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


class NewsUnavailable(RuntimeError):
    """News could not be fetched or parsed reliably."""


def _official_story_link(href: str) -> str | None:
    if not href:
        return None
    link = urljoin(NEWS_INDEX, href)
    parsed = urlparse(link)
    if parsed.scheme != "https" or parsed.hostname not in {"umbc.edu", "www.umbc.edu"}:
        return None
    bits = [segment for segment in parsed.path.split("/") if segment]
    if len(bits) != 2 or bits[0] != "stories" or bits[1] in {"all", "feed", "page", "category"}:
        return None
    return link


def _date(text: str):
    for match in DATE_RE.finditer(text):
        raw = match.group(0).replace(".", "")
        month = MONTHS.get(raw[:3].lower())
        numbers = re.search(r"\b(\d{1,2}),\s*(20\d{2})", raw)
        if month and numbers:
            try:
                return datetime(int(numbers.group(2)), month, int(numbers.group(1))).date()
            except ValueError:
                continue
    return None


def parse_story_index(html: str, limit: int = 5) -> list[dict]:
    """Parse dated stories; do not treat navigation links as news articles."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    seen = set()
    for anchor in soup.select("h2 a[href], h3 a[href], h4 a[href]"):
        link = _official_story_link(anchor.get("href", ""))
        title = anchor.get_text(" ", strip=True)
        if not link or link in seen or len(title) < 12:
            continue
        heading = anchor.find_parent(["h2", "h3", "h4"])
        if heading is None:
            continue
        published = None
        container = heading
        for _ in range(6):
            container = container.parent
            if container is None or container.name in {"body", "html"}:
                break
            text = container.get_text(" ", strip=True)
            # Use the smallest ancestor containing the headline AND a date.
            # Large ancestors can contain multiple unrelated story dates.
            if len(text) > 1100:
                break
            parsed_date = _date(text)
            if parsed_date:
                published = parsed_date
                break
        if published is None:
            continue
        rows.append({"title": title, "date": published.isoformat(), "url": link})
        seen.add(link)
    rows.sort(key=lambda row: row["date"], reverse=True)
    return rows[:limit]


def fetch_latest_stories(limit: int = 5, client: httpx.Client | None = None) -> dict:
    """Fetch official UMBC stories. Caller can pass MockTransport-based client for tests."""
    try:
        if client is None:
            with httpx.Client(follow_redirects=True, timeout=15.0) as transport:
                response = transport.get(
                    NEWS_INDEX, headers={"User-Agent": "RetrieverPathAI-StudentPrototype/1.1 (public UMBC news index)"}
                )
        else:
            response = client.get(NEWS_INDEX)
        response.raise_for_status()
        if not response.content:
            raise NewsUnavailable("The official stories page returned no HTML.")
        articles = parse_story_index(response.text, limit=limit)
        if not articles:
            raise NewsUnavailable("The official stories page did not contain identifiable dated articles.")
        return {"articles": articles, "checked_at": datetime.now(timezone.utc).isoformat(), "source": NEWS_INDEX}
    except (httpx.RequestError, httpx.HTTPStatusError) as exc:
        raise NewsUnavailable("The official UMBC stories page could not be reached or returned an HTTP error.") from exc


def answer_live_news(question: str, client: httpx.Client | None = None) -> dict:
    """Answer recent UMBC stories without claiming campus-wide exhaustiveness."""
    try:
        data = fetch_latest_stories(limit=8, client=client)
        articles = data["articles"]
        q = question.casefold()
        if any(word in q for word in ("residential", "housing", "dorm", "reslife")):
            matches = [a for a in articles if re.search(r"\b(housing|resident|residential|dorm|apartment|campus life)\b", a["title"], re.I)]
            scoped = "Residential Life"
        elif any(word in q for word in ("career center", "internship", "handshake", "jobs")):
            matches = [a for a in articles if re.search(r"\b(career|job|internship|recruit|employment|workforce)\b", a["title"], re.I)]
            scoped = "Career Center"
        else:
            matches = articles
            scoped = None
        if scoped and not matches:
            answer = (f"I checked the latest {len(articles)} dated headlines on UMBC's public Story Explorer, "
                      f"but could not verify a specific {scoped} article among those headlines. "
                      "This does not mean the office has no new announcements. Visit its official website, "
                      "or check the full UMBC Story Explorer below.")
        else:
            top = matches[:5]
            label = f"recent UMBC stories mentioning {scoped}" if scoped else "latest dated stories listed on UMBC Story Explorer"
            lines = [f"Here are the {label} (checked live; UTC {data['checked_at'][:16].replace('T', ' ')}):"]
            for i, row in enumerate(top, 1):
                safe_title = row["title"].replace("[", "\\[").replace("]", "\\]")
                lines.append(f"{i}. **{row['date']}** — [{safe_title}]({row['url']})")
            lines.append("This covers the official Story Explorer index, not every UMBC department or myUMBC announcement.")
            answer = "\n\n".join(lines)
        return {"status": "answered", "answer": answer, "steps": [],
                "sources": [{"title": "UMBC Story Explorer — All Stories", "url": NEWS_INDEX}],
                "retrieved": [], "route": {}, "path": "hybrid: official UMBC live news", "mode": "live official-page news",
                "checked_at": data["checked_at"], "articles_count": len(articles)}
    except NewsUnavailable as exc:
        return {"status": "unavailable", "answer": (
                    "I couldn't retrieve the current UMBC stories page right now, so I can't verify the latest headline. "
                    "Please check UMBC's official Story Explorer using the link below. "
                    "No saved article is being presented as current."),
                "steps": [], "sources": [{"title": "UMBC Story Explorer — All Stories", "url": NEWS_INDEX}],
                "retrieved": [], "route": {}, "path": "hybrid: official news fetch failed",
                "mode": "live news unavailable", "news_error": str(exc)}
