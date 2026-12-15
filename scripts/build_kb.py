"""Crawl public UMBC web pages into a local knowledge base for RetrieverPath AI.

Run this on your own computer (it needs normal internet access):

    python scripts/build_kb.py                 # default: up to 3000 pages
    python scripts/build_kb.py --max-pages 8000 --delay 0.5
    python scripts/build_kb.py --resume        # continue an interrupted crawl

What it does
- Starts from the student-service sites listed in SEEDS plus each site's sitemap.
- Follows links only to *.umbc.edu hosts.
- Obeys robots.txt (including Crawl-delay) and waits between requests to each host.
- Skips login/portal pages, search pages, calendars with endless pages, and images/videos.
- Also reads public PDFs (forms, policies, handbooks) unless you pass --no-pdf.
- Keeps headings and turns <ol>/<ul> lists into "1. ..." / "- ..." lines so the bot can
  show real numbered steps.
- Writes data/kb/umbc_pages.jsonl (raw page text, used for --resume),
  data/kb/umbc_resources.json and data/kb/umbc_chunks.json (used by the app).

Only public pages are fetched. Do not point this at password-protected systems.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import deque
from pathlib import Path
from urllib import robotparser
from urllib.parse import urldefrag, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = Path(__file__).resolve().parents[1]
KB_DIR = ROOT / "data" / "kb"
USER_AGENT = "RetrieverPathAI-StudentProject/1.0 (unofficial UMBC student chatbot; polite crawler)"

# Student-facing UMBC sites. Hosts that don't exist are simply skipped.
SEEDS = [
    "https://umbc.edu/",
    "https://reslife.umbc.edu/",
    "https://registrar.umbc.edu/",
    "https://sbs.umbc.edu/",
    "https://financialaid.umbc.edu/",
    "https://careers.umbc.edu/",
    "https://transit.umbc.edu/",
    "https://parking.umbc.edu/",
    "https://isss.umbc.edu/",
    "https://health.umbc.edu/",
    "https://campuscard.umbc.edu/",
    "https://dining.umbc.edu/",
    "https://library.umbc.edu/",
    "https://catalog.umbc.edu/",
    "https://advising.umbc.edu/",
    "https://academicadvising.umbc.edu/",
    "https://undergraduate.umbc.edu/",
    "https://gradschool.umbc.edu/",
    "https://admissions.umbc.edu/",
    "https://doit.umbc.edu/",
    "https://police.umbc.edu/",
    "https://sds.umbc.edu/",
    "https://lrc.umbc.edu/",
    "https://orientation.umbc.edu/",
    "https://studentlife.umbc.edu/",
    "https://about.umbc.edu/",
    "https://wellness.umbc.edu/",
    "https://recreation.umbc.edu/",
    "https://bookstore.umbc.edu/",
]

# Map a host to the service ids used by src/router.py (helps routing-aware search).
HOST_SERVICE = {
    "health": "retriever_integrated_health", "wellness": "retriever_integrated_health",
    "sbs": "student_business", "registrar": "registrar", "catalog": "registrar",
    "reslife": "residential_life", "campuscard": "retriever_card", "dining": "dining_services",
    "financialaid": "financial_aid", "transit": "parking_transit", "parking": "parking_transit",
    "careers": "career_center", "advising": "academic_advising", "academicadvising": "academic_advising",
    "undergraduate": "academic_advising", "doit": "technology_support", "isss": "international_students",
}

SKIP_PATH = re.compile(
    r"(/wp-admin|/wp-login|/wp-json|/login|/logout|/signin|/sso|/cas/|/shibboleth|/feed/?$|/xmlrpc|"
    r"/search|[?&](s|q|search|replytocom|share|print)=|/calendar/|/events/\d|/tag/|/author/|/page/\d+)",
    re.I,
)
SKIP_EXT = re.compile(r"\.(docx?|xlsx?|pptx?|zip|jpe?g|png|gif|svg|webp|mp4|mp3|mov|ics|css|js|xml|json)$", re.I)
INCLUDE_PDF = True  # turned off with --no-pdf
MAX_PDF_BYTES = 15_000_000
MAX_PDF_PAGES = 80
SKIP_HOSTS = re.compile(r"^(my|my3|webauth|login|auth|blackboard|bb|lms|mail|apps|vpn|ssb|banner|peoplesoft|csprd)\.", re.I)


def is_umbc(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == "umbc.edu" or host.endswith(".umbc.edu")


def normalize(url: str) -> str | None:
    url, _ = urldefrag(url.strip())
    p = urlparse(url)
    if p.scheme not in {"http", "https"} or not is_umbc(url):
        return None
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if SKIP_HOSTS.match(host) or SKIP_EXT.search(p.path) or SKIP_PATH.search(p.path + ("?" + p.query if p.query else "")):
        return None
    if not INCLUDE_PDF and p.path.lower().endswith(".pdf"):
        return None
    path = p.path or "/"
    query = ("?" + p.query) if p.query else ""
    return f"https://{host}{path}{query}"


class Robots:
    def __init__(self, client: httpx.Client):
        self.client = client
        self.cache: dict[str, robotparser.RobotFileParser | None] = {}
        self.sitemaps: dict[str, list[str]] = {}

    def get(self, host: str):
        if host not in self.cache:
            rp = robotparser.RobotFileParser()
            try:
                r = self.client.get(f"https://{host}/robots.txt", timeout=15)
                if r.status_code == 200:
                    rp.parse(r.text.splitlines())
                    self.sitemaps[host] = [line.split(":", 1)[1].strip() for line in r.text.splitlines()
                                           if line.lower().startswith("sitemap:")]
                elif r.status_code in (401, 403):
                    rp.disallow_all = True
                else:
                    rp.allow_all = True
            except httpx.HTTPError:
                rp = None  # host unreachable
            self.cache[host] = rp
        return self.cache[host]

    def allowed(self, url: str) -> bool:
        rp = self.get(urlparse(url).hostname or "")
        return rp is not None and rp.can_fetch(USER_AGENT, url)

    def delay(self, host: str, default: float) -> float:
        rp = self.get(host)
        cd = rp.crawl_delay(USER_AGENT) if rp else None
        return max(default, float(cd or 0))


def sitemap_urls(client: httpx.Client, url: str, limit: int = 3000, depth: int = 0) -> list[str]:
    if depth > 2:
        return []
    try:
        r = client.get(url, timeout=20)
        if r.status_code != 200:
            return []
        soup = BeautifulSoup(r.text, "xml") if "<" in r.text[:200] else None
    except Exception:
        return []
    if soup is None:
        return []
    out = []
    for sm in soup.find_all("sitemap"):
        loc = sm.find("loc")
        if loc and loc.text:
            out.extend(sitemap_urls(client, loc.text.strip(), limit, depth + 1))
    for u in soup.find_all("url"):
        loc = u.find("loc")
        if loc and loc.text:
            out.append(loc.text.strip())
        if len(out) >= limit:
            break
    return out[:limit]


BLOCK_TAGS = {"p", "div", "section", "article", "main", "table", "tr", "blockquote", "dd", "dt", "br", "figure"}


def _text(el) -> str:
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()


def html_to_text(html: str) -> tuple[str, str]:
    """Return (title, structured text) keeping headings and numbered lists."""
    soup = BeautifulSoup(html, "html.parser")
    title = _text(soup.title) if soup.title else ""
    title = re.split(r"\s+[|–-]\s+", title)[0] if title else ""
    for bad in soup(["script", "style", "noscript", "nav", "header", "footer", "form", "svg", "iframe", "aside"]):
        bad.decompose()
    for bad in soup.select('[role="navigation"], [aria-hidden="true"], .skip-link, .breadcrumb, .breadcrumbs, #cookie-notice'):
        bad.decompose()
    main = soup.find("main") or soup.find(attrs={"role": "main"}) or soup.find("article") or soup.body or soup
    h1 = main.find("h1")
    if h1 and _text(h1):
        title = _text(h1)

    lines: list[str] = []

    def walk(node):
        for child in node.children:
            if isinstance(child, NavigableString):
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name.lower()
            if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                t = _text(child)
                if t:
                    lines.extend(["", "#" * int(name[1]) + " " + t])
            elif name == "ol":
                lines.append("")
                n = 0
                for li in child.find_all("li", recursive=False):
                    t = _text(li)
                    if t:
                        n += 1
                        lines.append(f"{n}. {t}")
                lines.append("")
            elif name == "ul":
                for li in child.find_all("li", recursive=False):
                    t = _text(li)
                    if t:
                        lines.append(f"- {t}")
            elif name in {"p", "dt", "dd", "blockquote", "td", "th"}:
                t = _text(child)
                if t:
                    lines.append(t)
            else:
                walk(child)

    walk(main)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return title, text


def pdf_to_text(data: bytes, url: str) -> tuple[str, str]:
    """Return (title, text) from a PDF (forms, policies, handbooks). Scanned PDFs without a
    text layer give no text and are skipped."""
    from io import BytesIO
    from pypdf import PdfReader
    reader = PdfReader(BytesIO(data))
    title = ""
    try:
        title = str((reader.metadata or {}).get("/Title") or "").strip()
    except Exception:
        pass
    if not title or len(title) < 4 or title.lower().startswith(("microsoft word", "untitled")):
        name = urlparse(url).path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        title = re.sub(r"[-_]+", " ", name).strip().title() or "UMBC document"
    pages = []
    for page in reader.pages[:MAX_PDF_PAGES]:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            continue
    text = "\n\n".join(re.sub(r"[ \t]+", " ", p).strip() for p in pages if p.strip())
    return title, text


def chunk_text(text: str, title: str, size: int = 1400) -> list[str]:
    """Split on blank lines, keeping numbered lists together where possible.

    Every chunk after the first starts with "page title — current heading" so it still
    makes sense on its own when retrieved.
    """
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    chunks: list[str] = []
    current, heading = "", ""
    for block in blocks:
        if block.startswith("#"):
            heading = block.splitlines()[0].lstrip("# ").strip()
        if current and len(current) + len(block) + 2 > size:
            chunks.append(current)
            current = f"{title} — {heading}" if heading and not block.startswith("#") else title
        current = (current + "\n\n" + block).strip() if current else block
        while len(current) > size * 2:  # one huge paragraph: hard split
            chunks.append(current[:size])
            current = title + "\n\n" + current[size:]
    if current.strip() and current.strip() != title:
        chunks.append(current)
    return chunks


def resource_id_for(url: str) -> str:
    p = urlparse(url)
    slug = re.sub(r"[^a-z0-9]+", "_", (p.hostname.split(".")[0] + p.path).lower()).strip("_")[:60]
    return f"umbc_{slug}_{hashlib.sha1(url.encode()).hexdigest()[:6]}"


def build_outputs(pages_path: Path) -> tuple[int, int]:
    resources, chunks, seen_hash = {}, [], set()
    with pages_path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                page = json.loads(line)
            except ValueError:
                continue
            text = page.get("text", "")
            if len(text) < 200:
                continue
            digest = hashlib.sha1(text.encode()).hexdigest()
            if digest in seen_hash:  # identical page under another URL
                continue
            seen_hash.add(digest)
            url = page["url"]
            rid = resource_id_for(url)
            sub = urlparse(url).hostname.split(".")[0]
            service = HOST_SERVICE.get(sub)
            title = page.get("title") or url
            if page.get("kind") == "pdf" and not title.endswith("(PDF)"):
                title += " (PDF)"
            page["title"] = title
            resources[rid] = {"resource_id": rid, "title": title, "url": url,
                              "service_id": service, "provenance_type": "official_page_crawl",
                              "human_review_status": "not_human_approved",
                              "verified_against_official_site": page.get("fetched", "")[:10]}
            for i, piece in enumerate(chunk_text(text, page.get("title") or sub)):
                chunks.append({"chunk_id": f"{rid}:{i}", "resource_id": rid, "title": page.get("title") or url,
                               "url": url, "service_id": service, "source_kind": "official", "text": piece})
    (KB_DIR / "umbc_resources.json").write_text(json.dumps(list(resources.values()), ensure_ascii=False, indent=1), encoding="utf-8")
    (KB_DIR / "umbc_chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    return len(resources), len(chunks)


def crawl(max_pages: int, delay: float, resume: bool, per_host: int) -> None:
    KB_DIR.mkdir(parents=True, exist_ok=True)
    pages_path = KB_DIR / "umbc_pages.jsonl"
    done: set[str] = set()
    if resume and pages_path.exists():
        for line in pages_path.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["url"])
            except (ValueError, KeyError):
                pass
    elif pages_path.exists():
        pages_path.unlink()
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.8"}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=25) as client:
        robots = Robots(client)
        queue: deque[str] = deque()
        queued: set[str] = set(done)

        def push(u, front=False):
            n = normalize(u)
            if n and n not in queued:
                queued.add(n)
                queue.appendleft(n) if front else queue.append(n)

        for seed in SEEDS:
            push(seed)
        for seed in SEEDS:  # sitemaps after seeds so every site gets a start
            host = urlparse(seed).hostname
            if robots.get(host) is None:
                print(f"  skip unreachable host {host}")
                continue
            maps = robots.sitemaps.get(host) or [f"https://{host}/sitemap.xml", f"https://{host}/wp-sitemap.xml"]
            for sm in maps[:3]:
                for u in sitemap_urls(client, sm, limit=per_host):
                    push(u)
        last_hit: dict[str, float] = {}
        host_count: dict[str, int] = {}
        fetched = len(done)
        with pages_path.open("a", encoding="utf-8") as out:
            while queue and fetched < max_pages:
                url = queue.popleft()
                host = urlparse(url).hostname
                if host_count.get(host, 0) >= per_host or not robots.allowed(url):
                    continue
                wait = robots.delay(host, delay) - (time.time() - last_hit.get(host, 0))
                if wait > 0:
                    time.sleep(wait)
                last_hit[host] = time.time()
                try:
                    r = client.get(url)
                except httpx.HTTPError as exc:
                    print(f"  ! {url}: {type(exc).__name__}")
                    continue
                final = normalize(str(r.url))
                ctype = r.headers.get("content-type", "").lower()
                is_pdf = "pdf" in ctype or (final or "").lower().endswith(".pdf")
                if r.status_code != 200 or not final or ("html" not in ctype and not is_pdf):
                    continue
                if is_pdf:
                    if not INCLUDE_PDF or len(r.content) > MAX_PDF_BYTES:
                        continue
                    try:
                        title, text = pdf_to_text(r.content, final)
                    except Exception as exc:
                        print(f"  ! PDF {final}: {type(exc).__name__}")
                        continue
                else:
                    title, text = html_to_text(r.text)
                host_count[host] = host_count.get(host, 0) + 1
                out.write(json.dumps({"url": final, "title": title, "text": text, "kind": "pdf" if is_pdf else "html",
                                      "fetched": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False) + "\n")
                fetched += 1
                if fetched % 25 == 0:
                    out.flush()
                    print(f"[{fetched}/{max_pages}] {final}  (queue {len(queue)})")
                if is_pdf:
                    continue
                soup = BeautifulSoup(r.text, "html.parser")
                for a in soup.find_all("a", href=True):
                    push(urljoin(final, a["href"]))
    n_res, n_chunks = build_outputs(pages_path)
    print(f"\nDone. {n_res} pages -> {n_chunks} chunks in {KB_DIR}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-pages", type=int, default=3000)
    ap.add_argument("--per-host", type=int, default=600, help="max pages from one *.umbc.edu site")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests to the same site")
    ap.add_argument("--resume", action="store_true", help="keep pages already in umbc_pages.jsonl")
    ap.add_argument("--no-pdf", action="store_true", help="skip PDF files (forms, policies, handbooks)")
    ap.add_argument("--rebuild-only", action="store_true", help="re-chunk umbc_pages.jsonl without crawling")
    args = ap.parse_args(argv)
    global INCLUDE_PDF
    INCLUDE_PDF = not args.no_pdf
    if args.rebuild_only:
        print(build_outputs(KB_DIR / "umbc_pages.jsonl"))
        return
    crawl(args.max_pages, args.delay, args.resume, args.per_host)


if __name__ == "__main__":
    sys.exit(main())
