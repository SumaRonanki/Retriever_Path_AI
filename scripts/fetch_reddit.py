"""Add r/UMBC student discussions to the knowledge base.

Reddit only allows automated access through its official Data API, so you need your
own free API credentials:

  1. Sign in to Reddit and open https://www.reddit.com/prefs/apps
  2. Click "create another app", choose type "script", and use http://localhost:8080
     as the redirect URI. (Reddit may ask you to accept its Data API terms or to
     request API access first.)
  3. Put the values in your .env file:
        REDDIT_CLIENT_ID=the short id under the app name
        REDDIT_CLIENT_SECRET=the "secret" value
        REDDIT_USER_AGENT=RetrieverPathAI/1.0 by u/<your reddit username>
  4. Run:  python scripts/fetch_reddit.py            (default: up to 800 threads)
           python scripts/fetch_reddit.py --posts 1500

Posts are stored as UNOFFICIAL student experiences. The chatbot labels them that way
and prefers official umbc.edu pages for rules, dates, fees and deadlines.
Output: data/kb/reddit_resources.json and data/kb/reddit_chunks.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
KB_DIR = ROOT / "data" / "kb"
load_dotenv(ROOT / ".env")

# Topics students commonly ask about; each becomes a subreddit search.
SEARCH_TOPICS = [
    "housing", "dorm", "roommate", "meal plan", "dining", "parking", "permit", "shuttle", "transit",
    "registration", "waitlist", "add drop", "withdraw", "advisor", "major", "minor", "transfer credits",
    "financial aid", "scholarship", "tuition", "bill", "refund", "campus job", "internship", "handshake",
    "career center", "OPT", "CPT", "SSN", "international", "I-20", "RIH", "health", "counseling",
    "library", "study spot", "printing", "wifi", "myUMBC", "blackboard", "professor", "CMSC", "orientation",
    "move in", "commuter", "gym", "retriever card", "graduation", "GPA", "academic probation",
]
PII = [(re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[removed]"),           # SSN-like
       (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[email removed]"),
       (re.compile(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b"), "[phone removed]")]


def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    for pattern, repl in PII:
        text = pattern.sub(repl, text)
    return text


def token(client: httpx.Client) -> str:
    cid, secret = os.getenv("REDDIT_CLIENT_ID"), os.getenv("REDDIT_CLIENT_SECRET")
    if not cid or not secret:
        sys.exit("Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in .env first (see the top of this file).")
    r = client.post("https://www.reddit.com/api/v1/access_token", auth=(cid, secret),
                    data={"grant_type": "client_credentials"})
    if r.status_code != 200 or "access_token" not in r.text:
        sys.exit(f"Reddit login failed (HTTP {r.status_code}). Check your app id/secret and API access.")
    return r.json()["access_token"]


class Api:
    """Tiny Reddit OAuth client that respects the rate-limit headers."""

    def __init__(self, client: httpx.Client, access_token: str):
        self.client = client
        self.headers = {"Authorization": f"bearer {access_token}"}

    def get(self, path: str, **params):
        for _ in range(4):
            r = self.client.get("https://oauth.reddit.com" + path, headers=self.headers,
                                params={"raw_json": 1, **{k: v for k, v in params.items() if v is not None}})
            remaining = float(r.headers.get("x-ratelimit-remaining", 10))
            reset = float(r.headers.get("x-ratelimit-reset", 1))
            if r.status_code == 429:
                time.sleep(max(reset, 5))
                continue
            time.sleep(reset + 1 if remaining < 2 else 0.7)  # stay well under 100 requests/minute
            r.raise_for_status()
            return r.json()
        raise RuntimeError("Reddit kept rate-limiting; try again later.")


def listing_posts(api: Api, path: str, limit: int, **params) -> list[dict]:
    posts, after = [], None
    while len(posts) < limit:
        data = api.get(path, limit=100, after=after, **params)["data"]
        posts.extend(child["data"] for child in data["children"] if child.get("kind") == "t3")
        after = data.get("after")
        if not after:
            break
    return posts[:limit]


def top_comments(api: Api, post_id: str, n: int = 6, min_score: int = 2) -> list[str]:
    data = api.get(f"/r/UMBC/comments/{post_id}", sort="top", limit=n * 2, depth=1)
    out = []
    for child in data[1]["data"]["children"] if len(data) > 1 else []:
        c = child.get("data", {})
        body = clean(c.get("body"))
        if child.get("kind") != "t1" or c.get("score", 0) < min_score or body in {"[deleted]", "[removed]"} or len(body) < 25:
            continue
        out.append(f"(+{c.get('score', 0)}) {body[:1200]}")
        if len(out) >= n:
            break
    return out


def thread_record(post: dict, comments: list[str]) -> tuple[dict, dict]:
    title = clean(post.get("title"))
    body = clean(post.get("selftext"))[:2000]
    created = time.strftime("%Y-%m-%d", time.gmtime(post.get("created_utc", 0)))
    text = f"r/UMBC post ({created}, +{post.get('score', 0)}): {title}\n{body}".strip()
    if comments:
        text += "\n\nTop replies from students:\n" + "\n".join(f"- {c}" for c in comments)
    rid = f"reddit_{post['id']}"
    url = "https://www.reddit.com" + post.get("permalink", f"/r/UMBC/comments/{post['id']}/")
    resource = {"resource_id": rid, "title": f"r/UMBC: {title}"[:150], "url": url, "service_id": None,
                "provenance_type": "community_reddit", "human_review_status": "unofficial_student_opinion",
                "posted": created}
    chunk = {"chunk_id": f"{rid}:0", "resource_id": rid, "title": f"r/UMBC: {title}", "url": url,
             "service_id": None, "source_kind": "community", "text": text[:4000]}
    return resource, chunk


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--posts", type=int, default=800, help="maximum threads to keep")
    ap.add_argument("--min-score", type=int, default=3, help="skip posts with fewer upvotes")
    args = ap.parse_args(argv)
    KB_DIR.mkdir(parents=True, exist_ok=True)
    ua = os.getenv("REDDIT_USER_AGENT") or "RetrieverPathAI/1.0 (student project)"
    with httpx.Client(headers={"User-Agent": ua}, timeout=30) as client:
        api = Api(client, token(client))
        candidates: dict[str, dict] = {}
        for t in ("all", "year"):
            for p in listing_posts(api, "/r/UMBC/top", 300, t=t):
                candidates[p["id"]] = p
        for topic in SEARCH_TOPICS:
            for p in listing_posts(api, "/r/UMBC/search", 50, q=topic, restrict_sr=1, sort="relevance", t="all"):
                candidates[p["id"]] = p
            print(f"search '{topic}': {len(candidates)} unique posts so far")
        posts = sorted((p for p in candidates.values()
                        if p.get("score", 0) >= args.min_score and not p.get("over_18")
                        and p.get("selftext") not in ("[removed]", "[deleted]")),
                       key=lambda p: p.get("num_comments", 0) + p.get("score", 0), reverse=True)[:args.posts]
        resources, chunks = [], []
        for i, p in enumerate(posts, 1):
            comments = top_comments(api, p["id"]) if p.get("num_comments", 0) else []
            resource, chunk = thread_record(p, comments)
            resources.append(resource)
            chunks.append(chunk)
            if i % 25 == 0:
                print(f"[{i}/{len(posts)}] threads saved")
    (KB_DIR / "reddit_resources.json").write_text(json.dumps(resources, ensure_ascii=False, indent=1), encoding="utf-8")
    (KB_DIR / "reddit_chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    print(f"Done. Saved {len(chunks)} r/UMBC threads to {KB_DIR}")


if __name__ == "__main__":
    sys.exit(main())
