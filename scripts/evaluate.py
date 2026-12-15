"""Measure how good RetrieverPath AI is on a fixed set of UMBC questions (600 in data/eval_questions.json).

Fast unattended run (recommended): 8 questions at a time, lighter thinking, no grading pass:
    python scripts/evaluate.py --workers 8 --effort low

It saves every finished question to data/eval_progress.jsonl as it goes. If it stops (Ctrl+C,
sleep, network), run the same command with --resume and it continues where it left off.

Other options:
    --judge              Gemini also grades every answer 1-5 with a one-line critique (≈ +20% time)
    --judge-only         grade answers already saved in eval_progress.jsonl (second pass, no re-asking)
    --start 1 --end 100  only questions with id 1..100 (run in chunks)
    --category housing   only one topic (housing, academics, money, international, health, ...)
    --limit 30           only the first 30 selected questions
    --sample 150         150 questions spread evenly over all topics (a fair smaller test)
    --offline            no Gemini: knowledge base text only
    --no-search          Gemini on the knowledge base, no live Google Search

Checks per question:
  answered  - the bot gave an answer (not "couldn't find" / error)
  source    - a cited source is on one of the expected UMBC websites (domain level, loose)
  keywords  - the answer mentions the key facts listed for that question (only a few have any)
  steps     - how-to questions come back with numbered steps
  routing   - general questions aren't forced into UMBC; private-record questions are refused
Results: data/eval_results.csv (one row per question) and a per-topic summary on screen.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import ChatCompletionAdapter  # noqa: E402
from src.model import ProviderError, _parse_json_object  # noqa: E402
from src.open_answer import answer_open  # noqa: E402

PROGRESS = ROOT / "data" / "eval_progress.jsonl"
RESULTS = ROOT / "data" / "eval_results.csv"
_WRITE_LOCK = threading.Lock()

JUDGE_PROMPT = (
    "You grade answers from a UMBC student-help chatbot. Today's date is {today}. Given the student's question, "
    "the bot's answer, its numbered steps and its cited sources, score it from 1 to 5:\n"
    "5 = directly answers, complete and correctly ordered steps for how-to questions, specific (offices, links, "
    "numbers) and every key claim backed by a cited official source; 4 = good with small gaps; 3 = partly helpful "
    "or vague; 2 = mostly unhelpful, or claims without sources; 1 = wrong, refuses without reason, or about the "
    "wrong university. Penalize invented details. You cannot browse, so judge plausibility and grounding.\n"
    'Return ONLY JSON: {{"score": 1-5, "critique": "one sentence on the biggest problem or strength"}}')


def judge(adapter, item: dict, result: dict) -> tuple[int | None, str]:
    from src.grounded_model import today_text
    steps = "\n".join(f"{s.get('number')}. {s.get('text')}" for s in result.get("steps") or [])
    sources = "\n".join(f"- {s.get('title')} {s.get('url')}" for s in result.get("sources") or [])
    payload = {"question": item["q"], "earlier_question": (item.get("history") or [None])[-1],
               "answer": result.get("answer", "")[:30000], "steps": steps, "sources": sources}
    messages = [{"role": "system", "content": JUDGE_PROMPT.format(today=today_text())},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    try:
        data = _parse_json_object(adapter._chat(messages, json_mode=True))
        score = int(data.get("score"))
        return (score if 1 <= score <= 5 else None), str(data.get("critique", ""))[:300]
    except (ProviderError, ValueError, TypeError) as exc:
        return None, f"judge failed: {exc}"[:200]


def has_steps(result: dict) -> bool:
    if len(result.get("steps") or []) >= 2:
        return True
    text = result.get("answer", "")
    return bool(re.search(r"(?m)^\s*1[.)]\s", text) and re.search(r"(?m)^\s*2[.)]\s", text))


def cites_site(result: dict, sites) -> bool:
    sites = [sites] if isinstance(sites, str) else list(sites or [])
    for src in result.get("sources") or []:
        blob = f"{src.get('url', '')} {src.get('title', '')}".lower()
        for site in sites:
            if site == "umbc.edu" and "umbc.edu" in blob:
                return True
            if site != "umbc.edu" and site.lower() in blob:
                return True
    return False


def score(item: dict, result: dict) -> dict:
    expect = item.get("expect")
    if expect == "private":
        return {"routing": result.get("status") == "private_data"}
    if expect == "general":
        return {"answered": result.get("status") == "answered" and not result.get("provider_error"),
                # Not forced into UMBC: answered as a general or live-web question.
                "routing": result.get("route_kind") in ("general", "live")}
    text = (result.get("answer", "") + " " + " ".join(s.get("text", "") for s in result.get("steps") or [])).lower()
    checks = {
        "answered": result.get("status") == "answered" and not result.get("provider_error"),
        "source": cites_site(result, item.get("sites") or item.get("site") or "umbc.edu"),
    }
    if item.get("keywords"):
        checks["keywords"] = all(k.lower() in text for k in item["keywords"])
    if item.get("steps"):
        checks["steps"] = has_steps(result)
    return checks


def ask_with_backoff(adapter, item, use_gen, live):
    history = []
    for earlier in item.get("history") or []:
        history += [{"role": "user", "content": earlier},
                    {"role": "assistant", "content": "(answer to the earlier question)"}]
    for attempt in range(4):
        result = answer_open(item["q"], adapter, use_generation=use_gen, live_search=live, conversation=history)
        err = str(result.get("provider_error") or "")
        if ("429" in err or "network" in err.lower() or "timed out" in err) and attempt < 3:
            time.sleep(15 * (attempt + 1))  # rate limit or network blip: wait and ask again
            continue
        return result
    return result


def run_one(adapter, item, use_gen, live, do_judge):
    started = time.time()
    try:
        result = ask_with_backoff(adapter, item, use_gen, live)
    except Exception as exc:  # one bad question must not stop a 600-question run
        result = {"status": "error", "answer": "", "path": "exception", "provider_error": f"{type(exc).__name__}: {exc}"[:200]}
    checks = score(item, result)
    grade, critique = judge(adapter, item, result) if do_judge else (None, "")
    pct = 100 * sum(checks.values()) / len(checks)
    return {"id": item["id"], "question": item["q"], "category": item.get("category", ""),
            "score_pct": round(pct), **{k: int(v) for k, v in checks.items()},
            "judge_score": grade if grade is not None else "", "judge_critique": critique,
            "understood_as": result.get("standalone_question") or "",
            "answer_words": len(result.get("answer", "").split()), "seconds": round(time.time() - started, 1),
            "path": result.get("path"), "error": result.get("provider_error") or "",
            "sources": " | ".join(s.get("url", "") for s in result.get("sources") or []),
            "steps_text": "\n".join(f"{s.get('number')}. {s.get('text')}" for s in result.get("steps") or []),
            "answer": result.get("answer", "")}


def load_progress() -> dict[int, dict]:
    rows = {}
    if PROGRESS.is_file():
        for line in PROGRESS.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                rows[int(row["id"])] = row
            except (ValueError, KeyError):
                continue
    return rows


def save_progress(row: dict) -> None:
    with _WRITE_LOCK, PROGRESS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_report(rows: list[dict], mode: str) -> None:
    rows = sorted(rows, key=lambda r: r["id"])
    totals, counts = defaultdict(int), defaultdict(int)
    by_cat = defaultdict(list)
    for r in rows:
        for k in ("answered", "source", "keywords", "steps", "routing"):
            if r.get(k) in (0, 1):
                totals[k] += r[k]
                counts[k] += 1
        by_cat[r.get("category", "")].append(r)
    print(f"\nResults for {len(rows)} questions (mode: {mode})")
    for k in ("answered", "source", "keywords", "steps", "routing"):
        if counts[k]:
            print(f"  {k:9s} {100 * totals[k] / counts[k]:5.1f}%  ({totals[k]}/{counts[k]})")
    overall = sum(r["score_pct"] for r in rows) / max(1, len(rows))
    print(f"\n  OVERALL   {overall:5.1f}%")
    grades = [r["judge_score"] for r in rows if isinstance(r.get("judge_score"), int)]
    if grades:
        print(f"  JUDGE     {sum(grades) / len(grades):4.2f} / 5  ({len(grades)} graded; {sum(g <= 2 for g in grades)} scored 2 or lower)")
    print("\n  By topic:            score   judge   questions")
    for cat, items in sorted(by_cat.items()):
        g = [r["judge_score"] for r in items if isinstance(r.get("judge_score"), int)]
        avg = sum(r["score_pct"] for r in items) / len(items)
        print(f"  {cat:18s} {avg:6.1f}%  {(f'{sum(g) / len(g):4.2f}' if g else '  - '):>6}   {len(items)}")
    secs = [r.get("seconds", 0) for r in rows if r.get("seconds")]
    if secs:
        print(f"\n  Average {sum(secs) / len(secs):.0f} s per question (per worker).")
    fields = ["id", "question", "category", "score_pct", "answered", "source", "keywords", "steps", "routing",
              "judge_score", "judge_critique", "understood_as", "answer_words", "seconds", "path", "error",
              "sources", "steps_text", "answer"]
    with RESULTS.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "answer": str(r.get("answer", ""))[:6000]})
    print(f"  Details saved to {RESULTS}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="don't call Gemini")
    ap.add_argument("--no-search", action="store_true", help="Gemini without Google Search grounding")
    ap.add_argument("--questions", default=str(ROOT / "data" / "eval_questions.json"))
    ap.add_argument("--workers", type=int, default=1, help="questions asked at the same time (try 8)")
    ap.add_argument("--model", default="gemini-3.8-flash",
                    help="the one Gemini model used for everything in this run (default gemini-3.8-flash)")
    ap.add_argument("--effort", choices=["low", "medium", "high"], help="thinking effort for this run (low = faster)")
    ap.add_argument("--judge", action="store_true", help="let Gemini grade each answer 1-5")
    ap.add_argument("--judge-only", action="store_true", help="grade saved answers without asking again")
    ap.add_argument("--resume", action="store_true", help="skip questions already in data/eval_progress.jsonl")
    ap.add_argument("--start", type=int, default=1, help="first question id")
    ap.add_argument("--end", type=int, default=10**9, help="last question id")
    ap.add_argument("--category", help="only this topic")
    ap.add_argument("--limit", type=int, default=0, help="only the first N selected questions")
    ap.add_argument("--sample", type=int, default=0,
                    help="pick N questions spread evenly over the whole set (covers every topic)")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait between questions per worker")
    args = ap.parse_args(argv)

    # Pin one model for the whole run (answers, search, helpers, judge), overriding .env.
    os.environ.update({"LLM_MODEL": args.model, "LLM_SEARCH_MODEL": args.model,
                       "LLM_FALLBACK_MODELS": "", "LLM_FAST_MODEL": ""})
    if args.effort:  # after .env was loaded, so this wins for this run only
        os.environ["LLM_REASONING_EFFORT"] = args.effort
        os.environ["LLM_SEARCH_REASONING_EFFORT"] = args.effort
    items = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    for n, item in enumerate(items, 1):
        item.setdefault("id", n)
    items = [i for i in items if args.start <= i["id"] <= args.end
             and (not args.category or i.get("category") == args.category)]
    if args.sample and args.sample < len(items):
        step = len(items) / args.sample  # evenly spaced, the same questions every run
        items = [items[int(i * step)] for i in range(args.sample)]
    if args.limit:
        items = items[:args.limit]
    adapter = ChatCompletionAdapter()
    use_gen = adapter.configured and not args.offline
    live = use_gen and not args.no_search
    mode = "offline" if not use_gen else ("Gemini + Google Search" if live else "Gemini, no search")
    done = load_progress() if (args.resume or args.judge_only) else {}
    if not args.resume and not args.judge_only and PROGRESS.is_file():
        PROGRESS.replace(PROGRESS.with_name("eval_progress_previous.jsonl"))  # keep the last run

    if args.judge_only:
        if not use_gen:
            print("--judge-only needs Gemini (LLM_API_KEY in .env).")
            return 1
        todo = [i for i in items if i["id"] in done and not isinstance(done[i["id"]].get("judge_score"), int)]
        print(f"Grading {len(todo)} saved answers with {max(1, args.workers)} workers…")

        def grade(item):
            row = done[item["id"]]
            fake = {"answer": row.get("answer", ""), "sources": [{"url": u, "title": ""} for u in row.get("sources", "").split(" | ") if u],
                    "steps": [{"number": "", "text": t} for t in str(row.get("steps_text", "")).splitlines() if t]}
            row["judge_score"], row["judge_critique"] = judge(adapter, item, fake)
            if row["judge_score"] is None:
                row["judge_score"] = ""
            return row
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for n, row in enumerate(pool.map(grade, todo), 1):
                if n % 25 == 0:
                    print(f"  graded {n}/{len(todo)}")
        with _WRITE_LOCK:
            PROGRESS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8")
        write_report([done[i["id"]] for i in items if i["id"] in done], mode)
        return 0

    todo = [i for i in items if i["id"] not in done]
    print(f"Evaluating {len(todo)} questions ({len(items) - len(todo)} already done) — mode: {mode}, "
          f"model: {adapter.model}, workers: {max(1, args.workers)}, effort: {os.getenv('LLM_REASONING_EFFORT', 'high')}, judge: {'on' if args.judge else 'off'}\n")
    if todo and use_gen:
        # Warm up the search index once before starting threads.
        from src.retrieval import retrieve
        from src.store import load_chunks
        retrieve("warm up", chunks=load_chunks(), semantic={})
    started = time.time()
    rows = dict(done)

    def task(item):
        row = run_one(adapter, item, use_gen, live, args.judge)
        if args.delay:
            time.sleep(args.delay)
        return row

    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(task, item): item for item in todo}
            for n, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                save_progress(row)
                rows[row["id"]] = row
                mark = "OK " if row["score_pct"] == 100 else ("~  " if row["score_pct"] >= 50 else "X  ")
                grade = f"[judge {row['judge_score']}/5] " if row.get("judge_score") != "" else ""
                elapsed = time.time() - started
                eta = elapsed / n * (len(todo) - n)
                print(f"{mark}{row['score_pct']:4d}%  #{row['id']:<4d}{grade}{row['question'][:90]}"
                      f"   [{n}/{len(todo)}, ~{eta / 60:.0f} min left]")
    except KeyboardInterrupt:
        print("\nStopped. Everything finished so far is saved; run again with --resume to continue.")
        os._exit(1)
    write_report([rows[i["id"]] for i in items if i["id"] in rows], mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
