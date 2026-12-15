# RetrieverPath AI — Ask Anything (Open-ended Hybrid RAG)

**Unofficial UMBC student prototype.** This release removes the seven-topic limitation by using a general-purpose Gemini model and (when enabled) Google Search grounding for **current, official UMBC information**. The 20 locally bundled source-backed summaries are only an offline fallback and examples, **not a limit on what can be asked**.

## Best-quality answers (December 9 update)

- **One model**: everything runs on `gemini-3.8-flash` (answers, live search, helper jobs, grading). Optional
  backups can be listed in `LLM_FALLBACK_MODELS`.
- **Thinks harder**: `LLM_REASONING_EFFORT=high` makes Gemini reason before answering (better steps, a bit slower).
- **Multi-query search**: Gemini writes 2 extra searches using UMBC's official terms ("Residential Life work
  order" for "dorm heater broken"), and results from all of them are combined.
- **AI reranking**: Gemini (the cheap fast model) reads the ~20 best candidates and keeps only the ones that
  really answer the question. If none do, the bot goes to live umbc.edu search instead of guessing.
- **Fuller context**: each chosen excerpt includes the text right before and after it on the same page, so
  numbered steps and "who to contact" lines aren't cut off.
- **Better answer instructions**: exact office/portal/form/link names, and rules split by student group
  (undergrad vs grad, F-1 vs domestic).

More quality means more API calls per question (about 3 small fast-model calls + 1 big-model call). For a
public link, keep `DAILY_QUESTION_LIMIT` set (see DEPLOY.md) and a budget alert in Google Cloud.

## What's new (December 2026 upgrades)

- **Smart search**: besides keyword search, the bot now searches by *meaning* with Gemini embeddings,
  so "dorm heater broken" finds the "residence hall work order" page. Build it once with
  `scripts\build_embeddings.py` (included in `build_knowledge_base.bat`).
- **Follow-up questions**: "what about grad students?" is rewritten into a full question using the chat
  before searching. The bot shows *Understood as: ...* under the answer.
- **Better UMBC detection**: questions like "Where can I print?" or "Where is the Commons?" are treated as
  UMBC questions even without the word UMBC.
- **PDFs**: the crawler now also reads public UMBC PDFs (forms, policies, handbooks). Use `--no-pdf` to skip.
- **Faster feel**: general answers stream in word by word; UMBC answers show what the bot is doing
  ("Searching saved UMBC pages…"). Gemini's suggested follow-up question appears as a button.
- **Cleaner sidebar**: the RAG comparison modes moved into *Developer options*.
- **👍/👎 feedback and an unanswered-questions log**: run `scripts\report_logs.py` to see what to fix next.
- **Source dates**: each saved source shows when it was saved, with a warning if it's older than 120 days.
- **Answer cache**: an identical repeat question is answered instantly without calling Gemini (7 days, or
  until the knowledge base changes). Set `CACHE_TTL_DAYS=0` in `.env` to turn it off.
- **Auto-refresh**: double-click `schedule_refresh.bat` once and Windows re-scrapes everything every other
  Sunday at 3 AM.
- **Bigger evaluation**: 600 questions (including follow-ups), plus `--judge` where Gemini grades each answer.
- **Online version**: see `DEPLOY.md` (Streamlit Community Cloud, with daily limits and an optional password).

## What works

- **Hybrid AI + Gemini**: answer general questions (e.g. math, Python, project explanations) conversationally.
- **Hybrid AI + live search**: search current UMBC pages and display citations for campus questions. No pre-written question list required. Uses Gemini's **native Google Search tool**; sources may be Google-provided citation redirect links. If no identifiable official UMBC source is returned, it falls back instead of guessing.
- **Scraped knowledge base**: thousands of public umbc.edu pages plus optional r/UMBC threads (see below).
- **Bundled sample**: 20 brief reviewed-against-site summaries covering RIH, Retriever Card, tuition billing, registration, housing applications, room changes, maintenance/FXIT, room lockouts, housing waitlist, housing through breaks, on-campus jobs/Handshake, Transit, F-1 SSN. These are dated, unofficial summaries and not guaranteed complete.
- **Live news**: fetches dated headlines from UMBC Story Explorer without Gemini; source is limited to this official feed.
- **Standard RAG / Routing-Aware RAG**: compare local search performance. These modes are limited to local source excerpts; the Hybrid mode is the open-ended one.
- Safe failure path for API errors (HTTP 401/403/429, network errors) with useful Developer details.

## Build the UMBC knowledge base (do this once, then re-run every few weeks)

The bot answers best from its own searchable copy of UMBC's public websites. Nothing is
"fine-tuned": the scraper saves page text, the app searches it (BM25) for every question,
and Gemini writes a step-by-step answer from the best matching pages with links.

```powershell
# 1) Crawl public *.umbc.edu pages (obeys robots.txt, ~1 request/second per site)
.\.venv\Scripts\python.exe scripts\build_kb.py                  # up to 3000 pages
.\.venv\Scripts\python.exe scripts\build_kb.py --max-pages 8000  # bigger crawl
.\.venv\Scripts\python.exe scripts\build_kb.py --resume          # continue after a stop

# 2) Optional: r/UMBC student threads (needs your own free Reddit API app, see .env.example)
.\.venv\Scripts\python.exe scripts\fetch_reddit.py

# 3) Smart (meaning-based) search index; only new/changed chunks are sent to Gemini
.\.venv\Scripts\python.exe scripts\build_embeddings.py
```

Or double-click `build_knowledge_base.bat`, which runs all three. To keep it fresh automatically,
double-click `schedule_refresh.bat` once. Output goes to `data/kb/`.
Restart the app afterwards; the sidebar "What this version covers" shows how many pages are loaded.

How answers are chosen for a UMBC question:
1. Search the local knowledge base; Gemini answers from the top official pages, with numbered steps and sources.
2. If those pages don't cover the question and live search is on, Gemini + Google Search looks at current umbc.edu pages.
3. Without a Gemini key, the bot shows the best matching page text and any numbered steps it contains.

r/UMBC threads are only used as clearly labelled student tips. Official pages always win for rules,
deadlines, fees and eligibility.

## How good is it? (evaluation)

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py            # Gemini + Google Search (uses your API quota)
.\.venv\Scripts\python.exe scripts\evaluate.py --offline  # knowledge base only, no Gemini
.\.venv\Scripts\python.exe scripts\evaluate.py --judge    # Gemini also grades each answer 1-5
.\.venv\Scripts\python.exe scripts\evaluate.py --workers 8 --effort low --judge   # all 600, ~40-60 min, resumable with --resume
```

It asks the 600 questions in `data/eval_questions.json` and prints % answered, % citing the right
UMBC site, % mentioning the key facts, % giving steps for how-to questions, and an OVERALL score.
Per-question details go to `data/eval_results.csv`. It's an automatic estimate; spot-check the answers.

## Install on Windows, VS Code

1. Extract the ZIP. **Open the inner folder that contains `app.py` and `requirements.txt` in VS Code.**
2. In VS Code PowerShell Terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

3. In `.env`, add your `LLM_API_KEY` from Google AI Studio. Do not share or commit your key.
4. Run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the URL printed in the terminal (usually http://localhost:8501).

> You already have `.venv`? Skip creating it and just install requirements, then restart.

### Important settings

In the Streamlit sidebar enable **Gemini answers**. For up-to-date campus details and public facts, also enable **Use Google Search for current answers**. These requests go to Google. Model requests and search grounding can incur charges; see Google's published pricing and quotas. The key is used only server-side.

If Gemini is unavailable, **the program cannot answer arbitrary new questions**. It can answer only the 20 bundled source excerpts and live Story Explorer headlines. This is intentional; no offline demo can reliably answer everything.

### Housing tests

- How do I apply for on-campus housing at UMBC?
- I'm a graduate student. Can I live at Walker Avenue?
- How do I change my roommate during the semester?
- My room heater is not working. How do I request a repair?
- I lost my dorm room key. What should I do?
- Will I be guaranteed housing if I am on a waitlist?
- Can I stay in my dorm during winter break?
- How do I cancel my housing contract? (This may require live lookup.)

Other tests: "How do I get a campus job?", "Where is UMBC Transit?", "How do I get an SSN as an F-1 student?", "Explain k-means clustering".

## Troubleshooting

- Bot says it couldn't find information for most UMBC questions: build the knowledge base (above) and turn on Gemini.

- No `.env`: copy `.env.example` to `.env`, then add key.
- `py` missing: use `python` command instead.
- `requirements.txt` missing: open the folder containing `app.py` (not the outer extraction folder).
- HTTP 401/403: check API key and access. HTTP 429: check quota. HTTP 404: the model name in `.env` doesn't exist; use `LLM_MODEL=gemini-3.8-flash`. See Developer details.
- Gemini returns unsupported sources: the program avoids making campus-specific factual claims without an identifiable official UMBC citation; try a more specific query or use a local source-backed answer.
- HTML/public websites may be unreachable or change format; answers can be incomplete. Always verify specific housing deadlines, fees and eligibility at the official page.

### Safety and scope

- Student project only; not affiliated with UMBC.
- Does not read student portals, academic records, SSN data, grades, financial accounts, or other private resources.
- Does not submit housing applications, reserve rooms or apply to jobs.
- Treat Google Search grounding results as external data; validate authoritative source links before acting.
- Responses are not guaranteed correct and may be incomplete or outdated. No AI model can literally answer every question.

## Test the code

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The offline tests do not call Gemini. Live Gemini requests must be tested with your own configured API key.
