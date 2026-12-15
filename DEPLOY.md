# Put RetrieverPath AI online (free) with Streamlit Community Cloud

This gives you a public link like `https://retrieverpath.streamlit.app` that works from any
phone or laptop. Your Gemini key stays secret on Streamlit's servers.

## Before you start

1. Build the knowledge base on your PC first (`build_knowledge_base.bat`). The online app uses
   the files in `data/kb/` that you upload; it does not crawl umbc.edu itself.
2. Make a free GitHub account at https://github.com and a free Streamlit account at
   https://share.streamlit.io (sign in with GitHub).

## 1. Put the code on GitHub

1. On GitHub click **New repository**. Name it `retrieverpath-ai`, choose **Private**, click **Create**.
2. Click **uploading an existing file**, and drag in everything inside your
   `RetrieverPath_AI_Ask_Anything` folder **except** `.env`, `.venv` and `data/runtime`.
   Include the `data/kb` folder (`umbc_chunks.json`, `umbc_resources.json`, `embeddings.npz`, and the
   `reddit_*.json` files if you have them). `umbc_pages.jsonl` is not needed.
   GitHub's web upload takes files up to 25 MB each; if `umbc_chunks.json` is bigger, install
   GitHub Desktop and commit the folder from there (it allows up to 100 MB per file).
3. **Never upload `.env`.** It holds your API key.

## 2. Deploy

1. Go to https://share.streamlit.io and click **Create app** > **Deploy a public app from GitHub**.
2. Pick your `retrieverpath-ai` repository, branch `main`, main file `app.py`.
3. Click **Advanced settings** > **Secrets** and paste the contents of
   `.streamlit/secrets.toml.example`, with your real Gemini key.
4. Click **Deploy**. The first start takes a few minutes while it installs packages.

## 3. Make the QR code people scan

1. After the first deploy, copy your app's link from the browser address bar
   (it looks like `https://something.streamlit.app`).
2. In Streamlit: your app > **Settings** > **Secrets**, change the `SHARE_URL` line to that link and click **Save**.
3. Open the app. In the sidebar, open **📱 Share with a QR code**:
   - **Download QR code (PNG)** to print it or put it on a slide, or
   - **Show big QR code for a screen** to show it full screen on a laptop or projector.
   You can also open `https://your-link.streamlit.app/?qr=1` to go straight to the big QR page.
4. Visitors scan it with their phone camera and use the bot in their own browser.
   Nobody needs an account, and nobody ever sees your API key: it stays in Streamlit's Secrets.

## 4. Protect your bill

- `DAILY_QUESTION_LIMIT` stops Gemini questions after that many per day (cached answers still work).
- `SESSION_QUESTION_LIMIT` limits one visitor's questions (5 in the example). The page shows how many are left.
  Refreshing the page starts a new visit, so `DAILY_QUESTION_LIMIT` is the real cap on your bill.
- `APP_PASSWORD` makes visitors type a password first: good for sharing only with friends or a class.
- Also set a budget alert in Google Cloud Billing for your Gemini project.
- If many people use the link and the bill grows, set `SMART_RETRIEVAL = "off"` (fewer helper calls per question)
  or `LLM_REASONING_EFFORT = "medium"`.

## Good to know

- If the server ever loses its internet connection, the app says "You're offline" and answers from the saved
  UMBC pages instead of showing errors. On your PC the same happens when your Wi-Fi drops.

- `PUBLIC_MODE = "1"` hides the Developer options so visitors only see the chat.
- The app goes to sleep when nobody uses it for a while; the next visitor clicks "wake up" and waits
  a minute.
- The answer cache, feedback (👍/👎) and unanswered-question logs are stored on the server's disk and
  are reset when the app restarts or redeploys. For lasting logs, use the app on your PC.
- To update the online knowledge base: rebuild it on your PC, then upload the new `data/kb` files to
  GitHub. Streamlit redeploys automatically.
- Add a line to the page or README saying it is an unofficial student project, not a UMBC service
  (the app already shows this under the title).
