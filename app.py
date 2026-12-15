"""RetrieverPath AI — open-ended UMBC / general assistant; unofficial student prototype."""
from __future__ import annotations

import logging
import os
import re
from datetime import date

from pathlib import Path

import streamlit as st

try:  # read .env early so PUBLIC_MODE can shape the page from the first moment
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env", encoding="utf-8-sig")
except Exception:
    pass


def _load_streamlit_secrets() -> None:
    """On Streamlit Community Cloud the key lives in Settings > Secrets instead of .env."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float)) and not os.environ.get(key):
                os.environ[key] = str(value)
    except Exception:  # no secrets file locally: that's fine, .env is used
        pass


_load_streamlit_secrets()
_PUBLIC_EARLY = os.getenv("PUBLIC_MODE", "").strip().lower() in {"1", "true", "yes", "on"}
st.set_page_config(page_title="RetrieverPath AI · UMBC helper", page_icon="🐾", layout="centered",
                   initial_sidebar_state="collapsed" if _PUBLIC_EARLY else "auto")

from src import runtime_store  # noqa: E402
from src.followup import looks_like_followup  # noqa: E402
from src.model import ChatCompletionAdapter, ProviderError  # noqa: E402
from src.open_answer import answer_open, friendly_error  # noqa: E402
from src.rag import answer_question  # noqa: E402
from src.store import load_chunks, load_resources  # noqa: E402
from src.safety import safety_result  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("retrieverpath")

PUBLIC_MODE = os.getenv("PUBLIC_MODE", "").strip().lower() in {"1", "true", "yes", "on"}
SESSION_LIMIT = int(os.getenv("SESSION_QUESTION_LIMIT", "0") or 0)
# Your own browser on this computer (localhost) is never limited; everyone else gets SESSION_LIMIT.
# Online (PUBLIC_MODE) everyone is limited, because the cloud server can't tell you apart from visitors.
HOST_UNLIMITED = (not PUBLIC_MODE and
                  os.getenv("HOST_UNLIMITED", "on").strip().lower() not in {"0", "off", "false", "no"})
SHARE_URL = os.getenv("SHARE_URL", "").strip()
OFFLINE_CHECK = os.getenv("OFFLINE_CHECK", "on").strip().lower() not in {"0", "off", "false", "no"}
_SEMANTIC_SETTING = os.environ.get("SEMANTIC_SEARCH")
STALE_DAYS = 120


# ---------- offline detection ----------

def _api_host() -> str:
    from urllib.parse import urlparse
    base = os.getenv("LLM_BASE_URL") or "https://generativelanguage.googleapis.com"
    return urlparse(base).hostname or "generativelanguage.googleapis.com"


def _can_reach_google() -> bool:
    import socket
    try:
        socket.create_connection((_api_host(), 443), timeout=3).close()
        return True
    except OSError:
        return False


@st.cache_data(ttl=20, show_spinner=False)
def internet_ok() -> bool:
    """Checked at most every 20 seconds, so it adds no noticeable delay."""
    return True if not OFFLINE_CHECK else _can_reach_google()


def recheck_internet() -> bool:
    internet_ok.clear()
    return internet_ok()


def apply_offline_settings(online: bool) -> None:
    """Offline: switch off meaning-based search too (it needs Google), so answers come fast
    from keyword search over the saved pages instead of waiting for network timeouts."""
    if not online:
        os.environ["SEMANTIC_SEARCH"] = "off"
    elif _SEMANTIC_SETTING is None:
        os.environ.pop("SEMANTIC_SEARCH", None)
    else:
        os.environ["SEMANTIC_SEARCH"] = _SEMANTIC_SETTING


OFFLINE_MESSAGE = ("📴 **You're offline.** I can't reach Google's Gemini right now, so I'm answering UMBC "
                   "questions from my saved UMBC pages only (no AI-written answers and no live search). "
                   "Questions asked before still get their saved answers. Reconnect to the internet for full answers.")
OFFLINE_GENERAL = ("📴 I'm offline right now, so I can only answer UMBC questions from my saved pages. "
                   "Reconnect to the internet for general questions like math, coding or news.")
OFFLINE_NOT_COVERED = ("📴 I'm offline, and my saved UMBC pages don't cover this question. "
                       "Reconnect to the internet and ask again for a full answer.")
DROPPED_MESSAGE = ("📴 The internet connection dropped while I was answering, so this answer may be incomplete. "
                   "Reconnect and ask again for a full answer.")


# ---------- visitors and QR sharing ----------

def visitor_ip() -> str | None:
    """The visitor's address. Through a tunnel (cloudflared, ngrok) or a cloud host the real address
    is in a forwarding header; on this computer (localhost) the answer is None."""
    try:
        headers = st.context.headers
        for name in ("Cf-Connecting-Ip", "X-Forwarded-For", "X-Real-Ip"):
            value = headers.get(name)
            if value:
                return value.split(",")[0].strip()
    except Exception:
        pass
    try:
        return st.context.ip_address
    except Exception:
        return None


def is_host() -> bool:
    """Only a browser on this laptop that opened http://localhost:8501 is unlimited.
    Anyone who opened the Wi-Fi address (10.x / 192.168.x) or the tunnel link is a visitor."""
    if not HOST_UNLIMITED or visitor_ip() is not None:
        return False
    try:
        from urllib.parse import urlparse
        host = urlparse(st.context.url or "").hostname
    except Exception:
        host = None
    return host in (None, "localhost", "127.0.0.1", "::1")


def session_limit() -> int:
    return 0 if is_host() else SESSION_LIMIT


def _wifi_url() -> str | None:
    """This computer's address on the local Wi-Fi, e.g. http://192.168.1.23:8501."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))  # picks the Wi-Fi network card; no data is sent
        ip = sock.getsockname()[0]
    except OSError:
        return None
    finally:
        sock.close()
    if ip.startswith("127."):
        return None
    port = st.get_option("server.port") or 8501
    return f"http://{ip}:{port}"


def _browser_url() -> str | None:
    """The public link this page was opened with (e.g. a trycloudflare.com tunnel), if it isn't localhost."""
    try:
        from urllib.parse import urlparse
        url = st.context.url
        parts = urlparse(url)
    except Exception:
        return None
    if not parts.hostname or parts.hostname in {"localhost", "127.0.0.1", "::1"} or parts.hostname.startswith("192.168."):
        return None
    return f"{parts.scheme}://{parts.netloc}"


def share_url() -> str | None:
    if PUBLIC_MODE:  # online the Wi-Fi address is the server's own, useless to visitors
        return SHARE_URL or _browser_url()
    return SHARE_URL or _browser_url() or _wifi_url()


def qr_png(url: str, scale: int = 10) -> bytes | None:
    try:
        import segno
    except ImportError:
        return None
    import io
    buffer = io.BytesIO()
    segno.make(url, error="m").save(buffer, kind="png", scale=scale, border=2)
    return buffer.getvalue()


def show_big_qr() -> None:
    """Full-screen QR page for a projector or a printout: open the app with ?qr=1."""
    url = share_url()
    st.markdown(CSS + HIDE_MENU, unsafe_allow_html=True)
    st.title("🐾 Try RetrieverPath AI")
    st.markdown("### Scan with your phone camera to ask UMBC questions")
    if not url:
        st.error("No share link yet. Connect to Wi-Fi, or put your online link in .env as SHARE_URL=...")
    else:
        png = qr_png(url, scale=16)
        if png is None:
            st.error("The QR code tool isn't installed. In the terminal run: python -m pip install segno")
        else:
            left, mid, right = st.columns([1, 3, 1])
            mid.image(png, use_container_width=True)
        st.markdown(f"#### {url}")
        if SESSION_LIMIT:
            st.caption(f"Each visitor can ask {SESSION_LIMIT} questions. Unofficial student project, not a UMBC service.")
        else:
            st.caption("Unofficial student project, not a UMBC service.")
    if st.button("← Back to the chat"):
        st.session_state.big_qr = False
        st.query_params.clear()
        st.rerun()


def share_panel() -> None:
    with st.expander("📱 Share with a QR code"):
        url = share_url()
        if not url:
            st.caption("Add your app's link as SHARE_URL (in Streamlit's Secrets when online, or in .env on "
                       "your PC) to show a QR code here.")
            return
        png = qr_png(url)
        if png is None:
            st.caption("To show a QR code, run this once in the terminal, then restart the app: "
                       "`python -m pip install segno`")
        else:
            st.image(png, caption="Scan with a phone camera", use_container_width=True)
            st.download_button("Download QR code (PNG)", png, file_name="retrieverpath_qr.png",
                               mime="image/png", use_container_width=True)
        st.code(url, language=None)
        if st.button("Show big QR code for a screen", use_container_width=True):
            st.session_state.big_qr = True
            st.rerun()
        if SHARE_URL:
            st.caption("This is your online link from .env (SHARE_URL).")
        elif _browser_url():
            st.caption("This is the public link you opened this page with (for example your tunnel link).")
        else:
            st.caption("This is this computer's Wi-Fi address. It works only for people on the same Wi-Fi while "
                       "this app is running. Campus Wi-Fi often blocks it; a phone hotspot usually works. "
                       "If Windows asks about the firewall, click Allow.")
        st.caption("Visitors never see your API key: it stays on the server running the app. "
                   + (f"Each visitor can ask {SESSION_LIMIT} questions (SESSION_QUESTION_LIMIT)."
                      if SESSION_LIMIT else "Tip: set SESSION_QUESTION_LIMIT=5 in .env to limit each visitor."))


CSS = """
<style>
.stApp, .stApp p, .stApp li, .stApp textarea, .stApp input {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;}
[data-testid="stAppDeployButton"], footer {display: none !important;}
[data-testid="stHeader"] {background: transparent !important;}
.stApp {background: #F8FAFC;}
.block-container {padding-top: 3.4rem; padding-bottom: 7rem; max-width: 780px;}

/* top bar */
.rp-nav {display: flex; align-items: center; justify-content: space-between; padding: 10px 2px 14px;
         border-bottom: 1px solid #E2E8F0; margin-bottom: 6px;}
.rp-brand {display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.08rem; color: #0F172A;}
.rp-logo {width: 34px; height: 34px; border-radius: 9px; background: #4F46E5; color: #fff; display: flex;
          align-items: center; justify-content: center; font-size: .9rem; font-weight: 800; letter-spacing: .02em;}
.rp-beta {font-size: .68rem; font-weight: 700; color: #4F46E5; background: #EEF2FF; border: 1px solid #C7D2FE;
          padding: 1px 8px; border-radius: 999px; letter-spacing: .03em;}
.rp-navlinks {display: flex; gap: 18px; font-size: .88rem; color: #475569;}

/* landing section */
.rp-hero {text-align: center; padding: 38px 8px 18px;}
.rp-eyebrow {display: inline-block; font-size: .78rem; font-weight: 600; color: #4F46E5; background: #EEF2FF;
             padding: 4px 12px; border-radius: 999px; margin-bottom: 14px;}
.rp-h1 {font-size: 2.45rem; line-height: 1.12; font-weight: 800; color: #0F172A; letter-spacing: -.02em; margin: 0 0 12px;}
.rp-h1 span {color: #4F46E5;}
.rp-lead {font-size: 1.08rem; color: #475569; max-width: 560px; margin: 0 auto 16px; line-height: 1.55;}
.rp-trust {display: flex; justify-content: center; flex-wrap: wrap; gap: 8px 18px; font-size: .85rem; color: #334155;}
.rp-trust b {color: #16A34A; font-weight: 700; margin-right: 4px;}
.rp-section {font-weight: 700; font-size: .8rem; color: #64748B; text-transform: uppercase; letter-spacing: .06em;
             margin: 22px 0 8px;}
.rp-hint {color: #64748B; font-size: .86rem; margin: 12px 0 0; text-align: center;}
.rp-pill {display: inline-block; background: #fff; border: 1px solid #E2E8F0; color: #334155;
          font-size: .8rem; padding: 3px 12px; border-radius: 999px; margin: 6px 0 4px;}
.rp-pill b {color: #4F46E5;}
.rp-footer {margin-top: 34px; padding-top: 14px; border-top: 1px solid #E2E8F0; color: #94A3B8; font-size: .78rem;
            text-align: center; line-height: 1.6;}

/* topic cards */
[class*="st-key-q"] button {background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; min-height: 3.3rem;
          justify-content: flex-start; padding-left: 16px; font-weight: 600; color: #0F172A;
          box-shadow: 0 1px 2px rgba(15,23,42,.04); transition: all .12s ease;}
[class*="st-key-q"] button:hover {border-color: #4F46E5; color: #4F46E5; box-shadow: 0 4px 12px rgba(79,70,229,.12);}
[class*="st-key-q"] button p {text-align: left;}

/* chat */
[data-testid="stChatMessage"] {background: #fff; border: 1px solid #E2E8F0; border-radius: 14px; padding: 14px 16px;
          box-shadow: 0 1px 2px rgba(15,23,42,.04);}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {background: #EEF2FF; border-color: #C7D2FE;}
[data-testid="stBottom"], [data-testid="stBottom"] > div {background: #F8FAFC !important;}
[data-testid="stChatInput"] {border-radius: 14px; box-shadow: 0 4px 16px rgba(15,23,42,.08);}
.rp-sources {border-top: 1px solid #E2E8F0; margin-top: 10px; padding-top: 8px; font-size: .9rem; color: #334155;}
.st-key-new_chat_main button {background: #fff; border: 1px solid #E2E8F0; border-radius: 10px; font-size: .85rem;}
[data-testid="stSidebar"] {background: #fff; border-right: 1px solid #E2E8F0;}

@media (max-width: 640px) {
  .block-container {padding-top: 2.6rem;}
  .rp-navlinks {display: none;}
  .rp-hero {padding: 24px 2px 10px;}
  .rp-h1 {font-size: 1.85rem;}
  .rp-lead {font-size: 1rem;}
  [data-testid="stHorizontalBlock"]:has(button[kind="secondary"]) {flex-wrap: nowrap !important; gap: .6rem;}
  [data-testid="stHorizontalBlock"]:has(button[kind="secondary"]) > [data-testid="stColumn"] {min-width: 0 !important; width: 50% !important; flex: 1 1 0 !important;}
}
</style>
"""

HIDE_MENU = "<style>#MainMenu {display: none !important;}</style>"

TOPICS = [
    ("🏠 Housing", "How do I apply for UMBC housing?"),
    ("📝 Registration", "How do I register for classes at UMBC?"),
    ("💳 Tuition & bills", "How do I pay my UMBC tuition bill?"),
    ("💼 Campus jobs", "How do I get a campus job at UMBC?"),
    ("🚌 Transit", "Where are the UMBC Transit routes?"),
    ("🌎 International", "How can an F-1 student apply for an SSN?"),
    ("🩺 Health", "How do I make an appointment at Retriever Integrated Health?"),
    ("📰 Latest news", "What is the latest UMBC news?"),
]


def welcome_screen() -> bool:
    return not any(msg["role"] == "user" for msg in st.session_state.get("messages", []))


def hero() -> None:
    st.markdown(CSS + (HIDE_MENU if PUBLIC_MODE else ""), unsafe_allow_html=True)
    st.markdown(
        "<div class='rp-nav'><div class='rp-brand'><div class='rp-logo'>RP</div>RetrieverPath AI"
        "<span class='rp-beta'>BETA</span></div>"
        "<div class='rp-navlinks'><span>UMBC student help</span><span>Official sources</span></div></div>",
        unsafe_allow_html=True)
    if welcome_screen():
        st.markdown(
            "<div class='rp-hero'><div class='rp-eyebrow'>Built for UMBC students</div>"
            "<div class='rp-h1'>Get UMBC answers <span>in seconds</span></div>"
            "<p class='rp-lead'>Step-by-step help with housing, classes, bills, jobs and more, "
            "with a link to the official page for every fact.</p>"
            "<div class='rp-trust'><span><b>✓</b>Official umbc.edu sources</span>"
            "<span><b>✓</b>Free to try</span><span><b>✓</b>No sign-in needed</span></div></div>",
            unsafe_allow_html=True)


FOOTER = ("<div class='rp-footer'>RetrieverPath AI is an unofficial student project and is not affiliated with UMBC.<br>"
          "It can't see your student records. Always confirm deadlines, fees and eligibility on the linked official page."
          "</div>")


def context_default():
    return {"active_topic": None, "active_step": 0, "active_question": None,
            "procedure_steps": [], "procedure_sources": []}


def currency(text):
    return re.sub(r"(?<!\\)\$(?=\d)", r"\\$", str(text))


def _pretty_date(iso: str) -> str:
    try:
        d = date.fromisoformat(iso[:10])
    except ValueError:
        return iso
    return d.strftime("%b %d, %Y").replace(" 0", " ")


def _age_note(item: dict) -> str:
    if item.get("checked_live"):
        return " · checked live today"
    saved = item.get("saved_on")
    if not saved:
        return ""
    try:
        age = (date.today() - date.fromisoformat(saved)).days
    except ValueError:
        return ""
    label = "posted" if item.get("community") else "saved"
    note = f" · {label} {_pretty_date(saved)}"
    if age > STALE_DAYS and not item.get("community"):
        note += " ⚠️ may be outdated"
    return note


def show_sources(sources):
    if not sources:
        return
    st.markdown("<div class='rp-sources'><b>📚 Sources</b></div>", unsafe_allow_html=True)
    for item in sources:
        url = str(item.get("url") or "")
        title = str(item.get("title") or "Official information").replace("[", "\\[").replace("]", "\\]")
        tag = " — *student opinion from r/UMBC, unofficial*" if item.get("community") else ""
        bullet = f"\\[{item['number']}\\]" if item.get("number") else "-"
        age = _age_note(item)
        if url.startswith(("https://", "http://")):
            st.markdown(f"{bullet} [{title}]({url}){tag}<span style='color:gray;font-size:0.85em'>{age}</span>",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"- {title} (no link available){age}")


def feedback(index: int, item: dict):
    """👍/👎 under each answer; saved to data/runtime/feedback.jsonl."""
    if not item.get("question"):
        return
    value = st.feedback("thumbs", key=f"fb_{index}")
    logged = st.session_state.setdefault("feedback_logged", set())
    if value is not None and index not in logged:
        logged.add(index)
        try:
            runtime_store.log_feedback(item["question"], item.get("content", ""), "up" if value == 1 else "down",
                                       item.get("diagnostics", {}).get("path"), item.get("sources", []))
        except OSError:
            logger.exception("Could not save feedback")
        if value == 0:
            st.caption("Thanks. This answer was saved for review so the bot can be improved.")


def render(index, item, is_last=False):
    with st.chat_message(item["role"], avatar="🐾" if item["role"] == "assistant" else None):
        st.markdown(currency(item["content"]))
        if item["role"] != "assistant":
            return
        if item.get("standalone_question"):
            st.caption(f"Understood as: *{item['standalone_question']}*")
        if item.get("steps"):
            st.markdown("**Steps**")
            for step in item["steps"]:
                st.markdown(f"**{step['number']}.** {currency(step['text'])}")
            if len(item["steps"]) > 1:
                st.caption("Ask 'Explain step 2' or 'Next step' for a follow-up.")
        show_sources(item.get("sources", []))
        if item.get("connection_dropped"):
            st.warning(DROPPED_MESSAGE)
        elif item.get("provider_error") and "unverified" not in str(item.get("diagnostics", {}).get("mode", "")):
            st.warning(f"Gemini is unavailable right now: {friendly_error(item.get('provider_error'))}. "
                       "The answer above comes from saved UMBC pages only.")
        if item.get("cached"):
            st.caption("⚡ Instant answer from a recent identical question.")
        feedback(index, item)
        if is_last and item.get("follow_up"):
            if st.button(f"💡 {item['follow_up']}", key=f"follow_{index}"):
                st.session_state.queued_prompt = item["follow_up"]
                st.rerun()
        if item.get("diagnostics") and st.session_state.debug:
            with st.expander("Developer details"):
                st.json(item["diagnostics"])
        if item.get("retrieved") and st.session_state.show_excerpts:
            for row in item["retrieved"]:
                with st.expander(f"Retrieved: {row.get('title', row.get('resource_id'))} — {row.get('score', 0):.2f}"):
                    st.write(row.get("text", ""))


def password_gate() -> bool:
    """Optional: set APP_PASSWORD to keep a public deployment private to your friends/class."""
    password = os.getenv("APP_PASSWORD", "")
    if not password or st.session_state.get("unlocked"):
        return True
    st.title("🐾 RetrieverPath AI")
    typed = st.text_input("Password", type="password")
    if typed and typed == password:
        st.session_state.unlocked = True
        st.rerun()
    elif typed:
        st.error("Wrong password.")
    return False


if not password_gate():
    st.stop()

if st.session_state.get("big_qr") or st.query_params.get("qr") == "1":
    show_big_qr()
    st.stop()

ONLINE = internet_ok()
apply_offline_settings(ONLINE)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": (
        "Hi! I'm **RetrieverPath AI**. Ask me how to get things done at UMBC: housing, classes, bills, "
        "jobs, transit, international student steps and more. I answer in clear steps and link the "
        "official page each fact comes from. I can help with general topics too."), "sources": []}]
for key, default in (("context", context_default()), ("debug", False), ("show_excerpts", False),
                     ("session_questions", 0)):
    if key not in st.session_state:
        st.session_state[key] = default

adapter = ChatCompletionAdapter()
mode = "Hybrid AI"
with st.sidebar:
    st.subheader("Settings")
    if PUBLIC_MODE:  # visitors always get the full bot; no switches to confuse them
        want_generation = want_live = adapter.configured
    else:
        want_generation = st.checkbox("Gemini answers", value=adapter.configured, disabled=not adapter.configured,
                                      help="Needed for answers beyond the local UMBC records. API usage may incur charges.")
        want_live = st.checkbox("Use Google Search for current answers", value=adapter.configured,
                                disabled=not adapter.configured or not want_generation,
                                help="Gemini may search current sources for campus and time-sensitive questions. Google Search grounding can incur additional charges.")
    # Offline: keep the user's choices, but pause everything that needs Google.
    use_generation = want_generation and ONLINE
    use_live = want_live and use_generation
    if not ONLINE:
        st.warning("📴 Offline: Gemini and live search are paused. Answers come from saved UMBC pages.")
        if st.button("Check connection again", use_container_width=True):
            recheck_internet()
            st.rerun()
    if not adapter.configured:
        st.info("To enable open-ended answers, copy .env.example to .env and add your Gemini API key, then restart Streamlit.")
    if use_generation and not PUBLIC_MODE:
        st.caption("Questions and, when needed, saved excerpts are sent to Gemini. Do not paste SSNs, passwords or private records.")
    with st.expander("ℹ️ How this bot works"):
        st.write("It searches thousands of saved public umbc.edu pages, picks the passages that answer your "
                 "question, and Google's Gemini writes a short answer from them with numbered sources. "
                 "If the saved pages don't cover it, it searches current umbc.edu pages live.")
        st.caption("Unofficial student project, not affiliated with UMBC. It can't see your student records. "
                   "Always confirm deadlines, fees and eligibility on the linked official page.")
    if st.button("＋ New chat", use_container_width=True):
        st.session_state.messages = st.session_state.messages[:1]
        st.session_state.context = context_default()
        st.rerun()
    share_panel()
    with st.expander("What this version covers"):
        all_resources = load_resources()
        reddit = sum(1 for r in all_resources.values() if r.get("provenance_type") == "community_reddit")
        pdfs = sum(1 for r in all_resources.values() if str(r.get("title", "")).endswith("(PDF)"))
        from src.embeddings import current_index
        st.write(f"{len(all_resources) - reddit} UMBC pages ({pdfs} PDFs), {reddit} r/UMBC threads, "
                 f"{len(load_chunks())} searchable text chunks.")
        st.caption("Smart (meaning-based) search: " + ("on" if current_index() is not None else
                   "off. Run `python scripts/build_embeddings.py` to turn it on."))
        if len(all_resources) < 100:
            st.caption("Only the small bundled sample is loaded. Run `python scripts/build_kb.py` "
                       "to scrape umbc.edu into the knowledge base.")
    if not PUBLIC_MODE:
        with st.expander("Developer options"):
            st.caption(adapter.status_message)
            mode = st.radio("Retrieval system", ["Hybrid AI", "Routing-Aware RAG", "Standard RAG"], index=0,
                            help="Hybrid AI is the full bot. The other two only search saved pages (for comparison).")
            st.session_state.debug = st.checkbox("Developer details", value=st.session_state.debug)
            st.session_state.show_excerpts = st.checkbox("Show retrieved evidence", value=st.session_state.show_excerpts)
            downs = sum(1 for r in runtime_store.read_log("feedback.jsonl") if r.get("rating") == "down")
            missed = len(runtime_store.read_log("unanswered.jsonl"))
            st.caption(f"👎 answers: {downs} · unanswered questions: {missed} · questions today: "
                       f"{runtime_store.questions_today()}. See them with `python scripts/report_logs.py`.")
            if st.button("Clear answer cache", use_container_width=True):
                runtime_store.cache_clear()
                st.toast("Answer cache cleared")

hero()
if not ONLINE:
    st.warning(OFFLINE_MESSAGE)
if session_limit():
    left_q = max(0, session_limit() - st.session_state.session_questions)
    st.markdown(f"<span class='rp-pill'><b>{left_q}</b> of {session_limit()} free questions left</span>",
                unsafe_allow_html=True)

def question_pending() -> bool:
    return bool(st.session_state.get("queued_prompt"))


last = len(st.session_state.messages) - 1
for i, item in enumerate(st.session_state.messages):
    if i == 0 and welcome_screen():
        continue  # the landing section already introduces the bot
    render(i, item, is_last=(i == last))

if not any(msg["role"] == "user" for msg in st.session_state.messages):
    st.markdown("<div class='rp-section'>Popular topics</div>", unsafe_allow_html=True)
    for row in range(0, len(TOPICS), 2):  # one row of two at a time keeps the order on phones
        for col, (label, q) in zip(st.columns(2), TOPICS[row:row + 2]):
            if col.button(label, key=f"q{TOPICS.index((label, q))}", help=q, use_container_width=True):
                st.session_state.queued_prompt = q
                st.rerun()
    st.markdown("<p class='rp-hint'>Or type your own question below. It also handles general topics like math "
                "and coding. Please don't type passwords, SSNs or other private details.</p>" + FOOTER,
                unsafe_allow_html=True)
elif not question_pending():
    if st.button("＋ New chat", key="new_chat_main"):
        st.session_state.messages = st.session_state.messages[:1]
        st.session_state.context = context_default()
        st.rerun()


def _error_result(message: str, exc: Exception | None = None) -> dict:
    return {"status": "error", "answer": message, "sources": [], "steps": [], "retrieved": [], "route": {},
            "path": "error", "mode": "exception", "error_type": type(exc).__name__ if exc else None}


def get_answer(question: str, history: list[dict], status) -> dict:
    # The cache is looked up with the settings you chose (even when offline), so answers saved
    # while online still come back instantly without internet.
    # Harmful / self-harm / off-topic messages get an instant reply. Runs before the cache and the
    # question limit, so it never calls Gemini and doesn't use up a visitor's questions.
    safe = safety_result(question)
    if safe is not None:
        return safe
    wanted = {"mode": mode, "gen": want_generation, "live": want_live and want_generation, "model": adapter.model}
    key = None
    if not looks_like_followup(question, history):  # a follow-up's meaning depends on the chat
        key = runtime_store.cache_key(question, **wanted)
        cached = runtime_store.cache_get(key)
        if cached:
            cached["cached"] = True
            return cached
    if session_limit() and st.session_state.session_questions >= session_limit():
        return _error_result(f"You've used all {session_limit()} questions in this demo. "
                             "Thanks for trying RetrieverPath AI!")
    if use_generation and runtime_store.over_daily_limit():
        return _error_result("This demo has reached its question limit for today. Please try again tomorrow.")
    st.session_state.session_questions += 1
    if use_generation:
        runtime_store.count_question()
    if mode == "Hybrid AI":
        result = answer_open(question, adapter, use_generation=use_generation, live_search=use_live,
                             conversation=history, context=st.session_state.context, stream=True,
                             progress=lambda text: status.update(label=text))
    else:
        result = answer_question(question, system="standard" if mode == "Standard RAG" else "routing",
                                 generator=adapter if use_generation else None,
                                 conversation=history, context=st.session_state.context)
    if result.get("stream") is not None:
        status.update(label="Writing the answer…", state="running")
        try:
            result["answer"] = st.write_stream(result.pop("stream"))
            if isinstance(result["answer"], list):
                result["answer"] = "".join(str(x) for x in result["answer"])
        except ProviderError as exc:
            result = _error_result(f"⚠️ AI answers are unavailable right now ({friendly_error(str(exc))}). "
                                   "Please try again later.", exc)
            result["provider_error"] = f"ProviderError: {str(exc)[:180]}"
    if not ONLINE and result.get("status") not in ("answered", "private_data", "invalid"):
        result["answer"] = OFFLINE_GENERAL if result.get("route_kind") == "general" else OFFLINE_NOT_COVERED
    if ONLINE and (result.get("provider_error") or result.get("status") == "error") and not recheck_internet():
        result["connection_dropped"] = True
    if not ONLINE or result.get("connection_dropped"):
        key = None  # don't save offline answers in place of the full online ones
    if key and runtime_store.cacheable(result):
        try:
            runtime_store.cache_put(key, question, result)
        except OSError:
            logger.exception("Could not cache answer")
    return result


question = st.chat_input("Ask a question about UMBC…", max_chars=4000)
question = question or st.session_state.pop("queued_prompt", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    render(len(st.session_state.messages) - 1, st.session_state.messages[-1])
    history = [{"role": m["role"], "content": m.get("content", "")}
               for m in st.session_state.messages[:-1] if m["role"] in {"assistant", "user"}]
    with st.chat_message("assistant", avatar="🐾"):
        status = st.status("Finding the most relevant answer…", expanded=False)
        try:
            result = get_answer(question, history, status)
        except Exception as exc:
            logger.exception("Failed to answer a question")
            result = _error_result("The chatbot encountered an unexpected error. "
                                   "Open Developer details or the VS Code terminal to diagnose it.", exc)
        status.update(label="Done", state="complete")
    if runtime_store.is_unanswered(result):
        try:
            runtime_store.log_unanswered(question, result)
        except OSError:
            logger.exception("Could not log unanswered question")
    info = {"question": question, "status": result.get("status"), "path": result.get("path"),
            "mode": result.get("mode"), "model": getattr(adapter, "used_model", adapter.model) if use_generation else None,
            "kb_search_queries": result.get("kb_search_queries"), "reranked": result.get("reranked"),
            "cached": bool(result.get("cached")), "understood_as": result.get("standalone_question"),
            "route_kind": result.get("route_kind"),
            "provider_error": result.get("provider_error"), "error_type": result.get("error_type"),
            "search_queries": result.get("search_queries", []),
            "retrieved_chunk_ids": [r.get("chunk_id") for r in result.get("retrieved", [])],
            "retrieved_similarity": [r.get("similarity") for r in result.get("retrieved", [])],
            "routing_scores": result.get("route", {}).get("service_scores", {}),
            "news_error": result.get("news_error"), "checked_at": result.get("checked_at"),
            "online": ONLINE}
    st.session_state.messages.append({"role": "assistant", "content": result.get("answer", ""),
                                      "question": question,
                                      "steps": result.get("steps", []), "sources": result.get("sources", []),
                                      "retrieved": result.get("retrieved", []),
                                      "follow_up": result.get("follow_up"), "cached": result.get("cached"),
                                      "standalone_question": result.get("standalone_question"),
                                      "provider_error": result.get("provider_error"),
                                      "connection_dropped": result.get("connection_dropped"), "diagnostics": info})
    steps = result.get("steps", [])
    if len(steps) >= 2:
        st.session_state.context.update({"procedure_steps": steps, "procedure_sources": result.get("sources", []),
                                          "active_step": 0, "active_question": question})
    elif result.get("path") == "conversation: documented steps" and steps:
        st.session_state.context["active_step"] = steps[0].get("number", 0)
    elif result.get("status") == "answered":
        st.session_state.context.update({"procedure_steps": [], "procedure_sources": [],
                                          "active_step": 0, "active_question": question})
    st.rerun()
