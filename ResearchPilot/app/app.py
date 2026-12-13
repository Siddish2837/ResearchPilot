"""ResearchPilot – Streamlit front end.

Two ways to run the research pipeline:
  * "langflow": sends the topic to your Langflow flow (local use; Langflow Desktop must be running).
  * "direct":   runs the same component code inside this app (used for the online version).
The backend is "langflow" when LANGFLOW_FLOW_ID and LANGFLOW_API_KEY are set, otherwise "direct".
Force one with RESEARCHPILOT_BACKEND=langflow or RESEARCHPILOT_BACKEND=direct.

Settings come from .streamlit/secrets.toml (online) or the project's .env file (local); they are never shown.
Online (direct) settings:
  GROQ_API_KEY            your key, used only for each signed-in user's free daily review(s)
  OPENALEX_API_KEY        needed for OpenAlex search;   S2_API_KEY (optional) for Semantic Scholar
  MAX_PARALLEL_REVIEWS    reviews that may run at the same time (default 2)
  FREE_REVIEWS_PER_USER_PER_DAY (default 1), FREE_REVIEWS_TOTAL_PER_DAY (default 20)
  [auth] section          Google sign-in (see the deployment guide)
Local only: OWNER_MODE=1 lets the app use GROQ_API_KEY without sign-in (never set this online).
Optional: RESEARCHPILOT_DEV=1 shows the technical logs and raw error messages.

Start locally from the project folder:
    .venv\\Scripts\\python -m streamlit run app\\app.py
"""
import concurrent.futures
import datetime
import hashlib
import html
import json
import os
import re
import threading
import time
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent  # project folder
RUNS_DIR = ROOT / "runs"

try:  # local settings from the project's .env file
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def cfg(name: str, default: str = "") -> str:
    """Read a setting from Streamlit secrets first, then from environment variables / .env."""
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:  # no secrets file
        pass
    return os.getenv(name, default).strip()


def auth_configured() -> bool:
    try:
        return "auth" in st.secrets
    except Exception:
        return False


BASE = cfg("LANGFLOW_URL", "http://localhost:7860").rstrip("/")
FLOW_ID = cfg("LANGFLOW_FLOW_ID")
API_KEY = cfg("LANGFLOW_API_KEY")
BACKEND = cfg("RESEARCHPILOT_BACKEND").lower() or ("langflow" if FLOW_ID and API_KEY else "direct")
OWNER_GROQ = cfg("GROQ_API_KEY")
OPENALEX_KEY = cfg("OPENALEX_API_KEY")
S2_KEY = cfg("S2_API_KEY") or cfg("SEMANTIC_SCHOLAR_API_KEY")
OWNER_MODE = cfg("OWNER_MODE").lower() in {"1", "true", "yes"}
FREE_PER_USER = int(cfg("FREE_REVIEWS_PER_USER_PER_DAY", "1") or 1)
FREE_TOTAL = int(cfg("FREE_REVIEWS_TOTAL_PER_DAY", "20") or 20)
MAX_PARALLEL = int(cfg("MAX_PARALLEL_REVIEWS", "2") or 2)
DEV = cfg("RESEARCHPILOT_DEV").lower() in {"1", "true", "yes"}
AUTH_ON = auth_configured()
THIS_YEAR = datetime.date.today().year
UA = {"User-Agent": "ResearchPilot/1.0 (student research project)"}

EXAMPLES = {
    "Retrieval-augmented generation": "Research the latest developments in Retrieval-Augmented Generation",
    "Hallucination detection": "Hallucination detection in large language models",
    "Federated learning for IoT": "Federated learning for IoT devices",
    "Explainable AI in medical imaging": "Explainable AI for medical image diagnosis",
    "Vision transformers, small data": "Vision transformers on small datasets",
}
DEPTHS = {  # label -> (sub-questions, papers kept, caption)
    "Quick": (2, 6, "About 1 minute. 2 research questions, 6 papers."),
    "Standard": (3, 8, "1 to 2 minutes. 3 research questions, 8 papers."),
    "Deep": (4, 12, "About 3 minutes. 4 research questions, 12 papers. Uses more of the free AI quota."),
}
STRICTNESS = {"Broad": 4, "Balanced": 5, "Strict": 7}
PERIODS = ["Automatic", "Last 2 years", "Last 5 years", "Any year"]
STEPS = [  # (what the user sees, usual start time in seconds; used only when live progress isn't available)
    ("Planning the research questions", 0),
    ("Searching arXiv, Semantic Scholar and OpenAlex", 6),
    ("Rating how relevant each paper is", 22),
    ("Reading the full papers", 35),
    ("Extracting findings and checking them against the text", 48),
    ("Writing the review", 60),
    ("Checking every citation", 76),
]


# ---------------------------------------------------------------- shared server state (all visitors)
@st.cache_resource
def shared() -> dict:
    return {"lock": threading.Lock(), "free": {}, "slots": threading.BoundedSemaphore(MAX_PARALLEL)}


def free_left(user: str) -> int:
    s = shared()
    with s["lock"]:
        day = s["free"].setdefault(datetime.date.today().isoformat(), {})
        return max(0, min(FREE_PER_USER - day.get(user, 0), FREE_TOTAL - sum(day.values())))


def use_free(user: str, n: int = 1) -> None:
    s = shared()
    with s["lock"]:
        day = s["free"].setdefault(datetime.date.today().isoformat(), {})
        day[user] = max(0, day.get(user, 0) + n)


# ---------------------------------------------------------------- Groq key check
@st.cache_data(ttl=3600, show_spinner=False)
def check_groq_key(key: str) -> str:
    """'ok', 'invalid' or 'unknown' (couldn't check)."""
    try:
        r = requests.get("https://api.groq.com/openai/v1/models",
                         headers={"Authorization": f"Bearer {key}", **UA}, timeout=15)
    except requests.RequestException:
        return "unknown"
    if r.status_code == 200:
        return "ok"
    return "invalid" if r.status_code in (401, 403) else "unknown"


# ---------------------------------------------------------------- Langflow backend
def api_headers() -> dict:
    return {"Content-Type": "application/json", "x-api-key": API_KEY}


@st.cache_data(ttl=600, show_spinner=False)
def find_agent_id(base: str, flow_id: str) -> str | None:
    """Read the flow and return the Research Agent node's ID (needed to pass options to it)."""
    r = requests.get(f"{base}/api/v1/flows/{flow_id}", headers=api_headers(), timeout=20)
    r.raise_for_status()
    for node in (r.json().get("data") or {}).get("nodes", []):
        data = node.get("data") or {}
        if data.get("type") == "ResearchAgentRP" or "Research Agent" in str((data.get("node") or {}).get("display_name", "")):
            return node.get("id")
    return None


def run_flow(topic: str, tweaks: dict) -> dict:
    """Run the flow. If Langflow refuses the options, run again with the flow's own settings."""
    payload = {"input_value": topic, "input_type": "chat", "output_type": "chat"}
    if tweaks:
        payload["tweaks"] = tweaks
    r = requests.post(f"{BASE}/api/v1/run/{FLOW_ID}?stream=false", headers=api_headers(), json=payload, timeout=900)
    if r.status_code == 422 and tweaks:
        payload.pop("tweaks")
        r = requests.post(f"{BASE}/api/v1/run/{FLOW_ID}?stream=false", headers=api_headers(), json=payload, timeout=900)
    if r.status_code >= 400:
        raise requests.HTTPError(f"HTTP {r.status_code}: {r.text[:500]}", response=r)
    return r.json()


def collect_messages(resp: dict) -> list[str]:
    """Return the text of every Chat Output in the response."""
    texts = []
    for block in resp.get("outputs", []) or []:
        for out in block.get("outputs", []) or []:
            res = out.get("results") or {}
            msg = res.get("message") or {}
            text = msg.get("text") if isinstance(msg, dict) else None
            if not text and isinstance(msg, dict):
                text = (msg.get("data") or {}).get("text")
            if not text:
                for m in out.get("messages", []) or []:
                    text = m.get("message") or m.get("text")
                    if text:
                        break
            if text:
                texts.append(str(text))
    return texts


def classify(texts: list[str]) -> dict:
    """Sort the Chat Outputs into report / agent log / retrieval / extraction by their content."""
    parts = {"report": "", "agent": "", "retrieval": "", "extraction": "", "other": []}
    for t in texts:
        if "Research agent log" in t:
            parts["agent"] = t
        elif "Full-text retrieval" in t:
            parts["retrieval"] = t
        elif t.lstrip().startswith("### Extraction"):
            parts["extraction"] = t
        elif "## References" in t or "A Literature Review" in t or "Citation check" in t:
            parts["report"] = t
        else:
            parts["other"].append(t)
    if not parts["report"] and parts["other"]:
        parts["report"] = max(parts["other"], key=len)
    return parts


# ---------------------------------------------------------------- saved runs
def runs_dir(user: str) -> Path:
    """Signed-in users each get their own folder, so nobody sees another person's reviews."""
    if AUTH_ON and user:
        return RUNS_DIR / ("u_" + hashlib.sha256(user.lower().encode()).hexdigest()[:16])
    return RUNS_DIR


def save_run(record: dict, folder: Path) -> Path | None:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", record["topic"])[:40].strip("_") or "run"
    path = folder / f"{record['started']:%Y-%m-%d_%H%M%S}_{slug}.json"
    data = {**record, "started": record["started"].isoformat()}
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
    except OSError:  # read-only disk: the review still shows, it just isn't kept
        return None


def explain_error(e: Exception) -> str:
    """Plain-language error for users. Technical details only appear in developer mode."""
    s = str(e)
    low = s.lower()
    if "groq http 401" in low or "groq returned http 401" in low or "invalid_api_key" in low or "invalid api key" in low:
        return "Groq rejected the API key. Check it at console.groq.com/keys, then add it again."
    if "daily limit" in low:
        return "This Groq key has reached its free daily limit. Try again tomorrow, or add a different key."
    if "no relevant papers" in low:
        return ("No relevant papers were found for this topic. Try a broader wording, or set the relevance "
                "filter to Broad under Review options.")
    if "429" in s or "rate limit" in low:
        return "The AI service is busy for this key right now. Wait a minute and start the review again."
    if "could not reach groq" in low or "urlopen error" in low:
        return "The AI service couldn't be reached. Check the internet connection and try again."
    if BACKEND == "langflow":
        if isinstance(e, requests.ConnectionError):
            return "The research engine isn't running. Open Langflow Desktop, wait until it has loaded, then start the review again."
        if isinstance(e, requests.Timeout):
            return "This review took longer than 15 minutes and was stopped. Try the Quick depth or a narrower topic."
        if "HTTP 401" in s or "HTTP 403" in s:
            return "The research engine refused the app's access key. Update LANGFLOW_API_KEY in the .env file, then restart the app."
        if "HTTP 404" in s:
            return "The research workflow couldn't be found. Update LANGFLOW_FLOW_ID in the .env file, then restart the app."
    return "The review couldn't be finished. Try again, or try a narrower topic."


# ---------------------------------------------------------------- report helpers
def split_report(report: str) -> tuple[str, str, str]:
    """Return (main text, references section, verification appendix)."""
    m_app = re.search(r"^## Appendix: Automated Verification.*$", report, re.M)
    appendix = report[m_app.end():].strip() if m_app else ""
    body = report[:m_app.start()] if m_app else report
    m_ref = re.search(r"^## (?:\d+\.\s*)?References\s*$", body, re.M)
    refs = body[m_ref.end():].strip() if m_ref else ""
    main = body[:m_ref.start()] if m_ref else body
    return main.strip(), refs, appendix


def parse_sources(refs: str) -> list[dict]:
    """Parse '[P1] Authors (2025). *Title*. Venue. https://…' lines from the generated References."""
    out = []
    for line in refs.splitlines():
        m = re.match(r"\s*[-*]?\s*\**\[?(P\d{1,3})\]?\**\s*(.*)", line)
        if not m or not m.group(2).strip():
            continue
        rest = m.group(2).strip()
        url = re.search(r"https?://[^\s)\]>]+", rest)
        title = re.search(r"\*([^*]+)\*", rest)
        head = rest[:title.start()] if title else rest
        year = re.search(r"\((\d{4}|n\.d\.)\)", head)
        after = rest[title.end():] if title else ""
        venue = re.sub(r"https?://\S+", "", after).strip(" .")
        out.append({
            "id": m.group(1),
            "title": (title.group(1) if title else rest).strip().rstrip("."),
            "authors": re.sub(r"\s*\((\d{4}|n\.d\.)\)\.?\s*$", "", head).strip(),
            "year": year.group(1) if year else "",
            "venue": venue,
            "url": url.group(0).rstrip(".,") if url else "",
        })
    return out


CITE_GROUP = re.compile(r"\[(P\d{1,3}(?:\s*[,;–\-‑]\s*P\d{1,3})*)\]")


def highlight_citations(md: str, sources: list[dict]) -> str:
    """Turn [P3] / [P1, P2] / [P5-P8] into highlighted marks that show the paper on hover."""
    def short(authors: str) -> str:
        names = [a.strip() for a in authors.replace(" et al.", "").split(",") if a.strip()]
        if not names:
            return "Unknown authors"
        if len(names) == 1 and "et al." not in authors:
            return names[0]
        return names[0] + (" and " + names[1] if len(names) == 2 and "et al." not in authors else " et al.")

    tips = {s["id"]: f"{s['title']} ({short(s['authors'])}, {s['year']})" for s in sources}

    def one(pid: str) -> str:
        tip = html.escape(tips.get(pid, "Not in the source list"), quote=True)
        cls = "cite" if pid in tips else "cite cite-bad"
        return f'<span class="{cls}" data-tip="{tip}" title="{tip}" tabindex="0">{pid}</span>'

    def group(m: re.Match) -> str:
        inner = re.sub(r"\s*[,;]\s*", " ", m.group(1))  # [P1, P2] -> two marks; ranges keep their dash
        return re.sub(r"P\d{1,3}", lambda x: one(x.group(0)), inner)

    return CITE_GROUP.sub(group, md)


def stats(parts: dict, report: str, sources: list[dict], seconds: float) -> dict:
    retr, extr = parts.get("retrieval", ""), parts.get("extraction", "")
    ft = re.search(r"Full text found for \**(\d+) of (\d+)", retr)
    kept = re.search(r"Verified items kept: (\d+)", extr)
    status = re.search(r"Status:\*?\*?\s*(✅ PASS|❌ FAIL)", report)
    return {
        "papers": len(sources) or (int(ft.group(2)) if ft else None),
        "full": int(ft.group(1)) if ft else None,
        "verified": int(kept.group(1)) if kept else None,
        "passed": None if not status else status.group(1).endswith("PASS"),
        "seconds": seconds,
    }


# ---------------------------------------------------------------- look and feel
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=Literata:opsz,wght@7..72,400;7..72,600;7..72,700&display=swap');
:root { --ink:#15233B; --ink-2:#2B3A55; --paper:#FFFFFF; --mist:#F1F4F7; --line:#D9E0E8;
        --teal:#1F6F78; --mark:#F7E27C; --bad:#C2412D; --muted:#5B6678; }
html, body, .stApp, button, input, textarea, [data-testid="stMarkdownContainer"] {
  font-family:'Instrument Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stDeployButton"],
[data-testid="stAppDeployButton"], #MainMenu, footer { display:none !important; }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1060px; padding-top:1.6rem; padding-bottom:4rem; }

.rp-hero { background:var(--ink); color:#E8EDF4; border-radius:20px; padding:2.4rem 2.6rem 2.2rem;
           position:relative; overflow:hidden; margin-bottom:1.4rem; }
.rp-hero h1 { font-family:'Literata', Georgia, serif; font-weight:700; font-size:2.7rem; line-height:1.1;
              color:#fff; margin:0 0 .7rem; padding:0; letter-spacing:-.01em; }
.rp-hero p { font-size:1.08rem; line-height:1.55; max-width:62ch; margin:0; color:#C9D3E1; }
.rp-hero .m { background:var(--mark); color:var(--ink); padding:0 .25em; border-radius:3px; }

[data-testid="stTextArea"] textarea { background:#fff; font-size:1.05rem; }
[data-testid="stTextInput"] input { background:#fff; }
.rp-how { color:var(--muted); font-size:.95rem; line-height:1.6; max-width:70ch; margin:.4rem 0 0; }

.rp-steps { list-style:none; padding:0; margin:.2rem 0 0; }
.rp-steps li { display:flex; align-items:center; gap:.75rem; padding:.42rem 0; color:#98A3B3; font-size:1rem; }
.rp-steps li .dot { width:22px; height:22px; border-radius:50%; border:2px solid #C3CCD8; flex:none;
                    display:flex; align-items:center; justify-content:center; font-size:.72rem; font-weight:700; }
.rp-steps li.done { color:var(--ink-2); }
.rp-steps li.done .dot { background:var(--teal); border-color:var(--teal); color:#fff; }
.rp-steps li.now { color:var(--ink); font-weight:600; }
.rp-steps li.now .dot { border-color:var(--teal); box-shadow:0 0 0 0 rgba(31,111,120,.45); animation:rp-pulse 1.6s infinite; }
@keyframes rp-pulse { 70% { box-shadow:0 0 0 9px rgba(31,111,120,0); } 100% { box-shadow:0 0 0 0 rgba(31,111,120,0); } }
@media (prefers-reduced-motion: reduce) { .rp-steps li.now .dot { animation:none; } }
.rp-clock { color:var(--muted); font-size:.9rem; margin-top:.5rem; }

.rp-summary { display:flex; flex-wrap:wrap; gap:.4rem 1.6rem; align-items:baseline; padding:1rem 1.3rem;
              background:var(--paper); border:1px solid var(--line); border-left:6px solid var(--mark);
              border-radius:12px; margin:.6rem 0 1rem; font-size:1rem; color:var(--ink-2); }
.rp-summary b { font-family:'Literata', Georgia, serif; font-size:1.55rem; color:var(--ink); margin-right:.2rem; }
.rp-summary .ok { color:var(--teal); font-weight:600; }
.rp-summary .no { color:var(--bad); font-weight:600; }

.st-key-paper { background:var(--paper); border:1px solid var(--line); border-radius:14px; padding:2.2rem 2.6rem; }
.st-key-paper h1 { font-family:'Literata', Georgia, serif; font-size:2rem; line-height:1.2; color:var(--ink); }
.st-key-paper h2 { font-family:'Literata', Georgia, serif; font-size:1.45rem; color:var(--ink);
                   margin-top:1.6rem; padding-top:1rem; border-top:1px solid var(--line); }
.st-key-paper h3 { font-family:'Literata', Georgia, serif; font-size:1.15rem; color:var(--ink-2); }
.st-key-paper p, .st-key-paper li { font-family:'Literata', Georgia, serif; font-size:1.04rem; line-height:1.75;
                                    max-width:74ch; color:#232C3B; }
.st-key-paper table { font-size:.9rem; }
.st-key-paper td, .st-key-paper th { font-family:'Instrument Sans', system-ui, sans-serif; vertical-align:top; }

.cite { background:var(--mark); color:var(--ink); font:600 .74em 'Instrument Sans', system-ui, sans-serif;
        padding:.08em .38em; border-radius:4px; margin:0 .08em; cursor:help; position:relative; white-space:nowrap; }
.cite-bad { background:#F7D4CD; color:var(--bad); }
.cite:hover::after, .cite:focus::after { content:attr(data-tip); position:absolute; left:50%; bottom:150%;
        transform:translateX(-50%); width:max-content; max-width:300px; white-space:normal; z-index:20;
        background:var(--ink); color:#fff; font-weight:400; font-size:.86rem; line-height:1.4;
        padding:.55em .75em; border-radius:8px; box-shadow:0 6px 18px rgba(21,35,59,.25); }
.cite:focus { outline:2px solid var(--teal); outline-offset:1px; }

.rp-src { display:grid; grid-template-columns:3.2rem 1fr; gap:.2rem 1rem; padding:1rem 0;
          border-bottom:1px solid var(--line); }
.rp-src .id { font:700 .9rem 'Instrument Sans', sans-serif; background:var(--mark); color:var(--ink);
              border-radius:6px; text-align:center; padding:.25rem 0; height:fit-content; }
.rp-src .t { font-family:'Literata', Georgia, serif; font-size:1.06rem; font-weight:600; color:var(--ink); line-height:1.4; }
.rp-src .a { color:var(--muted); font-size:.92rem; margin-top:.15rem; }
.rp-src a { color:var(--teal); font-weight:600; font-size:.92rem; text-decoration:none; }
.rp-src a:hover { text-decoration:underline; }

.rp-note { font-weight:400; color:var(--muted); font-size:.88rem; margin-top:.1rem; }
.rp-steps li > div { line-height:1.35; }
.rp-card { background:var(--paper); border:1px solid var(--line); border-radius:14px; padding:1.4rem 1.6rem; margin-bottom:1rem; }
.rp-card h3 { font-family:'Literata', Georgia, serif; color:var(--ink); margin:0 0 .4rem; padding:0; }
.rp-card p { color:var(--ink-2); margin:0; }
.st-key-keycard { background:var(--paper); border:1px solid var(--line); border-left:6px solid var(--teal);
                  border-radius:12px; padding:1rem 1.2rem; margin-bottom:1rem; }
[data-testid="stSidebar"] { background:var(--mist); border-right:1px solid var(--line); }
@media (max-width: 640px) { .rp-hero { padding:1.6rem 1.4rem; } .rp-hero h1 { font-size:2rem; }
  .st-key-paper { padding:1.3rem 1.1rem; } }
</style>
"""



def steps_html(now: int, note: str = "", elapsed: float = 0, live: bool = False) -> str:
    if now < 0:
        return ('<div class="rp-clock">Two other reviews are running. Yours starts as soon as one finishes.</div>')
    items = []
    for i, (label, _) in enumerate(STEPS):
        cls = "done" if i < now else "now" if i == now else ""
        mark = "✓" if i < now else str(i + 1)
        detail = (f'<div class="rp-note">{html.escape(re.sub(r"^[-\s]+", "", re.sub(r"[*`#]", "", note)))[:140]}</div>'
                  if live and i == now and note and note != label else "")
        items.append(f'<li class="{cls}"><span class="dot">{mark}</span><div>{label}{detail}</div></li>')
    tail = "" if live else " Steps are shown at their usual timing."
    return (f'<ol class="rp-steps">{"".join(items)}</ol>'
            f'<div class="rp-clock">{int(elapsed) // 60}:{int(elapsed) % 60:02d} elapsed. '
            f'A review takes 1 to 3 minutes.{tail}</div>')


def summary_html(s: dict) -> str:
    bits = []
    if s["papers"] is not None:
        bits.append(f"<span><b>{s['papers']}</b> papers reviewed</span>")
    if s["full"] is not None:
        bits.append(f"<span><b>{s['full']}</b> read in full</span>")
    if s["verified"] is not None:
        bits.append(f"<span><b>{s['verified']}</b> findings matched to the papers' own words</span>")
    if s["passed"] is True:
        bits.append('<span class="ok">✓ Every citation checked</span>')
    elif s["passed"] is False:
        bits.append('<span class="no">Some citations need attention, see Quality check</span>')
    bits.append(f"<span>Finished in {s['seconds']:.0f} s</span>")
    return f'<div class="rp-summary">{"".join(bits)}</div>'


def sources_html(sources: list[dict]) -> str:
    rows = []
    for s in sources:
        meta = ", ".join(x for x in [s["authors"], s["year"], s["venue"]] if x)
        link = f'<a href="{html.escape(s["url"])}" target="_blank" rel="noopener">Open paper ↗</a>' if s["url"] else ""
        rows.append(f'<div class="rp-src"><div class="id">{s["id"]}</div><div>'
                    f'<div class="t">{html.escape(s["title"])}</div>'
                    f'<div class="a">{html.escape(meta)}</div>{link}</div></div>')
    return "".join(rows)


# ---------------------------------------------------------------- page
st.set_page_config(page_title="ResearchPilot", page_icon="🔎", layout="centered", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="rp-hero"><h1>ResearchPilot</h1>'
    '<p>Ask a research question and get a literature review in a few minutes. Every claim is '
    '<span class="m">cited</span>, and every finding is checked against the paper it came from.</p></div>',
    unsafe_allow_html=True)

# ---- sign-in (only when Google sign-in is configured)
if AUTH_ON and not st.user.get("is_logged_in", False):
    st.markdown('<div class="rp-card"><h3>Sign in to start</h3><p>Sign in with Google to run reviews. '
                'You get a free review each day, and you can add your own free Groq key for more.</p></div>',
                unsafe_allow_html=True)
    st.button("Sign in with Google", type="primary", on_click=st.login)
    st.stop()

USER = (st.user.get("email") or "") if AUTH_ON else "local"
MY_RUNS = runs_dir(USER)

# ---- which Groq key will be used (online version)
groq_key, key_source = "", ""
if BACKEND == "direct":
    own = st.session_state.get("groq_key", "")
    if own:
        groq_key, key_source = own, "own"
    elif OWNER_MODE and OWNER_GROQ:
        groq_key, key_source = OWNER_GROQ, "owner"
    elif AUTH_ON and OWNER_GROQ and free_left(USER) > 0:
        groq_key, key_source = OWNER_GROQ, "free"

    if not OWNER_MODE:
        with st.container(key="keycard"):
            if own:
                k1, k2 = st.columns([3, 1], vertical_alignment="center")
                k1.markdown(f"Using **your Groq key** ending in `…{own[-4:]}`. It's kept only until you close this tab.")
                if k2.button("Remove key", use_container_width=True):
                    st.session_state.pop("groq_key", None)
                    st.rerun()
            else:
                left = free_left(USER) if (AUTH_ON and OWNER_GROQ) else 0
                if left:
                    st.markdown(f"**You have {left} free review{'s' if left > 1 else ''} left today.** "
                                "For more, add your own free Groq key.")
                else:
                    st.markdown("**Add your Groq API key to start a review.** "
                                + ("Today's free review is used. " if AUTH_ON and OWNER_GROQ else "")
                                + "Groq keys are free.")
                with st.expander("How do I get a Groq key?"):
                    st.markdown("1. Go to [console.groq.com/keys](https://console.groq.com/keys) and sign in (free).\n"
                                "2. Click **Create API Key**, name it, and copy the key (it starts with `gsk_`).\n"
                                "3. Paste it below. It's kept only for this browser tab and is never saved.")
                f1, f2 = st.columns([3, 1], vertical_alignment="bottom")
                entered = f1.text_input("Your Groq API key", type="password", placeholder="gsk_…",
                                        label_visibility="collapsed")
                if f2.button("Use this key", use_container_width=True):
                    k = entered.strip()
                    result = check_groq_key(k) if k else "empty"
                    if result == "empty":
                        st.warning("Paste your Groq key first. It starts with gsk_.")
                    elif result == "invalid":
                        st.error("Groq didn't accept this key. Copy it again from console.groq.com/keys.")
                    else:
                        st.session_state["groq_key"] = k
                        if result == "unknown":
                            st.session_state["key_note"] = "The key couldn't be checked right now; it will be tried when the review starts."
                        st.rerun()
            if st.session_state.get("key_note"):
                st.caption(st.session_state.pop("key_note"))

configured = (bool(FLOW_ID and API_KEY) if BACKEND == "langflow" else bool(groq_key))
if BACKEND == "langflow" and not configured:
    st.info("ResearchPilot isn't set up yet. Add LANGFLOW_URL, LANGFLOW_FLOW_ID and LANGFLOW_API_KEY "
            "to the .env file in the project folder, then restart the app.")


def use_example():
    choice = st.session_state.get("example")
    if choice:
        st.session_state["topic"] = EXAMPLES[choice]
    st.session_state["example"] = None


topic = st.text_area("What do you want to research?", key="topic", height=90,
                     placeholder="For example: the latest developments in retrieval-augmented generation")
st.pills("Try an example", list(EXAMPLES), key="example", on_change=use_example)

c_go, c_opt, _ = st.columns([1.3, 1, 2.4], vertical_alignment="center")
with c_opt.popover("Review options", use_container_width=True):
    depth = st.segmented_control("Depth", list(DEPTHS), default="Standard", key="depth") or "Standard"
    st.caption(DEPTHS[depth][2])
    period = st.selectbox("Publication years", PERIODS, key="period",
                          help="Automatic picks recent papers when your topic says 'latest' or 'recent'.")
    strict = st.select_slider("Relevance filter", list(STRICTNESS), value="Balanced", key="strict",
                              help="Strict keeps only papers that closely match your topic.")
go = c_go.button("Start the review", type="primary", use_container_width=True,
                 disabled=not (topic.strip() and configured))

if not st.session_state.get("last") and not go:
    st.markdown('<p class="rp-how">ResearchPilot splits your topic into research questions, searches arXiv, '
                'Semantic Scholar and OpenAlex, reads the most relevant papers, keeps only findings it can match '
                'to the papers\' own words, and writes a review where every sentence points to its source.</p>',
                unsafe_allow_html=True)

if go and BACKEND == "direct" and check_groq_key(groq_key) == "invalid":
    go = False
    if key_source == "own":
        st.session_state.pop("groq_key", None)
        st.error("Groq didn't accept your key. Copy it again from console.groq.com/keys and add it again.")
    else:
        st.error("Free reviews aren't available right now. Add your own free Groq key to continue.")

if go:
    n_sq, keep, _ = DEPTHS[depth]
    options = {"n_subquestions": n_sq, "keep": keep, "min_relevance": STRICTNESS[strict]}
    if period == "Automatic":
        options.update(year_from=0, auto_recent=True)
    elif period == "Any year":
        options.update(year_from=0, auto_recent=False)
    else:
        options.update(year_from=THIS_YEAR - (2 if period == "Last 2 years" else 5), auto_recent=False)

    started = datetime.datetime.now()
    record = {"topic": topic.strip(), "started": started, "backend": BACKEND,
              "options": {"depth": depth, "period": period, "strictness": strict}}
    progress_state = {"step": 0, "note": ""}

    if BACKEND == "langflow":
        try:
            agent = find_agent_id(BASE, FLOW_ID)
        except Exception:
            agent = None
        record["settings"] = {agent: options} if agent else {}

        def work():
            return classify(collect_messages(run_flow(topic.strip(), record["settings"])))
    else:
        record["settings"] = options
        record["key"] = key_source  # "own", "free" or "owner"; the key itself is never saved
        if key_source == "free":
            use_free(USER)

        def report_progress(step: int, note: str = "") -> None:
            progress_state.update(step=step, note=note)

        def work():
            from pipeline import run_pipeline  # imported here so the Langflow version never needs it
            slots = shared()["slots"]
            if not slots.acquire(blocking=False):
                report_progress(-1)
                slots.acquire()
            try:
                report_progress(0, "")
                return run_pipeline(topic.strip(), groq_key, options, OPENALEX_KEY, S2_KEY, report_progress)
            finally:
                slots.release()

    box = st.status("Working on your review…", expanded=True)
    progress = box.empty()
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(work)
        while not job.done():
            elapsed = time.time() - t0
            if BACKEND == "langflow":
                now = max(i for i, (_, start) in enumerate(STEPS) if elapsed >= start)
                progress.markdown(steps_html(now, elapsed=elapsed), unsafe_allow_html=True)
            else:
                progress.markdown(steps_html(progress_state["step"], progress_state["note"], elapsed, live=True),
                                  unsafe_allow_html=True)
            time.sleep(0.5)
    secs = time.time() - t0
    try:
        parts = job.result()
        record.update(seconds=round(secs, 1), outputs=parts)
        path = save_run(record, MY_RUNS)
        st.session_state["last"] = {**record, "saved": str(path)}
        progress.empty()
        box.update(label=f"Review ready in {secs:.0f} s", state="complete", expanded=False)
    except Exception as e:
        if BACKEND == "direct" and key_source == "free":
            use_free(USER, -1)  # a failed run doesn't use up the free review
        record.update(seconds=round(secs, 1), error=str(e)[:2000])
        save_run(record, MY_RUNS)
        progress.empty()
        box.update(label="The review couldn't be finished", state="error", expanded=True)
        box.error(explain_error(e))
        if DEV:
            box.code(str(e)[:2000])

# ---------------------------------------------------------------- results
last = st.session_state.get("last")
if last and last.get("outputs"):
    parts = last["outputs"]
    report = parts.get("report", "")
    main, refs, appendix = split_report(report)
    sources = parse_sources(refs)
    st.markdown(summary_html(stats(parts, report, sources, last.get("seconds", 0))), unsafe_allow_html=True)

    slug = re.sub(r"[^A-Za-z0-9]+", "_", last["topic"])[:40].strip("_") or "review"
    d1, d2, _ = st.columns([1.3, 1.3, 2.4])
    d1.download_button("Download review (.md)", report or "", file_name=f"ResearchPilot_{slug}.md",
                       mime="text/markdown", disabled=not report, use_container_width=True)
    if sources:
        d2.download_button("Download source list (.csv)",
                           "id,title,authors,year,venue,url\n" + "\n".join(
                               ",".join('"' + str(s[k]).replace('"', '""') + '"'
                                        for k in ("id", "title", "authors", "year", "venue", "url"))
                               for s in sources),
                           file_name=f"ResearchPilot_{slug}_sources.csv", mime="text/csv", use_container_width=True)

    names = ["Review", f"Sources ({len(sources)})" if sources else "Sources", "Quality check"]
    if DEV:
        names += ["Agent log", "Full text", "Extraction"]
    tabs = st.tabs(names)
    with tabs[0]:
        with st.container(key="paper"):
            st.markdown(highlight_citations(main, sources) or "_No review text came back._", unsafe_allow_html=True)
        st.caption("Hover over or tab to a highlighted citation to see which paper it refers to.")
    with tabs[1]:
        if sources:
            st.markdown(sources_html(sources), unsafe_allow_html=True)
        else:
            st.markdown(refs or "_No sources were listed._")
    with tabs[2]:
        st.markdown("Before the review is shown, ResearchPilot checks that every citation points to a paper "
                    "in the source list and that every claim has a citation.")
        st.markdown(appendix or "_No quality check was returned for this review._")
    if DEV:
        for tab, key in zip(tabs[3:], ("agent", "retrieval", "extraction")):
            with tab:
                st.markdown(parts.get(key) or "_Nothing returned._")
        st.caption(f"Run saved to {last.get('saved', '')}")

# ---------------------------------------------------------------- sidebar: account and past reviews
with st.sidebar:
    if AUTH_ON:
        st.markdown(f"Signed in as **{st.user.get('name') or USER}**")
        st.button("Sign out", on_click=st.logout, use_container_width=True)
        st.divider()
    st.markdown("### Past reviews")
    runs = sorted(MY_RUNS.glob("*.json"), reverse=True)[:25] if MY_RUNS.exists() else []
    shown = 0
    for p in runs:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("error") and not DEV:
            continue
        when = d.get("started", "")[:16].replace("T", " ")
        label = (d.get("topic", "Untitled")[:60] + ("…" if len(d.get("topic", "")) > 60 else ""))
        if d.get("error"):
            st.caption(f"Failed: {label} ({when})")
            continue
        if st.button(label, key=f"open-{p.name}", help=f"Run on {when}", use_container_width=True):
            st.session_state["last"] = {**d, "saved": str(p)}
            st.rerun()
        st.caption(when)
        shown += 1
    if not shown:
        st.caption("Reviews you run will appear here.")
    elif AUTH_ON:
        st.caption("Past reviews are cleared when the app restarts. Download the ones you want to keep.")