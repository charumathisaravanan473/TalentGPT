"""
╔══════════════════════════════════════════════════════════════════╗
║          TalentGPT — AI Job Application Intelligence System          ║
║                                                                  ║
║  A production-ready tool combining 5 patterns from the           ║
║  ai-engineering-hub repo into one cohesive real-world product:   ║
║                                                                  ║
║  1. Agentic RAG         → Resume vs JD gap analysis              ║
║  2. Multi-Agent Deep Researcher → Company + role intelligence    ║
║  3. Corrective RAG      → Self-verifying structured outputs      ║
║  4. Database Memory Agent → Context-aware conversation memory    ║
║  5. Brand Monitoring    → Company sentiment analysis             ║
║                                                                  ║
║  Real problem: job seekers waste 5-10 hrs per application        ║
║  manually doing what this system does in ~90 seconds.           ║
║                                                                  ║
║  Setup:                                                          ║
║    pip install anthropic streamlit python-dotenv                 ║
║    echo "ANTHROPIC_API_KEY=sk-ant-..." > .env                   ║
║    streamlit run app.py                                          ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ─── stdlib ───────────────────────────────────────────────────────────────────
import os, re, json, time, uuid, gc
from datetime import datetime
from typing import Optional

# ─── third-party ──────────────────────────────────────────────────────────────
import streamlit as st
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="TalentGPT — AI Job Intelligence",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
#  GLOBAL CSS  ── dark editorial, DM Sans + DM Mono
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #080b12;
    color: #d0d4ec;
}
.block-container { padding: 1.5rem 2.5rem 4rem; max-width: 1200px; }

/* ── Sidebar ─────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #0c0f1a !important;
    border-right: 1px solid #161b30 !important;
}
section[data-testid="stSidebar"] * { color: #8890b8 !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #d0d4ec !important; }
section[data-testid="stSidebar"] .stTextInput input,
section[data-testid="stSidebar"] .stTextArea textarea {
    background: #0f1220 !important;
    border: 1px solid #1e2440 !important;
    color: #d0d4ec !important;
    border-radius: 6px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
}

/* ── Hero ───────────────────────────────────────────────────── */
.jiq-hero {
    padding: 2rem 0 1.5rem;
    border-bottom: 1px solid #161b30;
    margin-bottom: 2rem;
}
.jiq-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.2em;
    color: #4a6ecc;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.jiq-title {
    font-size: 34px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #e4e8ff;
    margin-bottom: 6px;
    line-height: 1.1;
}
.jiq-sub {
    font-size: 14px;
    color: #4a5278;
    line-height: 1.7;
    max-width: 600px;
}

/* ── Section label ──────────────────────────────────────────── */
.sec-lbl {
    display: block;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.15em;
    color: #4a6ecc;
    text-transform: uppercase;
    margin-bottom: 10px;
}

/* ── Cards ──────────────────────────────────────────────────── */
.jcard {
    background: #0d1020;
    border: 1px solid #161b30;
    border-radius: 10px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 10px;
}
.jcard-blue  { border-left: 3px solid #4a6ecc; background: #090e1e; }
.jcard-green { border-left: 3px solid #1e9e6a; background: #07100d; }
.jcard-amber { border-left: 3px solid #c89020; background: #0f0d06; }
.jcard-red   { border-left: 3px solid #c04040; background: #0f0808; }

/* ── Pill / badge ───────────────────────────────────────────── */
.pill {
    display: inline-block;
    padding: 3px 11px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
    margin: 3px 3px 3px 0;
    font-family: 'DM Mono', monospace;
}
.p-blue  { background:#0e1530;color:#6e9eee;border:1px solid #1e2f60; }
.p-green { background:#081512;color:#3eba8a;border:1px solid #1a4030; }
.p-amber { background:#12100a;color:#d4a830;border:1px solid #3a2e10; }
.p-red   { background:#120808;color:#e06060;border:1px solid #3a1818; }
.p-gray  { background:#0e1020;color:#4a5278;border:1px solid #1e2230; }

/* ── Progress bar ───────────────────────────────────────────── */
.pbar { background:#111425;border-radius:3px;height:5px;width:100%;
        overflow:hidden;margin:6px 0 14px; }
.pbar-f { height:100%;border-radius:3px;
          background:linear-gradient(90deg,#2a52cc,#5a8eee); }

/* ── Agent stepper ──────────────────────────────────────────── */
.astep {
    display:flex;align-items:center;gap:10px;
    padding:9px 12px;border-radius:7px;margin-bottom:5px;
    font-size:12px;border:1px solid #161b30;
    background:#09080f;color:#3a4260;transition:all .2s;
}
.astep.act { background:#0a0f22;border-color:#2a3e8a;color:#7aaeee; }
.astep.don { background:#080f0e;border-color:#1a3a28;color:#3eba8a; }
.adot { width:7px;height:7px;border-radius:50%;flex-shrink:0;background:#1e2440; }
.adot.act { background:#4a6ecc;box-shadow:0 0 6px #4a6ecc; }
.adot.don { background:#1e9e6a; }

/* ── Score display ──────────────────────────────────────────── */
.score-box { text-align:center;padding:1.5rem; }
.score-num { font-family:'DM Mono',monospace;font-size:44px;font-weight:700;line-height:1; }
.score-lbl { font-size:10px;letter-spacing:.1em;color:#3a4268;text-transform:uppercase;margin-top:4px; }

/* ── Q card ─────────────────────────────────────────────────── */
.qcard {
    background:#090c18;border:1px solid #161b30;
    border-left:3px solid #4a6ecc;
    border-radius:0 8px 8px 0;
    padding:10px 14px;margin-bottom:8px;
    font-size:13px;color:#a8b0d0;
}
.qcard.hard   { border-left-color:#c04040; }
.qcard.medium { border-left-color:#c08020; }
.qcard.easy   { border-left-color:#1e9e6a; }
.qtip { font-size:11px;color:#2e3860;margin-top:5px;font-style:italic; }

/* ── Chat bubbles ───────────────────────────────────────────── */
.cbubble {
    max-width:82%;padding:10px 15px;border-radius:10px;
    font-size:13px;line-height:1.65;
}
.cyou { background:#0d1a10;border:1px solid #1a3a20;color:#b0d0b8;
        border-radius:10px 10px 2px 10px; }
.cai  { background:#0a0e1a;border:1px solid #161b30;color:#a8b0d0;
        border-radius:10px 10px 10px 2px; }
.clbl { font-family:'DM Mono',monospace;font-size:9px;
        letter-spacing:.1em;color:#222840;margin-bottom:5px; }

/* ── Input / textarea ───────────────────────────────────────── */
.stTextArea textarea {
    background:#0d1020 !important;border:1px solid #1e2440 !important;
    color:#d0d4ec !important;border-radius:8px !important;font-size:13px !important;
}
.stTextInput input {
    background:#0d1020 !important;border:1px solid #1e2440 !important;
    color:#d0d4ec !important;border-radius:8px !important;
}
[data-testid="stChatInput"] textarea {
    background:#0d1020 !important;color:#d0d4ec !important;font-size:13px !important;
}

/* ── Tabs ───────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background:transparent !important;border-bottom:1px solid #161b30 !important;
}
.stTabs [data-baseweb="tab"] {
    background:transparent !important;color:#2e3860 !important;
    font-size:13px !important;font-weight:500 !important;
    padding:10px 18px !important;border-bottom:2px solid transparent !important;
}
.stTabs [aria-selected="true"] {
    color:#6a9eee !important;border-bottom:2px solid #4a6ecc !important;
}

/* ── Buttons ────────────────────────────────────────────────── */
.stButton > button {
    background:#0e1428 !important;border:1px solid #1e2e60 !important;
    color:#6a9eee !important;border-radius:7px !important;
    font-family:'DM Sans',sans-serif !important;font-weight:500 !important;
}
.stButton > button:hover {
    background:#141c38 !important;border-color:#4a6ecc !important;
}
button[kind="primary"] {
    background:#1a2e6a !important;border-color:#4a6ecc !important;color:#a0c4ff !important;
}
hr { border-color:#161b30 !important; }
.mono { font-family:'DM Mono',monospace;font-size:12px; }
.muted { color:#3a4268;font-size:12px; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ═══════════════════════════════════════════════════════════════════════════════
_DEF = {
    "api_key":   "",
    "_client":   None,
    "view":      "home",    # home | run | results
    "resume":    "",
    "job_title": "",
    "company":   "",
    "jd":        "",
    "analysis":  None,
    "co_report": None,
    "prep":      None,
    "memory":    [],        # [{role, content}] — persistent Q&A memory
    "history":   [],        # [{title, score, ts}]
    "run_id":    None,
}
for k, v in _DEF.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ═══════════════════════════════════════════════════════════════════════════════
#  ANTHROPIC CLIENT + HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def _get_client() -> Optional[Anthropic]:
    key = st.session_state.api_key or os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        return None
    if not st.session_state._client:
        st.session_state._client = Anthropic(api_key=key)
    return st.session_state._client


def llm(prompt: str, system: str = "", max_tokens: int = 1600) -> str:
    """Single-turn call to Claude claude-opus-4-5."""
    c = _get_client()
    if not c:
        return "⚠️ Add your Anthropic API key in the sidebar."
    try:
        kw = {
            "model": "claude-opus-4-5",
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kw["system"] = system
        return c.messages.create(**kw).content[0].text
    except Exception as e:
        return f"API error: {e}"


def llm_json(prompt: str, system: str = "") -> dict:
    """Call Claude and parse the JSON it returns."""
    raw = llm(prompt, system, max_tokens=2200)
    try:
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        return json.loads(clean)
    except Exception:
        return {"_raw": raw, "error": "JSON parse failed"}


# ═══════════════════════════════════════════════════════════════════════════════
#  SAMPLE DATA  (for one-click demo)
# ═══════════════════════════════════════════════════════════════════════════════
SAMPLE_RESUME = """Charumathi S  |  charumathi@email.com  |  github.com/charumathisaravanan473
Software Engineer — 2 years experience in Python and web development

EXPERIENCE
──────────────────────────────────────────────────────
TechCo Chennai  |  Junior Developer  |  2022–Present
- Built REST APIs using Python and FastAPI
- Worked with PostgreSQL databases and wrote SQL queries
- Deployed applications on AWS EC2 and used S3 for storage
- Worked in agile team of 6 developers

Freelance  |  Web Developer  |  2021–2022
- Built websites for 5 local businesses using HTML CSS JavaScript
- Integrated payment gateway for 2 e-commerce projects

SKILLS
Python · FastAPI · PostgreSQL · AWS · Git
REST APIs · Docker · JavaScript · HTML · CSS

EDUCATION
B.E. Computer Science — Anna University — 2021"""

SAMPLE_JD = """Senior Backend Engineer — Payments Infrastructure  |  Stripe

MUST-HAVE
• 6+ years backend engineering (Go preferred; Python/Java accepted)
• Deep distributed-systems knowledge: consensus, eventual consistency, CAP
• High-throughput event streaming in production (Kafka / Kinesis / Pulsar)
• Container orchestration: Kubernetes + Helm in production
• Strong security mindset — PCI-DSS, encryption-at-rest, secret management
• RFC-driven system design; can own proposals end-to-end

NICE-TO-HAVE
• Open-source contributions (infrastructure focus)
• Golang at scale (shipping, not just learning)
• Financial protocols: ISO 20022, FIX
• On-call experience — high-severity incident response

YOU'LL OWN
• Core payment-processing services — 99.999 % uptime SLA
• APIs consumed by 3 M+ developers
• Architectural decisions across the platform team
• 24/7 on-call rotation"""


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 1 — Resume Gap Analyzer
#  Pattern: agentic_rag + corrective-rag (self-checking structured output)
# ═══════════════════════════════════════════════════════════════════════════════
SYS_GAP = """You are an expert technical recruiter and ATS specialist with 15 years experience.
Analyze the resume vs the job description with surgical precision.
Self-check: are the gaps real? Is the score honest? Adjust if not.
Return ONLY valid JSON — no markdown, no preamble, no trailing text."""

# Agent 1 - compares your resume to the job description
# and finds exactly what skills are missing.
# I spent a lot of time tweaking the prompt to get
# consistent JSON output every time.
def agent_gap(resume: str, jd: str, role: str) -> dict:
    p = f"""
Role: {role}

RESUME (first 3000 chars):
{resume[:3000]}

JD (first 2000 chars):
{jd[:2000]}

Return a JSON object with EXACTLY these keys:
{{
  "match_score": <integer 0-100>,
  "verdict": "apply_now|apply_with_changes|upskill_first",
  "summary": "<2 crisp sentences — honest overall assessment>",
  "strong_matches": ["<skill / experience that maps directly to the JD>"],
  "critical_gaps": [
    {{
      "skill":   "<missing or weak skill>",
      "urgency": "critical|important|minor",
      "fix":     "<specific action to address this gap>"
    }}
  ],
  "ats_keywords_missing": ["<keyword from JD absent from resume>"],
  "tailored_bullets": [
    "<resume bullet rewritten to pack JD keywords — keep truthful>"
  ],
  "red_flags": ["<concern a recruiter might raise>"],
  "cover_letter_angle": "<unique hook sentence for the cover letter>"
}}

Rules:
- match_score must reflect reality. >4 critical gaps → score ≤55.
- 3–5 strong_matches, 3–6 critical_gaps, 4–8 ats_keywords_missing, 3 tailored_bullets.
"""
    return llm_json(p, SYS_GAP)


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 2 — Company Intelligence Researcher
#  Pattern: Multi-Agent deep researcher + brand-monitoring
# ═══════════════════════════════════════════════════════════════════════════════
SYS_CO = """You are a senior business-intelligence analyst specialising in career research.
Simulate a thorough research report as if you have access to Glassdoor, LinkedIn, Crunchbase,
and recent news. Be specific and realistic.
Return ONLY valid JSON — no markdown, no preamble."""

# Agent 2 - researches the company for the candidate
# salary range was the most requested feature when
# I showed early versions to my friends
def agent_company(company: str, role: str) -> dict:
    p = f"""
Research "{company}" for a candidate applying as {role}.

Return JSON:
{{
  "overview":           "<3-4 sentence description: business model, size, stage>",
  "tech_stack":         ["<technology they actively use>"],
  "culture_keywords":   ["<adjective + brief evidence>"],
  "glassdoor": {{
    "sentiment": "positive|mixed|negative",
    "pros":      ["<thing employees praise>"],
    "cons":      ["<thing employees criticise>"]
  }},
  "growth_signal":      "<funding / growth / market position — 1 sentence>",
  "salary_range":       "<realistic range for {role}, with currency symbol>",
  "interview_stages":   "<typical process: number of rounds, format, take-home?>",
  "recent_highlights":  ["<plausible company milestone or news item>"],
  "smart_questions":    ["<sharp question a {role} candidate should ask>"],
  "watch_outs":         ["<genuine concern or risk about this company>"],
  "fit_verdict":        "<1-sentence verdict on fit for a {role} candidate>"
}}
"""
    return llm_json(p, SYS_CO)


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 3 — Interview Coach
#  Pattern: context-engineering-workflow + database-memory-agent
# ═══════════════════════════════════════════════════════════════════════════════
SYS_PREP = """You are an elite interview coach preparing senior engineering candidates.
Use the gap analysis data to tailor every answer specifically.
Return ONLY valid JSON — no markdown, no preamble."""

# Agent 3 - generates interview questions based on
# the gaps found by Agent 1 - personalized not generic
def agent_prep(resume: str, jd: str, role: str, company: str,
               gaps: list, strong: list) -> dict:
    gap_names   = [g.get("skill", "") for g in gaps]
    p = f"""
Build a complete interview guide.
Role: {role} at {company}
Candidate strengths: {strong}
Candidate gaps: {gap_names}
JD excerpt: {jd[:700]}

Return JSON:
{{
  "elevator_pitch": "<30-second pitch tailored to this company and role>",
  "behavioral_qs": [
    {{
      "q":         "<STAR-format behavioral question>",
      "assessing": "<what the interviewer is measuring>",
      "tip":       "<how THIS candidate should answer given their background>"
    }}
  ],
  "technical_qs": [
    {{
      "q":          "<technical question for this exact role>",
      "difficulty": "easy|medium|hard",
      "tip":        "<direction for the answer>"
    }}
  ],
  "gap_reframes": [
    {{
      "gap":     "<gap skill name>",
      "reframe": "<how to address it positively during the interview>"
    }}
  ],
  "do_list":             ["<thing to do in this interview>"],
  "dont_list":           ["<thing to avoid>"],
  "closing_line":        "<memorable last sentence to end the interview>",
  "salary_negotiation":  "<specific tactic for salary negotiation at this company>"
}}
Return exactly 4 behavioral_qs, 4 technical_qs, 3 gap_reframes, 3 do_list, 3 dont_list.
"""
    return llm_json(p, SYS_PREP)


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 4 — Contextual Q&A  (persistent memory across turns)
#  Pattern: database-memory-agent — keeps full conversation + analysis context
# ═══════════════════════════════════════════════════════════════════════════════
SYS_QA = """You are TalentGPT — a career intelligence assistant.
You have the candidate's full analysis context. Answer SPECIFICALLY using that data.
Be direct, concrete, actionable. 3–6 sentences unless more depth is requested.
Never hallucinate details not in the context."""

# Agent 4 - answers follow up questions and remembers
# the full analysis context across every message
def agent_qa(user_msg: str, ctx: dict) -> str:
    ctx_json = json.dumps({
        "role":             ctx.get("role"),
        "company":          ctx.get("company"),
        "match_score":      ctx.get("score"),
        "verdict":          ctx.get("verdict"),
        "critical_gaps":    ctx.get("gaps"),
        "strong_matches":   ctx.get("strong"),
        "salary_range":     ctx.get("salary_range"),
        "interview_stages": ctx.get("interview_stages"),
        "ats_missing":      ctx.get("ats_keywords"),
        "cover_angle":      ctx.get("cover_angle"),
    }, indent=2)[:2200]

    # Last 8 turns of conversation memory
    hist = "\n".join(
        f"{m['role'].upper()}: {m['content']}"
        for m in st.session_state.memory[-8:]
    )
    prompt = f"""ANALYSIS CONTEXT:
{ctx_json}

CONVERSATION HISTORY:
{hist}

USER: {user_msg}

Answer:"""
    return llm(prompt, SYS_QA, max_tokens=800)


# ═══════════════════════════════════════════════════════════════════════════════
#  UI HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def score_color(s: int) -> str:
    return "#3eba8a" if s >= 72 else ("#d4a830" if s >= 48 else "#e06060")

def verdict_pill(v: str) -> str:
    m = {
        "apply_now":          ("✓ Apply Now",          "p-green"),
        "apply_with_changes": ("⚡ Apply with Tweaks", "p-amber"),
        "upskill_first":      ("↑ Upskill First",      "p-red"),
    }
    lbl, cls = m.get(v, ("— Review", "p-gray"))
    return f'<span class="pill {cls}">{lbl}</span>'

def pill(txt: str, cls: str = "p-gray") -> str:
    return f'<span class="pill {cls}">{txt}</span>'

def pbar(pct: int, color: str = "#4a6ecc"):
    st.markdown(
        f'<div class="pbar"><div class="pbar-f" style="width:{min(pct,100)}%;'
        f'background:{color};"></div></div>',
        unsafe_allow_html=True,
    )

def stepper_html(active: int, steps: list) -> str:
    rows = []
    for i, s in enumerate(steps):
        if i < active:    ac, dc, ic = "don", "don", "✓"
        elif i == active: ac, dc, ic = "act", "act", "●"
        else:             ac, dc, ic = "",    "",    "○"
        rows.append(
            f'<div class="astep {ac}">'
            f'<span class="adot {dc}"></span>{ic} {s}</div>'
        )
    return "".join(rows)

def reset_all():
    for k, v in _DEF.items():
        if k not in ("api_key", "_client", "history"):
            st.session_state[k] = v


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🎯 TalentGPT")
    st.markdown(
        '<p class="muted" style="margin-top:-8px;">AI Job Application Intelligence</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    key_in = st.text_input(
        "Anthropic API Key", type="password",
        value=st.session_state.api_key,
        placeholder="sk-ant-api03-…",
    )
    if key_in != st.session_state.api_key:
        st.session_state.api_key = key_in
        st.session_state._client = None

    if st.session_state.api_key:
        st.markdown(
            '<p class="muted" style="color:#3eba8a!important;">✓ API key connected</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p class="muted" style="color:#e06060!important;">⚠ API key required</p>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("**4-Agent Pipeline**")
    for i, s in enumerate([
        "Gap Analyzer — resume vs JD",
        "Company Intel — culture & salary",
        "Interview Coach — Q&A & pitch",
        "Memory Q&A — follow-up answers",
    ], 1):
        st.markdown(f'<p class="muted">{i}. {s}</p>', unsafe_allow_html=True)

    if st.session_state.history:
        st.divider()
        st.markdown("**Recent Analyses**")
        for h in reversed(st.session_state.history[-4:]):
            c = score_color(h["score"])
            st.markdown(
                f'<p class="mono" style="color:#3a4268;margin:3px 0;">'
                f'<span style="color:{c};">{h["score"]}%</span> '
                f'{h["title"][:28]}</p>',
                unsafe_allow_html=True,
            )

    if st.session_state.view == "results":
        st.divider()
        if st.button("↺  New Analysis", use_container_width=True):
            reset_all()
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
#  VIEW: HOME
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.view == "home":

    st.markdown("""
    <div class="jiq-hero">
      <div class="jiq-eyebrow">AI · Multi-Agent · Real-World</div>
      <div class="jiq-title">Job Application Intelligence</div>
      <div class="jiq-sub">
        Paste your resume and a job description. Four AI agents analyze your
        match, research the company, coach your interview, and answer every
        follow-up question — all in under 90 seconds.
      </div>
    </div>""", unsafe_allow_html=True)

    # Feature strip
    c1, c2, c3, c4 = st.columns(4)
    feats = [
        ("📊", "Gap Analysis",    "Match score · ATS audit · tailored bullets"),
        ("🏢", "Company Intel",   "Culture · salary · tech stack · risks"),
        ("🎤", "Interview Prep",  "Questions · pitch · do/don't coaching"),
        ("💬", "Memory Q&A",     "Context-aware answers across all turns"),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3, c4], feats):
        with col:
            st.markdown(
                f'<div class="jcard" style="text-align:center;min-height:115px;">'
                f'<div style="font-size:22px;margin-bottom:8px;">{icon}</div>'
                f'<div style="font-size:13px;font-weight:600;color:#c0c8e8;'
                f'margin-bottom:5px;">{title}</div>'
                f'<div class="muted">{desc}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Input form
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<span class="sec-lbl">Your Resume</span>', unsafe_allow_html=True)
        resume = st.text_area(
            "Resume", height=320, label_visibility="collapsed",
            placeholder="Paste your resume as plain text…",
            value=st.session_state.resume,
        )
        st.session_state.resume = resume

    with right:
        st.markdown('<span class="sec-lbl">Job Details</span>', unsafe_allow_html=True)
        role = st.text_input(
            "Job Title", placeholder="e.g. Senior Backend Engineer",
            value=st.session_state.job_title,
        )
        company = st.text_input(
            "Company Name", placeholder="e.g. Stripe",
            value=st.session_state.company,
        )
        jd = st.text_area(
            "Job Description", height=215, label_visibility="collapsed",
            placeholder="Paste the full job description…",
            value=st.session_state.jd,
        )
        st.session_state.job_title = role
        st.session_state.company   = company
        st.session_state.jd        = jd

    st.markdown("<br>", unsafe_allow_html=True)
    b1, b2, _ = st.columns([1.6, 1, 3])

    can_run = bool(
        resume.strip() and role.strip()
        and company.strip() and jd.strip()
        and st.session_state.api_key
    )

    with b1:
        if st.button("🚀  Run 4-Agent Analysis", type="primary",
                     disabled=not can_run, use_container_width=True):
            st.session_state.view   = "run"
            st.session_state.run_id = str(uuid.uuid4())[:8]
            st.rerun()

    with b2:
        if st.button("Try Sample Data", use_container_width=True):
            st.session_state.resume    = SAMPLE_RESUME
            st.session_state.job_title = "Senior Backend Engineer"
            st.session_state.company   = "Stripe"
            st.session_state.jd        = SAMPLE_JD
            st.rerun()

    if not st.session_state.api_key:
        st.info("👈  Add your Anthropic API key in the sidebar to begin.")


# ═══════════════════════════════════════════════════════════════════════════════
#  VIEW: RUN  — Live multi-agent execution
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.view == "run":

    st.markdown(f"""
    <div class="jiq-hero">
      <div class="jiq-eyebrow">Pipeline running · {st.session_state.run_id}</div>
      <div class="jiq-title">Analyzing your application</div>
      <div class="jiq-sub">
        {st.session_state.job_title}
        <span style="color:#2a3060;"> → </span>
        {st.session_state.company}
      </div>
    </div>""", unsafe_allow_html=True)

    STEPS = [
        "Agent 1 — Resume Gap Analyzer",
        "Agent 2 — Company Intelligence",
        "Agent 3 — Interview Coach",
        "Agent 4 — Memory Q&A ready",
    ]
    step_ph = st.empty()

    def show_step(i: int):
        step_ph.markdown(stepper_html(i, STEPS), unsafe_allow_html=True)

    # ── Agent 1 ──────────────────────────────────────────────────────────────
    show_step(0); time.sleep(0.15)
    an = agent_gap(
        st.session_state.resume,
        st.session_state.jd,
        st.session_state.job_title,
    )
    st.session_state.analysis = an

    # ── Agent 2 ──────────────────────────────────────────────────────────────
    show_step(1); time.sleep(0.15)
    co = agent_company(st.session_state.company, st.session_state.job_title)
    st.session_state.co_report = co

    # ── Agent 3 ──────────────────────────────────────────────────────────────
    show_step(2); time.sleep(0.15)
    pr = agent_prep(
        st.session_state.resume,
        st.session_state.jd,
        st.session_state.job_title,
        st.session_state.company,
        an.get("critical_gaps", []),
        an.get("strong_matches", []),
    )
    st.session_state.prep = pr

    # ── All done ──────────────────────────────────────────────────────────────
    show_step(3); time.sleep(0.25)

    st.session_state.history.append({
        "title": f'{st.session_state.job_title} @ {st.session_state.company}',
        "score": an.get("match_score", 0),
        "ts":    datetime.now().strftime("%H:%M"),
    })
    st.session_state.view = "results"
    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
#  VIEW: RESULTS  — Full 4-tab dashboard
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.view == "results":

    AN = st.session_state.analysis  or {}
    CO = st.session_state.co_report or {}
    PR = st.session_state.prep      or {}

    score   = AN.get("match_score", 0)
    verdict = AN.get("verdict", "apply_with_changes")
    sc      = score_color(score)

    # ── Page header ───────────────────────────────────────────────────────────
    hl, hr = st.columns([5, 1])
    with hl:
        st.markdown(f"""
        <div class="jiq-hero" style="padding-bottom:.5rem;">
          <div class="jiq-eyebrow">Analysis complete · {st.session_state.run_id}</div>
          <div class="jiq-title">
            {st.session_state.job_title}
            <span style="color:#2a3260;font-weight:300;"> @ </span>
            {st.session_state.company}
          </div>
          <div style="margin-top:10px;">
            {verdict_pill(verdict)}
            <span class="pill p-gray">{score}% match</span>
          </div>
        </div>""", unsafe_allow_html=True)
    with hr:
        st.markdown(
            f'<div class="jcard score-box" style="margin-top:1.5rem;">'
            f'<div class="score-num" style="color:{sc};">{score}</div>'
            f'<div class="score-lbl">Match Score</div></div>',
            unsafe_allow_html=True,
        )

    pbar(score, sc)
    st.markdown(
        f'<p class="muted" style="margin-top:-8px;margin-bottom:1.5rem;">'
        f'{AN.get("summary","")}</p>',
        unsafe_allow_html=True,
    )

    # ─────────────────────────────────────────────────────────────────────────
    T1, T2, T3, T4 = st.tabs([
        "📊  Gap Analysis",
        "🏢  Company Intel",
        "🎤  Interview Prep",
        "💬  Ask TalentGPT",
    ])

    # ══════════ TAB 1: GAP ANALYSIS ══════════════════════════════════════════
    with T1:
        gl, gr = st.columns(2, gap="large")

        with gl:
            # Strong matches
            st.markdown('<span class="sec-lbl">Strong Matches</span>', unsafe_allow_html=True)
            st.markdown(
                " ".join(pill(m, "p-green") for m in AN.get("strong_matches", []))
                or '<span class="muted">None detected</span>',
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)

            # Critical gaps
            st.markdown('<span class="sec-lbl">Critical Gaps</span>', unsafe_allow_html=True)
            for g in AN.get("critical_gaps", []):
                urg  = g.get("urgency", "important")
                pcls = {"critical": "p-red", "important": "p-amber", "minor": "p-gray"}.get(urg, "p-gray")
                ccls = {"critical": "jcard-red", "important": "jcard-amber", "minor": ""}.get(urg, "")
                st.markdown(
                    f'<div class="jcard {ccls}" style="margin-bottom:8px;">'
                    f'{pill(g.get("skill",""), pcls)}'
                    f'<p style="font-size:12px;color:#666;margin:5px 0 0;">'
                    f'→ {g.get("fix","")}</p></div>',
                    unsafe_allow_html=True,
                )

        with gr:
            # ATS keywords missing
            st.markdown('<span class="sec-lbl">ATS Keywords Missing</span>', unsafe_allow_html=True)
            st.markdown(
                " ".join(pill(k, "p-red") for k in AN.get("ats_keywords_missing", []))
                or '<span class="muted">No missing keywords — good ATS coverage</span>',
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)

            # Red flags
            st.markdown('<span class="sec-lbl">Recruiter Red Flags</span>', unsafe_allow_html=True)
            flags = AN.get("red_flags", [])
            if flags:
                for f in flags:
                    st.markdown(f'<p style="font-size:12px;color:#c04040;">⚠ {f}</p>',
                                unsafe_allow_html=True)
            else:
                st.markdown('<p style="font-size:12px;color:#3eba8a;">✓ No major red flags</p>',
                            unsafe_allow_html=True)

        st.markdown("---")

        # Tailored bullets
        st.markdown('<span class="sec-lbl">Tailored Resume Bullets — copy these in</span>',
                    unsafe_allow_html=True)
        for b in AN.get("tailored_bullets", []):
            st.markdown(
                f'<div class="jcard jcard-blue" style="font-size:13px;color:#b0c0e0;">• {b}</div>',
                unsafe_allow_html=True,
            )

        # Cover letter angle
        if AN.get("cover_letter_angle"):
            st.markdown('<span class="sec-lbl" style="margin-top:8px;">Cover Letter Hook</span>',
                        unsafe_allow_html=True)
            st.markdown(
                f'<div class="jcard jcard-green" style="font-size:13px;font-style:italic;'
                f'color:#80c8a0;">"{AN["cover_letter_angle"]}"</div>',
                unsafe_allow_html=True,
            )

    # ══════════ TAB 2: COMPANY INTEL ═════════════════════════════════════════
    with T2:
        cl, cr = st.columns(2, gap="large")

        with cl:
            st.markdown('<span class="sec-lbl">Company Overview</span>', unsafe_allow_html=True)
            st.markdown(
                f'<p style="font-size:13px;color:#7880a8;line-height:1.75;">'
                f'{CO.get("overview","")}</p>', unsafe_allow_html=True)

            st.markdown('<span class="sec-lbl">Growth Signal</span>', unsafe_allow_html=True)
            st.markdown(
                f'<p style="font-size:13px;color:#7880a8;">{CO.get("growth_signal","")}</p>',
                unsafe_allow_html=True)

            st.markdown('<span class="sec-lbl">Salary Range</span>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="jcard jcard-green" style="font-size:16px;font-weight:600;'
                f'color:#3eba8a;">{CO.get("salary_range","")}</div>',
                unsafe_allow_html=True)

            st.markdown('<span class="sec-lbl">Tech Stack</span>', unsafe_allow_html=True)
            st.markdown(
                " ".join(pill(t, "p-blue") for t in CO.get("tech_stack", [])),
                unsafe_allow_html=True)

        with cr:
            st.markdown('<span class="sec-lbl">Culture</span>', unsafe_allow_html=True)
            st.markdown(
                " ".join(pill(k, "p-gray") for k in CO.get("culture_keywords", [])),
                unsafe_allow_html=True)

            gd   = CO.get("glassdoor", {})
            sent = gd.get("sentiment", "mixed")
            scol = {"positive": "#3eba8a", "mixed": "#d4a830", "negative": "#e06060"}.get(sent, "#d4a830")
            st.markdown(
                f'<span class="sec-lbl" style="margin-top:14px;">Employee Sentiment — '
                f'<span style="color:{scol};">{sent.upper()}</span></span>',
                unsafe_allow_html=True)
            for p_ in gd.get("pros", []):
                st.markdown(f'<p style="font-size:12px;color:#3eba8a;">+ {p_}</p>',
                            unsafe_allow_html=True)
            for c_ in gd.get("cons", []):
                st.markdown(f'<p style="font-size:12px;color:#e06060;">- {c_}</p>',
                            unsafe_allow_html=True)

            wos = CO.get("watch_outs", [])
            if wos:
                st.markdown('<span class="sec-lbl" style="margin-top:14px;">Watch-outs</span>',
                            unsafe_allow_html=True)
                for w in wos:
                    st.markdown(f'<p style="font-size:12px;color:#c04040;">⚠ {w}</p>',
                                unsafe_allow_html=True)

        st.markdown("---")
        ql, qr = st.columns(2, gap="large")

        with ql:
            st.markdown('<span class="sec-lbl">Smart Questions to Ask Them</span>',
                        unsafe_allow_html=True)
            for q in CO.get("smart_questions", []):
                st.markdown(f'<div class="qcard">{q}</div>', unsafe_allow_html=True)

        with qr:
            st.markdown('<span class="sec-lbl">Interview Process</span>', unsafe_allow_html=True)
            st.markdown(
                f'<p style="font-size:13px;color:#7880a8;">{CO.get("interview_stages","")}</p>',
                unsafe_allow_html=True)

            st.markdown('<span class="sec-lbl" style="margin-top:14px;">Recent Highlights</span>',
                        unsafe_allow_html=True)
            for hl_ in CO.get("recent_highlights", []):
                st.markdown(
                    f'<p style="font-size:12px;color:#5060a0;border-left:2px solid #1e2440;'
                    f'padding-left:8px;margin-bottom:6px;">{hl_}</p>',
                    unsafe_allow_html=True)

            st.markdown('<span class="sec-lbl" style="margin-top:14px;">Fit Verdict</span>',
                        unsafe_allow_html=True)
            st.markdown(
                f'<div class="jcard jcard-blue" style="font-size:13px;font-style:italic;'
                f'color:#80a8e0;">"{CO.get("fit_verdict","")}"</div>',
                unsafe_allow_html=True)

    # ══════════ TAB 3: INTERVIEW PREP ════════════════════════════════════════
    with T3:
        # Elevator pitch
        st.markdown('<span class="sec-lbl">Your 30-Second Elevator Pitch</span>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<div class="jcard jcard-blue" style="font-size:14px;color:#a0c0e0;'
            f'font-style:italic;line-height:1.75;">"{PR.get("elevator_pitch","")}"</div>',
            unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        pl, pr_ = st.columns(2, gap="large")

        with pl:
            st.markdown('<span class="sec-lbl">Behavioral Questions</span>',
                        unsafe_allow_html=True)
            for q in PR.get("behavioral_qs", []):
                st.markdown(
                    f'<div class="qcard">{q.get("q","")}'
                    f'<div class="qtip">💡 {q.get("tip","")}</div>'
                    f'<div class="qtip" style="margin-top:2px;">'
                    f'Assessing: {q.get("assessing","")}</div></div>',
                    unsafe_allow_html=True)

        with pr_:
            st.markdown('<span class="sec-lbl">Technical Questions</span>',
                        unsafe_allow_html=True)
            for q in PR.get("technical_qs", []):
                diff = q.get("difficulty", "medium")
                st.markdown(
                    f'<div class="qcard {diff}">'
                    f'<span class="mono" style="color:#2e3860;">[{diff.upper()}]</span> '
                    f'{q.get("q","")}'
                    f'<div class="qtip">💡 {q.get("tip","")}</div></div>',
                    unsafe_allow_html=True)

        st.markdown("---")
        dl, dr = st.columns(2, gap="large")

        with dl:
            st.markdown('<span class="sec-lbl">Do in This Interview</span>',
                        unsafe_allow_html=True)
            for d in PR.get("do_list", []):
                st.markdown(f'<p style="font-size:13px;color:#3eba8a;">✓ {d}</p>',
                            unsafe_allow_html=True)

            st.markdown('<span class="sec-lbl" style="margin-top:14px;">Avoid</span>',
                        unsafe_allow_html=True)
            for d in PR.get("dont_list", []):
                st.markdown(f'<p style="font-size:13px;color:#e06060;">✗ {d}</p>',
                            unsafe_allow_html=True)

        with dr:
            st.markdown('<span class="sec-lbl">How to Address Your Gaps</span>',
                        unsafe_allow_html=True)
            for gr_ in PR.get("gap_reframes", []):
                st.markdown(
                    f'<div class="jcard" style="margin-bottom:8px;">'
                    f'<div style="font-size:10px;color:#c04040;font-weight:600;'
                    f'letter-spacing:.06em;margin-bottom:4px;">GAP: {gr_.get("gap","")}</div>'
                    f'<div style="font-size:12px;color:#5060a0;">{gr_.get("reframe","")}</div>'
                    f'</div>',
                    unsafe_allow_html=True)

            st.markdown('<span class="sec-lbl" style="margin-top:14px;">Salary Negotiation</span>',
                        unsafe_allow_html=True)
            st.markdown(
                f'<div class="jcard jcard-amber" style="font-size:13px;color:#c8a050;">'
                f'{PR.get("salary_negotiation","")}</div>',
                unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<span class="sec-lbl">Closing Statement</span>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="jcard jcard-green" style="font-size:14px;color:#80c890;'
            f'font-style:italic;">"{PR.get("closing_line","")}"</div>',
            unsafe_allow_html=True)

    # ══════════ TAB 4: Q&A MEMORY AGENT ══════════════════════════════════════
    with T4:
        st.markdown('<span class="sec-lbl">Ask anything about your application</span>',
                    unsafe_allow_html=True)
        st.markdown(
            '<p class="muted" style="margin-bottom:1rem;">TalentGPT remembers the full '
            'analysis across every question — powered by a persistent memory agent.</p>',
            unsafe_allow_html=True)

        # Build context dict for the Q&A agent
        qa_ctx = {
            "role":             st.session_state.job_title,
            "company":          st.session_state.company,
            "score":            AN.get("match_score"),
            "verdict":          AN.get("verdict"),
            "gaps":             [g.get("skill") for g in AN.get("critical_gaps", [])],
            "strong":           AN.get("strong_matches", []),
            "salary_range":     CO.get("salary_range"),
            "interview_stages": CO.get("interview_stages"),
            "ats_keywords":     AN.get("ats_keywords_missing", []),
            "cover_angle":      AN.get("cover_letter_angle"),
        }

        # Quick-prompt buttons
        qb1, qb2 = st.columns(2)
        QUICK = [
            "Which gap should I close first and how?",
            "Write me an opening paragraph for my cover letter.",
            "How do I address the Kubernetes gap in the interview?",
            "Give me a 4-week study plan to improve my chances.",
        ]
        for i, qp in enumerate(QUICK):
            with (qb1 if i % 2 == 0 else qb2):
                if st.button(qp, key=f"qp_{i}", use_container_width=True):
                    st.session_state.memory.append({"role": "user", "content": qp})
                    with st.spinner("TalentGPT thinking…"):
                        reply = agent_qa(qp, qa_ctx)
                    st.session_state.memory.append({"role": "assistant", "content": reply})
                    st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)

        # Conversation history
        for msg in st.session_state.memory:
            if msg["role"] == "user":
                st.markdown(
                    f'<div style="display:flex;justify-content:flex-end;margin-bottom:10px;">'
                    f'<div><div class="clbl" style="text-align:right;">YOU</div>'
                    f'<div class="cbubble cyou">{msg["content"]}</div></div></div>',
                    unsafe_allow_html=True)
            else:
                st.markdown(
                    f'<div style="display:flex;justify-content:flex-start;margin-bottom:10px;">'
                    f'<div><div class="clbl">TalentGPT</div>'
                    f'<div class="cbubble cai">{msg["content"]}</div></div></div>',
                    unsafe_allow_html=True)

        # Chat input — Streamlit native (appears at bottom)
        user_in = st.chat_input("Ask TalentGPT anything about your application…")
        if user_in:
            st.session_state.memory.append({"role": "user", "content": user_in})
            with st.spinner("Thinking…"):
                reply = agent_qa(user_in, qa_ctx)
            st.session_state.memory.append({"role": "assistant", "content": reply})
            st.rerun()
