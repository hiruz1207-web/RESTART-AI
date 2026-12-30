"""RESTART AI — a calm, task-recovery focused Streamlit application."""
from datetime import date, datetime, timedelta
from pathlib import Path
from collections import Counter
import base64
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from restart import recommender, storage, task_planner, plan_storage

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "restart_ai.joblib"
COMPANION_IMAGE = ROOT / "assets" / "moss_3d.png"
COMPANION_GIF = ROOT / "assets" / "moss_idle.gif"
DB_PATH = ROOT / "tasks.db"
CATEGORIES = ["Study", "Work", "Home", "Personal", "Health", "Admin", "Creative", "Other"]
BLOCKERS = [
    "I'm not sure where to begin",
    "It feels too big or overwhelming",
    "I don't have enough time",
    "I've lost motivation",
    "I'm worried I won't do it well",
    "I got distracted by other things",
    "Something else / I'm not sure",
]
BLOCKER_GUIDANCE = {
    "I'm not sure where to begin": "Make the first move a discovery step: open the task and identify just one thing that needs doing.",
    "It feels too big or overwhelming": "Shrink the task until the first step feels almost too easy. You are not committing to the whole task.",
    "I don't have enough time": "Choose a step that fits the time you have. A useful five-minute start is still progress.",
    "I've lost motivation": "Don't wait for motivation. Try a tiny action and decide how you feel after five minutes.",
    "I'm worried I won't do it well": "Give yourself permission to make a rough first attempt. The first session is for progress, not perfection.",
    "I got distracted by other things": "Remove one distraction, open the exact thing you need, and stay with it for just one short session.",
    "Something else / I'm not sure": "You don't need to explain the reason perfectly. Start by reconnecting with where you left off.",
}

st.set_page_config(page_title="RESTART AI", page_icon="↗", layout="wide", initial_sidebar_state="collapsed")

st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#294536; --muted:#627468; --sage:#e5eedd; --green:#789477; --deep:#354b3c; --cream:#f5f5e9; --paper:#fffefa; --line:#dfe8d9; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
[data-testid="stAppViewContainer"] { background: radial-gradient(ellipse at 10% 0%, #e4efdf 0, transparent 34%), radial-gradient(ellipse at 92% 18%, #f0eddb 0, transparent 28%), linear-gradient(180deg,#f5f6ec 0%,#eff3e9 100%); }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1120px; padding-top:2.2rem; padding-bottom:4rem; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; letter-spacing:-.035em; color:var(--ink); }
h1 { font-size:2.55rem !important; font-weight:800 !important; }
h2 { font-size:1.55rem !important; font-weight:750 !important; }
h3 { font-size:1.1rem !important; font-weight:700 !important; }
p, label, .stCaption { color:var(--muted); }
.hero { background:linear-gradient(118deg,#355b45 0%,#63866a 58%,#9bb394 100%); color:#fff; padding:2.1rem 2.2rem; border-radius:26px; box-shadow:0 16px 38px rgba(39,73,53,.14); margin: .5rem 0 1.35rem; }
.hero-kicker { color:#d8e6d8; text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:700; }
.hero h1 { color:white !important; margin:.55rem 0 .4rem; line-height:1.12; }
.hero p { color:#e4eee3; font-size:1rem; max-width:640px; margin-bottom:0; }
.eyebrow { color:#6e8876; text-transform:uppercase; letter-spacing:.14em; font-size:.7rem; font-weight:700; margin-bottom:.35rem; }
.panel { background:linear-gradient(145deg,rgba(255,255,250,.96),rgba(235,243,230,.88)); border:1px solid #dce8d8; border-radius:22px; padding:1.2rem 1.3rem; box-shadow:0 10px 28px rgba(55,83,58,.065); transition:transform .2s ease,box-shadow .2s ease; }
.panel:hover,.insight-card:hover,.step-card:hover { transform:translateY(-3px); box-shadow:0 14px 30px rgba(55,83,58,.10); }
.grove-card { background:linear-gradient(135deg,#e7efe2 0%,#f6f1df 100%); border:1px solid #d9e4d5; border-radius:24px; padding:1.1rem 1.35rem; box-shadow:0 10px 28px rgba(43,61,46,.06); }
.grove-kicker { color:#66816a; text-transform:uppercase; letter-spacing:.15em; font-size:.68rem; font-weight:800; }
.grove-title { color:#294a37; font-family:Manrope,sans-serif; font-size:1.45rem; font-weight:800; letter-spacing:-.04em; }
.grove-copy { color:#647768; font-size:.9rem; }
.grove-chip { display:inline-block; background:rgba(255,255,255,.7); border:1px solid #dce7d8; border-radius:999px; padding:.32rem .68rem; color:#45654b; font-size:.76rem; font-weight:700; margin:.2rem .2rem .2rem 0; }
.grove-track { background:#d5e1d1; height:9px; border-radius:99px; overflow:hidden; }
.grove-fill { height:9px; border-radius:99px; background:linear-gradient(90deg,#7b9d72,#426d4c); }
.grove-plot { background:linear-gradient(180deg,#edf4e8,#dce9d8); border:1px solid #d7e4d2; border-radius:18px; padding:.7rem; text-align:center; margin-top:1rem; margin-bottom:1rem; }
.companion-stage { position:relative; display:flex; justify-content:center; align-items:center; min-height:260px; overflow:hidden; border-radius:22px; background:radial-gradient(ellipse at 50% 72%,#d5e6ce 0%,#e8f0e2 48%,#f4f3e7 100%); border:1px solid #d7e4d2; }
.companion-stage img { width:min(82%,300px); height:auto; object-fit:contain; filter:drop-shadow(0 18px 17px rgba(44,76,48,.22)); animation:companion-bob 3.8s ease-in-out infinite, companion-glow 5s ease-in-out infinite; transform-origin:50% 82%; }
.companion-stage img.moss-wave { animation:companion-wave 1.1s ease-in-out 2, companion-glow 5s ease-in-out infinite; }
@keyframes companion-wave { 0%,100%{transform:rotate(0) translateY(0)} 25%{transform:rotate(-8deg) translateY(-5px)} 55%{transform:rotate(8deg) translateY(-8px)} 80%{transform:rotate(-4deg) translateY(-3px)} }
.companion-stage:before,.companion-stage:after { content:'✦'; position:absolute; color:#a6bd82; font-size:1.15rem; animation:twinkle 2.8s ease-in-out infinite; }
.companion-stage:before { left:17%; top:24%; } .companion-stage:after { right:17%; top:37%; animation-delay:1.1s; }
.companion-speech { color:#56715a; font-size:.83rem; text-align:center; padding:.55rem .8rem; }
.grove-deco { display:inline-block; margin:.15rem .25rem; padding:.4rem .62rem; background:#f8fbf4; border:1px solid #dce8d8; border-radius:14px; animation:deco-pop .5s ease both; }
@keyframes companion-bob { 0%,100%{transform:translateY(0) rotate(-1deg)} 50%{transform:translateY(-9px) rotate(1deg)} }
@keyframes companion-glow { 0%,100%{filter:drop-shadow(0 14px 13px rgba(44,76,48,.14))} 50%{filter:drop-shadow(0 17px 18px rgba(91,133,78,.25))} }
@keyframes twinkle { 0%,100%{opacity:.25;transform:scale(.7) rotate(0)} 50%{opacity:1;transform:scale(1.25) rotate(35deg)} }
@keyframes deco-pop { from{opacity:0;transform:translateY(5px) scale(.92)} to{opacity:1;transform:translateY(0) scale(1)} }
.insight-card { background:#fffefa; border:1px solid #e6e9df; border-radius:17px; padding:1rem; min-height:145px; }
.insight-kicker { color:#789078; font-size:.7rem; text-transform:uppercase; letter-spacing:.12em; font-weight:800; }
.insight-title { color:#304b39; font-family:Manrope,sans-serif; font-weight:750; margin:.35rem 0; }
.insight-copy { color:#5f6e64; font-size:.86rem; line-height:1.5; }
.soft-note { background:#edf3eb; border:1px solid #dce8dc; border-radius:15px; padding:1rem 1.1rem; color:#405b49; }
.step-card { background:#fffefa; border:1px solid #e6e9df; border-radius:17px; padding:1rem; min-height:120px; }
.step-number { display:inline-flex; align-items:center; justify-content:center; width:28px; height:28px; border-radius:50%; background:#e6efe5; color:#355b49; font-weight:700; margin-bottom:.65rem; }
.step-title { color:#2e4738; font-weight:700; margin-bottom:.25rem; }
.step-copy { color:#5f6e64; font-size:.88rem; line-height:1.45; }
.task-title { color:#2c4436; font-family:'Manrope',sans-serif; font-weight:750; font-size:1.04rem; }
.pill { display:inline-block; padding:.25rem .65rem; background:#edf2e9; color:#4c6b53; border-radius:99px; font-size:.72rem; font-weight:700; }
div.stButton > button { border-radius:999px; border:1px solid #d6e3d2; font-weight:700; min-height:2.7rem; background:linear-gradient(180deg,#fbfdf8,#edf4e9); color:#355541; transition:all .18s ease; }
div.stButton > button:hover { border-color:#9fba9b; color:#294b37; transform:translateY(-1px); box-shadow:0 6px 15px rgba(55,83,58,.10); }
div.stButton > button[kind="primary"] { background:#355b49; border-color:#355b49; color:white; }
div.stButton > button[kind="primary"]:hover { background:#244735; border-color:#244735; }
.stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"], .stNumberInput input { border-radius:12px !important; }
[data-testid="stMetric"] { background:#fffefa; border:1px solid var(--line); padding:1rem 1.1rem; border-radius:17px; }
[data-testid="stMetricLabel"] { color:#5f6e64; }
[data-testid="stMetricValue"] { color:#355b49; font-family:'Manrope',sans-serif; }
hr { border-color:#e5e9df; }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:14px; background:#fffefa; }
footer {visibility:hidden;}
@media(max-width:700px){ .block-container{padding:1rem 1rem 3rem;} .hero{padding:1.5rem;border-radius:20px;} h1{font-size:2rem !important;} }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return recommender.load_model(MODEL_PATH)


def local_now():
    try:
        return datetime.now(ZoneInfo(st.context.timezone)).replace(tzinfo=None)
    except Exception:
        return datetime.now()


@st.cache_data
def encode_asset(path, mtime):
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def safe_text(value):
    return str(value).replace("<", "&lt;").replace(">", "&gt;")


def blocker_action(blocker, default_action):
    guidance = BLOCKER_GUIDANCE.get(blocker)
    return f"{guidance} Your first task step: {default_action}" if guidance else default_action


def status_label(status):
    return {"pending": "Waiting for a restart", "resumed": "Picked back up", "completed": "Completed", "postponed": "Postponed again"}.get(status, status.title())


if not MODEL_PATH.exists():
    st.error("The trained model was not found. Run `python train.py` from the project folder first.")
    st.stop()

bundle = get_model()
now = local_now()
tasks = storage.list_tasks(DB_PATH)
active_tasks = [t for t in tasks if t["status"] != "completed"]
completed_count = sum(t["status"] == "completed" for t in tasks)
resumed_count = sum(t["status"] == "resumed" for t in tasks)

# ── RESTART BOTANICAL DASHBOARD ──────────────────────────────

project_items = plan_storage.list_projects(DB_PATH, include_archived=True)
active_projects = [p for p in project_items if p["status"] == "active"]
completed_projects = [p for p in project_items if p["status"] == "completed"]

st.markdown("""

<style>
/* ── BOTANICAL DASHBOARD THEME ── */


.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background-color: #e9eee3 !important;
}

[data-testid="stMain"] {
    background-image:
        radial-gradient(ellipse at 12% 8%, rgba(193,211,181,.55), transparent 38%),
        radial-gradient(ellipse at 88% 20%, rgba(218,224,199,.65), transparent 40%),
        linear-gradient(135deg, #e9eee3, #f3f0e5 55%, #e3ebdf) !important;
    background-attachment: fixed !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

}

.block-container {
    max-width: 1400px;
    padding: 2.5rem 3rem 4rem;
}

/* Main welcome section */


.hero {
    background: linear-gradient(
        120deg,
        #829b7d 0%,
        #9aaf8d 50%,
        #b5c5a3 100%
    ) !important;
    border: 1px solid #82977a !important;
    border-radius: 26px;
    padding: 42px 46px;
    margin-bottom: 28px;
    box-shadow: 0 12px 30px rgba(43,65,45,.16);
}

.hero h1 {
    color: #233d2c !important;
}

.hero p {
    color: #354f3b !important;
}

.hero-kicker {
    color: #344e38 !important;
}


.hero h1 {
    color: #294b37 !important;
}

.hero p {
    color: #617761 !important;
}

}

.hero-kicker {
    color: #71866d;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero h1 {
    color: #304b38;
    font-size: 42px;
    font-weight: 650;
    margin: 12px 0;
}

.hero p {
    color: #71806e;
    font-size: 16px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #fffef9;
    border: 1px solid #e8e8dc;
    border-radius: 20px;
    padding: 22px;
    box-shadow: 0 5px 18px rgba(52,75,59,.045);
}

[data-testid="stMetricLabel"] {
    color: #778574;
    font-size: 13px;
}

[data-testid="stMetricValue"] {
    color: #34543d;
    font-weight: 650;
}

/* Content cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,254,249,.9);
    border: 1px solid #e7e8dc;
    border-radius: 20px;
    box-shadow: 0 5px 18px rgba(52,75,59,.045);
    padding: 8px;
}

/* Headings */
h1, h2, h3 {
    color: #304b38 !important;
    letter-spacing: -0.5px;
}

h2 {
    font-size: 25px !important;
    font-weight: 650 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    border-bottom: 1px solid #dfe4d8;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 12px 12px 0 0;
    color: #71806e;
    padding: 13px 20px;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #35583e !important;
    border-bottom: 3px solid #789477 !important;
}

/* Progress bars */
.stProgress > div > div > div > div {
    background: #829b7d;
}

.stProgress > div > div {
    background: #e6eadd;
    border-radius: 20px;
}

/* Buttons */
.stButton > button {
    background: #526f56;
    color: white;
    border: none;
    border-radius: 12px;
    padding: 9px 19px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #3f5c45;
    color: white;
    border: none;
}

/* Inputs */
.stTextInput input,
.stTextArea textarea,
.stSelectbox [data-baseweb="select"] {
    background: #fffef9;
    border-radius: 12px;
    border-color: #dfe4d8;
}

/* Captions and separators */
.stCaption, [data-testid="stCaptionContainer"] {
    color: #879182;
}

hr {
    border-color: #e3e6dc;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="hero-kicker">🌿 YOUR LITTLE CORNER OF PROGRESS</div>
  <h1>Welcome back.</h1>
  <p>Small steps still count. Let's keep growing.</p>
</div>
""", unsafe_allow_html=True)

# Real project progress, calculated from linked tasks
def project_progress(project):
    linked = [
        t for t in tasks
        if t.get("project_id") == project["id"]
    ]
    if project["status"] == "completed":
        return 1.0, len(linked), len(linked)
    if not linked:
        return 0.0, 0, 0

    done = sum(t["status"] == "completed" for t in linked)
    return done / len(linked), done, len(linked)


total_project_count = len(project_items)
total_completed_tasks = completed_count
total_tasks_count = len(tasks)
overall_progress = (
    total_completed_tasks / total_tasks_count
    if total_tasks_count else 0
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("🌱 Active projects", len(active_projects))
m2.metric("🌼 Completed projects", len(completed_projects))
m3.metric("✓ Tasks completed", completed_count)
m4.metric("✨ Overall task progress", f"{overall_progress:.0%}")

st.write("")

# ONGOING PROJECTS
st.markdown("## 🌿 Your growing projects")

if active_projects:
    project_columns = st.columns(2)

    for index, project in enumerate(active_projects):
        progress, done, total = project_progress(project)

        with project_columns[index % 2]:
            with st.container(border=True):
                st.markdown(f"### 🌱 {safe_text(project['title'])}")
                st.caption(
                    f"{project.get('kind', 'Personal project')} · "
                    f"{project.get('stage', 'In progress')}"
                )

                st.progress(progress)
                st.markdown(
                    f"**{progress:.0%} complete** · "
                    f"{done} of {total} linked tasks finished"
                )

                linked_tasks = [
                    t for t in tasks
                    if t.get("project_id") == project["id"]
                    and t["status"] != "completed"
                ]

                if linked_tasks:
                    st.caption(
                        "Next task: " + safe_text(linked_tasks[0]["title"])
                    )
                else:
                    st.caption("Add tasks to this project to track its progress.")

                if project.get("target_date"):
                    st.caption(f"🎯 Target: {project['target_date']}")
else:
    st.info("Your garden is waiting. Plant your first project in Projects & Goals.")

# COMPLETED PROJECTS
st.markdown("## 🌸 Completed projects")

if completed_projects:
    with st.container(border=True):
        for project in completed_projects:
            st.markdown(
                f"🌿 **{safe_text(project['title'])}** "
                f"<span style='color:#64876a'>✓ Completed</span>",
                unsafe_allow_html=True
            )
else:
    st.caption("Your completed projects will bloom here.")

st.write("")
st.markdown("## 🧠 Ready for a restart?")
st.caption(
    "RESTART Intelligence can help you understand what's getting in your way "
    "and find a manageable next step."
)

st.info("Visit the Restart tab to build your next restart path.")


tab_restart, tab_projects, tab_grove, tab_patterns = st.tabs(["🌱 Restart", "🌿 Projects & goals", "🍄 My grove", "✨ Patterns"])

with tab_projects:
    st.markdown('<div class="eyebrow">The bigger picture · no giant forms</div>', unsafe_allow_html=True)
    st.subheader("What would you like to grow?")
    st.caption("A name and a couple of taps are enough. You can add details whenever you feel like it.")

    with st.container(border=True):
        st.markdown("**🌱 Plant a new project**")
        with st.form("new_project", clear_on_submit=True, border=False):
            project_title = st.text_input("Give it a name", placeholder="e.g. Learn Python, build my portfolio…", max_chars=160)
            p1, p2 = st.columns(2)
            project_kind = p1.selectbox("What kind of thing?", [
                "Learning", "Career / work", "Personal project", "Personal goal",
                "Health / fitness", "Creative", "Something else"])
            project_stage = p2.selectbox("Where are you with it?", [
                "Not started", "Started, then paused", "Making progress", "Nearly there"])
            p3, p4 = st.columns(2)
            project_timeframe = p3.selectbox("Timeframe", ["No deadline", "This week", "This month", "Longer term"])
            with st.expander("Add a little context (optional)"):
                project_description = st.text_area(
                    "Anything Moss should know?",
                    placeholder="A sentence, a few words, or leave this blank.",
                    height=85)
                project_target = st.text_input("Target date (optional)", placeholder="YYYY-MM-DD")
            project_submit = st.form_submit_button("Plant this project  ✿", type="primary", use_container_width=True)
    if project_submit:
        if not project_title.strip():
            st.warning("Give it a name first — even two words will do.")
        else:
            target_value = project_target.strip() or None
            valid_target = True
            if target_value:
                try:
                    date.fromisoformat(target_value)
                except ValueError:
                    valid_target = False
                    st.error("Enter the target date as YYYY-MM-DD, or leave it blank.")
            if valid_target:
                plan_storage.create_project(
                    DB_PATH, project_title, project_description, target_value,
                    kind=project_kind, stage=project_stage, timeframe=project_timeframe)
                st.session_state["moss_message"] = "A new little project has been planted. We can grow it one small step at a time!"
                st.success("Your project has been planted.")
                st.rerun()

    project_items = plan_storage.list_projects(DB_PATH, include_archived=True)
    active_projects = [p for p in project_items if p["status"] == "active"]
    completed_projects = [p for p in project_items if p["status"] == "completed"]
    pc1, pc2 = st.columns(2)
    pc1.metric("Growing right now", len(active_projects))
    pc2.metric("Completed projects", len(completed_projects))
    if not project_items:
        st.markdown('<div class="grove-card"><div class="grove-title">Your garden is waiting 🌱</div><p class="grove-copy">Plant one project above. It can be tiny, unfinished, or still a little unclear.</p></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="eyebrow" style="margin-top:1rem">Your growing things</div>', unsafe_allow_html=True)
        for project in project_items:
            with st.container(border=True):
                title_col, status_col = st.columns([4, 1])
                title_col.markdown(f"### {safe_text(project['title'])}")
                status_col.markdown(
                    f"<span class='pill'>{'Bloomed' if project['status']=='completed' else 'Growing'}</span>",
                    unsafe_allow_html=True)
                meta = " · ".join(filter(None, [
                    project.get("kind", "Personal goal"),
                    project.get("stage", "Not started"),
                    project.get("timeframe", "No deadline")]))
                st.caption(meta)
                if project.get("description"):
                    st.write(project["description"])
                if project.get("target_date"):
                    st.caption(f"Target date: {project['target_date']}")
                quick_cols = st.columns(3)
                quick_notes = [
                    ("🌱 A little progress", "I made a little progress."),
                    ("🪴 Feeling stuck", "I'm feeling stuck and may need a smaller next step."),
                    ("✨ Ready to continue", "I'm ready to take the next step.")
                ]
                for col, (label, note) in zip(quick_cols, quick_notes):
                    if col.button(label, key=f"quick_{project['id']}_{label}", use_container_width=True):
                        plan_storage.add_project_update(DB_PATH, project["id"], note)
                        st.session_state["moss_message"] = "That counts. Every small return helps your garden grow."
                        st.rerun()
                with st.expander("Notes & project settings"):
                    update_text = st.text_area(
                        "Add a note (optional)",
                        key=f"project_note_{project['id']}",
                        placeholder="A few words are enough — what changed or what might help?")
                    c1, c2 = st.columns(2)
                    if c1.button("Save note", key=f"project_save_{project['id']}", disabled=not update_text.strip()):
                        plan_storage.add_project_update(DB_PATH, project["id"], update_text)
                        st.rerun()
                    next_status = "completed" if project["status"] == "active" else "active"
                    if c2.button("Mark " + ("bloomed" if next_status == "completed" else "growing"),
                                 key=f"project_status_{project['id']}"):
                        plan_storage.set_project_status(DB_PATH, project["id"], next_status)
                        st.rerun()
                    history = plan_storage.project_updates(DB_PATH, project["id"])
                    if history:
                        st.markdown("**Recent moments**")
                        for entry in history[:5]:
                            st.markdown(f"- {safe_text(entry['note'])}")
                            st.caption(entry["created"][:16].replace("T", " · "))


with tab_grove:
    # RESTART GROVE — companion growth is based on meaningful comeback actions,
    # never on streaks, daily logins, or punishments for taking a break.
    grove = storage.get_grove(DB_PATH)
    levels = [
        (0, 20, "A tiny beginning", "Your little forest friend is just settling in."),
        (20, 60, "Sprout friend", "Your first comebacks have helped a little sprout appear."),
        (60, 120, "Grove companion", "Your companion is growing stronger with every return."),
        (120, 200, "Forest guardian", "Your little world is beginning to bloom."),
        (200, 200, "Grove spirit", "A flourishing companion, built one comeback at a time."),
    ]
    level_index = next((i for i, (low, high, _, _) in enumerate(levels) if low <= grove["points"] < high or i == len(levels)-1), 0)
    level_low, level_high, level_name, level_copy = levels[level_index]
    next_level = levels[min(level_index + 1, len(levels)-1)]
    progress = 1.0 if level_index == len(levels)-1 else min(1.0, (grove["points"] - level_low) / max(1, level_high - level_low))

    st.markdown('<div class="eyebrow">A little world of your own</div>', unsafe_allow_html=True)
    grove_left, grove_right = st.columns([1, 1.55], gap="large", vertical_alignment="center")
    with grove_left:
        st.markdown("<div class='grove-plot' style='margin:0 0 .5rem;text-align:center'><span style='font-size:.75rem;color:#66806a;font-weight:700;letter-spacing:.1em'>YOUR COMPANION</span></div>", unsafe_allow_html=True)
        companion_asset = COMPANION_IMAGE if COMPANION_IMAGE.exists() else (COMPANION_GIF if COMPANION_GIF.exists() else None)
        if companion_asset and companion_asset.exists():
            image_data = encode_asset(str(companion_asset), companion_asset.stat().st_mtime)
            image_mime = "image/gif" if companion_asset.suffix.lower() == ".gif" else "image/png"
            wave_class = "moss-wave" if st.session_state.get("moss_wave", False) else ""
            st.markdown(f"<div class='companion-stage'><img class='{wave_class}' src='data:{image_mime};base64,{image_data}' alt='Moss, your 3D forest companion'></div>", unsafe_allow_html=True)
            st.session_state["moss_wave"] = False
        mood_copy = st.session_state.get("moss_message", "I'm glad you're here. We can take one tiny step together.")
        st.markdown(f"<div class='companion-speech'>“{safe_text(mood_copy)}”</div>", unsafe_allow_html=True)
        if st.button("Wave hello to Moss ✨", use_container_width=True):
            st.session_state["moss_message"] = "A little wave back! No rush — what would feel manageable today?"
            st.session_state["moss_wave"] = True
            st.rerun()
        st.markdown(f"<div style='text-align:center;color:#66806a;font-size:.82rem;font-weight:700'>{level_name}</div>", unsafe_allow_html=True)
    with grove_right:
        grove_html = f"""<div class='grove-card'>
          <div class='grove-kicker'>RESTART GROVE · YOUR COMPANION</div>
          <div class='grove-title'>Meet {safe_text(grove['name'])}, your little forest friend</div>
          <p class='grove-copy'>{level_copy} No streaks to maintain and nothing to lose when life gets busy.</p>
          <span class='grove-chip'>{level_name}</span>
          <span class='grove-chip'>{grove['points']} growth points</span>
          <div style='height:1rem'></div>
          <div style='display:flex;justify-content:space-between;color:#607666;font-size:.78rem;font-weight:700;margin-bottom:.35rem'><span>Next growth stage</span><span>{'Fully grown' if level_index == len(levels)-1 else str(next_level[0]) + ' points'}</span></div>
          <div class='grove-track'><div class='grove-fill' style='width:{progress*100:.1f}%'></div></div>
          <div style='margin-top:.85rem;color:#58705c;font-size:.82rem'>🌱 {len(tasks)} task seed(s) planted &nbsp; · &nbsp; 🌼 {completed_count} finished bloom(s) &nbsp; · &nbsp; ✨ {grove['moments']} comeback moments</div>
        </div>"""
        st.markdown(grove_html, unsafe_allow_html=True)
        with st.expander("Give your companion a name"):
            with st.form("companion_name_form"):
                companion_name = st.text_input("Companion name", value=grove["name"], max_chars=24)
                rename = st.form_submit_button("Save name")
            if rename:
                storage.set_companion_name(DB_PATH, companion_name)
                st.rerun()
        st.caption("Your companion grows when you take a restart step (+12) or complete a task (+20). Taking a break never removes growth.")

    garden_visuals = ["🌱 Moss bed"]
    if grove["points"] >= 20: garden_visuals += ["🍄 Mushroom nook"]
    if grove["points"] >= 60: garden_visuals += ["🌼 Flower patch"]
    if grove["points"] >= 120: garden_visuals += ["💧 Tiny pond"]
    if grove["points"] >= 200: garden_visuals += ["✨ Fireflies"]
    garden_html = "".join(f"<span class='grove-deco'>{safe_text(item)}</span>" for item in garden_visuals)
    st.markdown(f"<div class='grove-plot'>{garden_html}<br><span style='color:#66806a;font-size:.78rem'>Your garden changes as you make comebacks. Breaks never take anything away.</span></div>", unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="eyebrow">A little reflection</div>', unsafe_allow_html=True)
    st.subheader("Your comeback moments")
    returned = [t for t in tasks if t["status"] in ("resumed", "completed")]
    if returned:
        for item in returned[:5]:
            st.markdown(f'<div class="panel" style="padding:.8rem 1rem;margin-bottom:.55rem"><span class="pill">{status_label(item["status"])}</span> <span class="task-title">{safe_text(item["title"])}</span><div style="font-size:.82rem;color:#5f6e64;margin-top:.25rem">{safe_text(item["category"])} · You made it back to this task.</div></div>', unsafe_allow_html=True)
    else:
        st.caption("Your first comeback moment will appear here. No streaks, no pressure — just evidence that you can return.")


with tab_patterns:
    st.divider()
    st.markdown('<div class="eyebrow">Understand your rhythm</div>', unsafe_allow_html=True)
    st.subheader("Your habit patterns")
    insights = storage.habit_insights(DB_PATH)
    sessions = insights["sessions"]
    if sessions:
        total_sessions = len(sessions)
        total_minutes = sum(int(x["minutes"]) for x in sessions)
        categories_seen = Counter(x["category"] for x in sessions)
        time_buckets = Counter()
        for item in sessions:
            try:
                hour = datetime.fromisoformat(item["created"]).hour
                time_buckets["Morning" if 5 <= hour < 12 else "Afternoon" if 12 <= hour < 17 else "Evening" if 17 <= hour < 21 else "Night"] += 1
            except (TypeError, ValueError):
                pass
        best_time = time_buckets.most_common(1)[0][0] if time_buckets else "Not enough data"
        h1, h2, h3 = st.columns(3)
        h1.metric("Restart sessions logged", total_sessions)
        h2.metric("Time spent restarting", f"{total_minutes} min")
        h3.metric("Most common session time", best_time)
        if categories_seen:
            st.caption("Areas you've returned to: " + " · ".join(f"{k} ({v})" for k, v in categories_seen.most_common(4)))
        st.caption("These are descriptive patterns from sessions you chose to log, not psychological assessments or proof of your ideal working hours.")
    else:
        st.markdown('<div class="panel"><b>Your pattern story starts with your first restart session.</b><br><span style="color:#5f6e64">When you record a small session, RESTART will begin showing the times and task areas you tend to return to.</span></div>', unsafe_allow_html=True)

    st.markdown('<div class="eyebrow" style="margin-top:1.2rem">A small idea to take with you</div>', unsafe_allow_html=True)
    st.subheader("Tiny anti-procrastination reminders")
    reminders = [
        ("Make the first step visible", "Don't write 'work on project'. Write 'open the document and add three bullet points'. A visible action is easier to begin."),
        ("Lower the starting bar", "Choose a first step so small it feels almost too easy. You can decide whether to continue after five minutes."),
        ("Separate drafting from judging", "If perfectionism is slowing you down, make a rough first version. Editing can happen in a different session."),
        ("Leave yourself a restart note", "Before stopping, write one sentence about the next action. Future-you won't have to figure out where to begin."),
        ("Plan for the interruption", "Instead of aiming for a perfect uninterrupted hour, choose a short block that fits the time and energy you actually have."),
        ("A pause is not a reset to zero", "You don't lose the progress you made just because you needed a break. Pick up from the next manageable step."),
    ]
    rem_cols = st.columns(3)
    for idx, (heading, body) in enumerate(reminders):
        rem_cols[idx % 3].markdown(f"<div class='insight-card'><div class='insight-kicker'>A gentle reminder</div><div class='insight-title'>{heading}</div><div class='insight-copy'>{body}</div></div>", unsafe_allow_html=True)


st.caption("RESTART AI is a prototype. Its ML model estimates suitable task time contexts; task-duration estimates are user-entered or based on a median of at least three user-reported completed tasks in the same category. Personal task history stays local and is not used to train the public-dataset model.")


# Built last because it may call st.stop() when there are no tasks yet.
with tab_restart:
    left, right = st.columns([1.08, .92], gap="large")
    with left:
        st.markdown('<div class="eyebrow">Start here</div>', unsafe_allow_html=True)
        st.subheader("What's been sitting on your mind?")
        st.caption("No pressure to explain everything. Just tell us what you want to return to.")
        available_projects = plan_storage.list_projects(DB_PATH)
        project_choices = {None: "Personal task (not linked to a project)"}
        project_choices.update({item["id"]: item["title"] for item in available_projects})
        with st.form("new_task", clear_on_submit=True, border=False):
            title = st.text_input("Task", placeholder="e.g. Finish the first draft of my assignment", max_chars=200)
            c1, c2 = st.columns(2)
            category = c1.selectbox("Area of life", CATEGORIES)
            project_id = st.selectbox("Add to a project (optional)", list(project_choices),
                                      format_func=lambda value: project_choices[value])
            days = c2.number_input("How long has it been waiting? (days)", min_value=0, max_value=3650, value=3)
            blocker = st.selectbox("What's making it hard to restart?", BLOCKERS)
            c3, c4 = st.columns(2)
            minutes = c3.selectbox("Time you have right now", [5, 10, 15, 20, 30, 45, 60], index=4, format_func=lambda x: f"{x} minutes")
            energy = c4.select_slider("Your energy right now", options=["Low", "Okay", "Good"], value="Okay")
            estimate_total = st.number_input("How long do you think the whole task may take? (minutes)", min_value=5, max_value=10000, value=60, step=5, help="A rough estimate is enough. You can update it later.")
            with st.expander("Add details for a more useful plan"):
                instructions = st.text_area("Instructions and requirements", placeholder="Paste the brief, required sections, rules or specific instructions.")
                done_looks_like = st.text_area("What will count as finished?", placeholder="Describe the result you need.")
                already_done = st.text_area("What have you completed so far?", placeholder="Notes, research, files, decisions or steps already done.")
                constraints = st.text_area("Constraints and dependencies", placeholder="Deadlines, tools, budget, people you need, or things you cannot change.")
                detail = st.selectbox("Plan detail", ["Quick", "Balanced", "Detailed"], index=1)
            submitted = st.form_submit_button("Build my restart path  ↗", type="primary", use_container_width=True)
        if submitted:
            if not title.strip():
                st.warning("Add a task first — even a rough description is fine.")
            else:
                task_id = storage.add_task(DB_PATH, title, category, now.date() - timedelta(days=int(days)), minutes, blocker=blocker, energy=energy, estimate_minutes=estimate_total, project_id=project_id)
                generated_plan = task_planner.build_plan(
                    title=title, category=category, instructions=instructions,
                    done_looks_like=done_looks_like, already_done=already_done,
                    constraints=constraints, blocker=blocker, total_minutes=estimate_total,
                    available_minutes=minutes, detail=detail)
                plan_storage.save_plan(DB_PATH, task_id, generated_plan)
                st.session_state["selected_task"] = task_id
                st.session_state[f"path_{task_id}"] = 0
                st.success("Your restart path is ready. One small step at a time.")
                st.rerun()

    with right:
        st.markdown('<div class="eyebrow">A different kind of progress</div>', unsafe_allow_html=True)
        st.subheader("Progress without the pressure")
        st.markdown("""
        <div class="panel">
          <div style="font-size:1.8rem;margin-bottom:.5rem">🌱</div>
          <div style="font-family:Manrope;font-weight:750;font-size:1.05rem;color:#2e4738">A restart is progress, too.</div>
          <p style="margin:.45rem 0 0">No streaks to protect. No perfect schedule to maintain. Just a practical next step whenever you're ready.</p>
        </div>
        <br>
        <div class="soft-note"><b>How RESTART works</b><br><span style="font-size:.9rem">1. Reconnect with the task.<br>2. Choose a tiny first action.<br>3. Give it five minutes.<br>4. Decide what comes next.</span></div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="eyebrow">Your task recovery space</div>', unsafe_allow_html=True)
    st.subheader("Choose what you'd like to pick back up")

    if not tasks:
        st.markdown('<div class="panel"><b>Your space is clear for now.</b><br><span style="color:#5f6e64">When something gets left unfinished, add it here. This is a place to return, not another list to keep up with.</span></div>', unsafe_allow_html=True)
        st.stop()

    by_id = {t["id"]: t for t in tasks}
    if st.session_state.get("selected_task") not in by_id:
        st.session_state["selected_task"] = next((t["id"] for t in tasks if t["status"] != "completed"), tasks[0]["id"])

    select_options = list(by_id)
    selected_id = st.selectbox("Your tasks", select_options, key="selected_task", format_func=lambda i: f"{by_id[i]['title']}  ·  {status_label(by_id[i]['status'])}")
    task = by_id[selected_id]
    saved_plan = plan_storage.get_plan(DB_PATH, selected_id)
    if saved_plan:
        st.markdown('<div class="eyebrow">Your working plan</div>', unsafe_allow_html=True)
        st.subheader("A plan you can pick up again")
        st.caption(saved_plan.get("note", "A practical starting point based on the details you provided."))
        if saved_plan.get("done_looks_like"):
            st.markdown(f"**Finished looks like:** {safe_text(saved_plan['done_looks_like'])}")
        if saved_plan.get("already_done"):
            st.markdown(f"**Already done:** {safe_text(saved_plan['already_done'])}")
        if saved_plan.get("constraints"):
            st.caption("Constraints: " + safe_text(saved_plan["constraints"]))
        strategy = saved_plan.get("strategy", {})
        st.markdown(f"**Restart approach: {safe_text(strategy.get('name', 'Start small'))}**")
        st.write(strategy.get("why", ""))
        st.info(saved_plan.get("first_action", "Choose one small next action."))
        with st.expander("Instructions and requirements", expanded=bool(saved_plan.get("instructions"))):
            if saved_plan.get("instructions"):
                for requirement in saved_plan["instructions"]:
                    st.markdown(f"- {safe_text(requirement)}")
            else:
                st.caption("No specific instructions were added.")
        st.markdown("**Your steps**")
        edited_steps = []
        for idx, step in enumerate(saved_plan.get("steps", [])):
            with st.container(border=True):
                row_a, row_b = st.columns([0.08, 0.92])
                done = row_a.checkbox("Done", value=bool(step.get("done", False)), key=f"step_done_{selected_id}_{idx}")
                title_edit = row_b.text_input("Step", value=step.get("title", ""), key=f"step_title_{selected_id}_{idx}", label_visibility="collapsed")
                action_edit = st.text_area("Details", value=step.get("action", ""), key=f"step_action_{selected_id}_{idx}", height=75)
                time_edit = st.number_input("Minutes", min_value=1, max_value=10000, value=int(step.get("minutes", 10)), key=f"step_time_{selected_id}_{idx}")
                edited_steps.append({"number": idx+1, "title": title_edit, "action": action_edit,
                                     "minutes": int(time_edit), "done": done})
        pc1, pc2 = st.columns(2)
        if pc1.button("Save plan changes", type="primary", key=f"save_plan_{selected_id}"):
            saved_plan["steps"] = edited_steps
            plan_storage.save_plan(DB_PATH, selected_id, saved_plan)
            st.success("Your plan has been saved.")
            st.rerun()
        if pc2.button("Add a step", key=f"add_step_{selected_id}"):
            saved_plan["steps"] = edited_steps
            saved_plan["steps"].append({"number": len(saved_plan["steps"])+1, "title": "New step",
                                        "action": "Describe the next action.", "minutes": 10, "done": False})
            plan_storage.save_plan(DB_PATH, selected_id, saved_plan)
            st.rerun()
        if len(saved_plan.get("steps", [])) > 1:
            st.caption("To reorder, save your edits first, then choose a step and its new position.")
            order_a, order_b, order_c = st.columns([1, 1, 1])
            move_from = order_a.selectbox("Move step", range(len(saved_plan["steps"])),
                format_func=lambda value: f"{value + 1}. {saved_plan['steps'][value]['title']}",
                key=f"move_from_{selected_id}")
            move_to = order_b.selectbox("New position", range(1, len(saved_plan["steps"]) + 1),
                key=f"move_to_{selected_id}")
            if order_c.button("Reorder", key=f"reorder_{selected_id}", use_container_width=True):
                moved = saved_plan["steps"].pop(move_from)
                saved_plan["steps"].insert(move_to - 1, moved)
                for n, item in enumerate(saved_plan["steps"], 1):
                    item["number"] = n
                plan_storage.save_plan(DB_PATH, selected_id, saved_plan)
                st.rerun()
        finished_steps = sum(bool(step.get("done")) for step in saved_plan.get("steps", []))
        st.progress(finished_steps / max(1, len(saved_plan.get("steps", []))),
                    text=f"{finished_steps} of {len(saved_plan.get('steps', []))} steps complete")
        st.caption("Edits are saved to your local project database. These steps are editable planning suggestions, not generated by the ML model.")
    personal_median, duration_samples = storage.duration_baseline(DB_PATH, task["category"])
    if personal_median is not None:
        duration_estimate = personal_median
        estimate_source = f"Your median for {task['category']} tasks ({duration_samples} recorded completions)"
    else:
        duration_estimate = int(task.get("estimate_minutes") or 60)
        estimate_source = "Your own starting estimate — this becomes more personalized as you record completed-task times"

    if task["status"] == "completed":
        st.markdown("<div class='soft-note'><b>✨ You brought this one across the finish line.</b><br>You can leave it here as a reminder that progress doesn't need to be perfect.</div>", unsafe_allow_html=True)
    else:
        waited = max(0, (now.date() - date.fromisoformat(task["postponed_since"])).days)
        available = int(task["minutes"])
        
        if task.get("energy", "Okay") == "Low":
            available = min(available, 5)

        plan = recommender.recommend(
            bundle,
            task["title"],
            task["category"],
            days_postponed=max(
                waited,
                7 if task["times_postponed"] >= 2 else 0
            ),
            available_minutes=available,

now=now,

obstacle=task.get("blocker", ""),

energy=task.get("energy", "Okay"),

previous_attempts=task["times_postponed"]

                )("### 🧠 RESTART Intelligence Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Task Classification", plan["task_type"].title())
            st.metric("Detected Barrier", plan["barrier"])

        with col2:
            st.metric("Recommended Strategy", plan["strategy"])
            st.metric(
                "ML Prediction Confidence",
                f"{plan['time_prediction_confidence']:.0%}"
            )

        st.info(plan["barrier_reason"])
        st.success(plan["intervention"])

        st.markdown("### Your Intelligent Task Breakdown")

        for i, step in enumerate(plan["steps"], 1):
            st.write(f"**Step {i}.** {step}")

        st.caption(plan["intelligence_summary"])

        stage = st.session_state.get(f"path_{selected_id}", 0)
        project_label = next((p["title"] for p in plan_storage.list_projects(DB_PATH, include_archived=True) if p["id"] == task.get("project_id")), None)
        task_context = f" · Project: {safe_text(project_label)}" if project_label else ""
        st.markdown(f'<div class="panel"><div class="eyebrow">Your restart path</div><div class="task-title">{safe_text(task["title"])}</div><p style="margin:.3rem 0 0">{safe_text(task["category"])} · Waiting {waited} day(s) · {safe_text(task.get("energy", "Okay"))} energy{task_context}</p><hr><div style="font-weight:750;color:#355b49">Estimated total time: {duration_estimate} minutes</div><div style="font-size:.78rem;color:#5f6e64">{safe_text(estimate_source)}</div></div>', unsafe_allow_html=True)
        st.write("")
        stage_cols = st.columns(3)
        stages = [("01", "Reconnect", "Open the task. Find where you left off."), ("02", "Re-enter", "Do one small action for a few minutes."), ("03", "Regain momentum", "Choose whether to continue, pause or finish.")]
        for idx, (num, name, desc) in enumerate(stages):
            mark = "✓" if stage > idx else num
            stage_cols[idx].markdown(f'<div class="step-card"><div class="step-number">{mark}</div><div class="step-title">{name}</div><div class="step-copy">{desc}</div></div>', unsafe_allow_html=True)
        st.write("")
        if stage == 0:
            st.markdown("**First, reconnect with it.**")
            if st.session_state.pop(f"smaller_{selected_id}", False):
                st.info("That's okay. Start with simply opening the task or finding the file.")
            st.write("You don't need to solve the whole thing right now. Just open it and remind yourself what the next piece looks like.")
            if st.button("I've opened it — what's my tiny step?", type="primary", use_container_width=True):
                st.session_state[f"path_{selected_id}"] = 1
                st.rerun()
        elif stage == 1:
            st.markdown("**Your next small move**")
            st.markdown(f'<div class="soft-note">{safe_text(blocker_action(task.get("blocker", ""), plan["action"]))}</div>', unsafe_allow_html=True)
            st.caption(f"Suggested time context: {safe_text(plan['when'])} · Suggested session: {plan['minutes']} minutes")
            if not plan["recognised"]:
                st.caption("The task wording is outside the model's recognised vocabulary, so treat the time suggestion as a rough starting point.")
            a, b = st.columns(2)
            if a.button("I tried my small step ✓", type="primary", use_container_width=True):
                scored_key = f"scored_{selected_id}_{now.date()}"
                if not st.session_state.get(scored_key):  # no repeat points for the same task today
                    storage.log_session(DB_PATH, selected_id, task["category"], plan["minutes"], "restart")
                    st.session_state[scored_key] = True
                storage.set_status(DB_PATH, selected_id, "resumed")
                st.session_state[f"path_{selected_id}"] = 2
                st.rerun()
            if b.button("I need a smaller step", use_container_width=True):
                st.session_state[f"path_{selected_id}"] = 0
                st.session_state[f"smaller_{selected_id}"] = True
                st.rerun()
        else:
            st.markdown("**You came back to it. That's the win.**")
            st.markdown('<div class="soft-note">🌿 You do not have to keep going just because you started. Take a moment and choose what feels realistic next.</div>', unsafe_allow_html=True)
            a, b, c = st.columns(3)
            if a.button("Continue later", use_container_width=True):
                storage.set_status(DB_PATH, selected_id, "pending")
                st.session_state[f"path_{selected_id}"] = 0
                st.rerun()
            if b.button("I'm ready to continue", type="primary", use_container_width=True):
                st.session_state[f"path_{selected_id}"] = 1
                st.rerun()
            if c.button("Mark completed", use_container_width=True):
                st.session_state[f"ask_actual_{selected_id}"] = True
                st.rerun()
            if st.session_state.get(f"ask_actual_{selected_id}"):
                with st.form(f"actual_time_{selected_id}"):
                    record_actual = st.checkbox("Record how long the whole task actually took", value=False)
                    actual_total = st.number_input("Total time spent (minutes)", min_value=1, max_value=10000, value=int(task.get("estimate_minutes") or 60), step=5)
                    finish = st.form_submit_button("Confirm completion", type="primary")
                if finish:
                    storage.set_status(DB_PATH, selected_id, "completed", actual_minutes=actual_total if record_actual else None)
                    st.session_state.pop(f"ask_actual_{selected_id}", None)
                    st.rerun()

        with st.expander("What the AI considered"):
            ranked = sorted(plan["probabilities"], key=plan["probabilities"].get, reverse=True)
            st.write("The model compares the task wording with patterns in the MS-LaTTE dataset and estimates which time contexts annotators considered suitable for similar tasks.")
            st.write("Top contexts: " + ", ".join(recommender.slot_name(s) for s in ranked[:3]))
            st.caption("These are suitability estimates, not predictions that you will complete the task. The first-step and blocker guidance are transparent app rules, not model outputs.")

        x, y = st.columns([1, 1])
        if x.button("Postpone this task", use_container_width=True):
            storage.set_status(DB_PATH, selected_id, "postponed")
            st.session_state[f"path_{selected_id}"] = 0
            st.rerun()
        if y.button("Remove task", use_container_width=True):
            storage.delete_task(DB_PATH, selected_id)
            st.session_state.pop(f"path_{selected_id}", None)
            st.rerun()



