import json
import os
import time
import uuid
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="FinTech Career Agent", page_icon="💼", layout="centered")

LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
<rect width="120" height="120" rx="28" fill="#23272B"/>
<rect x="24" y="64" width="16" height="32" rx="4" fill="#7A8450"/>
<rect x="52" y="46" width="16" height="50" rx="4" fill="#E0963A"/>
<rect x="80" y="26" width="16" height="70" rx="4" fill="#C8503A"/>
</svg>"""

# Load LLM settings from Streamlit secrets (default: Groq free API)
for key, default in [("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                     ("LLM_MODEL", "openai/gpt-oss-120b")]:
    os.environ.setdefault(key, st.secrets.get(key, default))
if "LLM_API_KEY" in st.secrets:
    os.environ["LLM_API_KEY"] = st.secrets["LLM_API_KEY"]

# ---------------------------------------------------------------------------
# STYLE: two palettes (from the desktop wallpaper). The page follows the
# Light / Dark / System choice in Streamlit's Settings menu.
# ---------------------------------------------------------------------------
LIGHT = dict(
    bg="#EFEBDF", card="#F8F5EC", border="#D9D3C1", sidebar="#E4DFD0",
    text="#23272B", muted="#656A66",
    btn_bg="#23272B", btn_text="#EFEBDF", btn_hover="#3E5B4A",
    pill_bg="#23272B", pill_text="#EFEBDF",
    route_bg="#23272B", route_text="#EFEBDF", route_muted="#AEBFC9",
    olive="#7A8450", leaf="#E0963A", rust="#C8503A",
)
DARK = dict(
    bg="#1E2225", card="#2A3034", border="#3A4247", sidebar="#252A2D",
    text="#E9E5D8", muted="#A9B0AA",
    btn_bg="#8A9A5B", btn_text="#1B1F22", btn_hover="#A3B26F",
    pill_bg="#8A9A5B", pill_text="#1B1F22",
    route_bg="#1B2A49", route_text="#E9E5D8", route_muted="#AEBFC9",
    olive="#8A9A5B", leaf="#E0963A", rust="#C8503A",
)


def current_theme():
    """'dark' or 'light', following Streamlit's Light / Dark / System setting."""
    try:
        return st.context.theme.type          # Streamlit 1.46+
    except Exception:
        return st.get_option("theme.base") or "light"


C = DARK if current_theme() == "dark" else LIGHT

# Logo with the project name beside it (text colour follows the theme)
BRAND_SVG = LOGO_SVG.replace('viewBox="0 0 120 120"', 'viewBox="0 0 600 120"').replace(
    "</svg>",
    f'<text x="144" y="82" font-family="sans-serif" font-size="64" '
    f'font-weight="800" fill="{C["text"]}">ML_Project</text></svg>')
st.logo(BRAND_SVG, icon_image=BRAND_SVG, size="large")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Mukta:wght@400;600;800&family=JetBrains+Mono:wght@500&display=swap');

html, body, .stMarkdown, .stMarkdown p, .stButton button, input, textarea,
[data-testid="stChatMessage"], [data-testid="stSidebar"] p, [data-testid="stSidebar"] li {{
    font-family: 'Mukta', system-ui, sans-serif;
}}
/* Keep Streamlit's icon font, or icons show up as words like "keyboard_double_arrow_left" */
[data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {{
    font-family: "Material Symbols Rounded", "Material Icons" !important;
}}
.stApp {{ background: {C["bg"]}; }}

/* Top bar: same colour as the page, no coloured strip, no Deploy button */
[data-testid="stHeader"] {{ background: {C["bg"]}; }}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stAppDeployButton"] {{ display: none; }}
[data-testid="stToolbar"] button, [data-testid="stToolbar"] svg {{ color: {C["text"]}; }}

.block-container {{ max-width: 760px; padding-top: 5rem; padding-bottom: 6rem; }}

/* Header */
.pill {{
    display: inline-block; max-width: 100%; background: {C["pill_bg"]}; color: {C["pill_text"]};
    font-family: 'JetBrains Mono', monospace; font-size: .8rem; line-height: 1.4;
    padding: .35rem 1rem; border-radius: 999px; margin-bottom: 1.2rem;
}}
.pill b {{ color: {C["leaf"]}; }}
.hero h1 {{
    font-weight: 800; font-size: clamp(1.8rem, 5vw, 2.6rem);
    line-height: 1.15; color: {C["text"]}; margin: 0 0 .75rem; letter-spacing: -0.02em;
    overflow-wrap: anywhere;
}}
.hero p {{ color: {C["muted"]}; font-size: 1.05rem; line-height: 1.5; margin: 0 0 1.2rem; max-width: 34em; }}
.hero .stripe {{
    width: 96px; height: 8px; border-radius: 4px; margin-bottom: 1.4rem;
    background: linear-gradient(90deg, {C["olive"]} 0 50%, {C["leaf"]} 50% 75%, {C["rust"]} 75% 100%);
}}

/* Buttons: rounded, and they grow to fit long text instead of overlapping */
.stButton > button {{
    background: {C["btn_bg"]}; border: none; border-radius: 14px;
    height: auto; min-height: 2.6rem; padding: .6rem 1rem;
}}
.stButton > button p {{
    color: {C["btn_text"]}; white-space: normal; line-height: 1.35; text-align: center;
}}
.stButton > button:hover {{ background: {C["btn_hover"]}; }}

/* Chat bubbles */
[data-testid="stChatMessage"] {{
    background: {C["card"]}; border: 1px solid {C["border"]}; border-radius: 14px;
    padding: 1rem 1.1rem; margin-bottom: .75rem;
}}
[data-testid="stChatMessage"] table {{ font-size: .95rem; }}

/* Career route line (the Mumbai local-train map) */
.route {{
    background: {C["route_bg"]}; color: {C["route_text"]}; border-radius: 14px;
    padding: 1.2rem 1.3rem 1.4rem; margin: .5rem 0 1rem;
}}
.route h4 {{ margin: 0 0 1.4rem; font-weight: 600; font-size: 1rem; line-height: 1.3; color: {C["route_muted"]}; }}
.route-line {{ position: relative; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; }}
.route-line::before {{
    content: ""; position: absolute; top: 9px; left: 10px; right: calc((100% - 2rem) / 3 - 12px);
    height: 6px; background: {C["olive"]}; border-radius: 3px;
}}
.station {{ position: relative; min-width: 0; }}
.station .dot {{
    width: 24px; height: 24px; border-radius: 50%; background: {C["route_bg"]};
    border: 5px solid {C["leaf"]}; position: relative; z-index: 1; margin-bottom: .7rem;
}}
.station .when {{ color: {C["leaf"]}; font-family: 'JetBrains Mono', monospace; font-size: .85rem; }}
.station .title {{ font-weight: 600; line-height: 1.25; margin: .2rem 0 .4rem; overflow-wrap: anywhere; }}
.station .pay {{ font-size: 1.25rem; font-weight: 800; line-height: 1.2; }}
.station .pay small {{ font-size: .8rem; font-weight: 400; color: {C["route_muted"]}; }}
@media (max-width: 560px) {{
    .route-line {{ grid-template-columns: 1fr; gap: 1.1rem; padding-left: 2.2rem; }}
    .route-line::before {{ display: none; }}
    .station:not(:last-child)::after {{
        content: ""; position: absolute; left: calc(-2.2rem + 9px); top: 12px;
        width: 6px; height: calc(100% + 1.1rem); background: {C["olive"]};
    }}
    .station .dot {{ position: absolute; left: -2.2rem; top: 0; }}
}}

/* Sidebar */
[data-testid="stSidebar"] {{ background: {C["sidebar"]}; }}
[data-testid="stSidebar"] h3 {{ font-weight: 800; color: {C["text"]}; }}

/* Floating chat input */
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {{
    background: transparent !important;
}}
[data-testid="stBottomBlockContainer"] {{
    max-width: 760px;
    padding: 0 1rem .5rem !important;
}}

/* Outer wrapper: invisible */
[data-testid="stChatInput"] {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}}

/* Inner container: this is the one visible pill */
[data-testid="stChatInput"] > div {{
    background: {C["card"]} !important;
    border: 1px solid {C["border"]} !important;
    border-radius: 999px !important;
    box-shadow: 0 6px 24px rgba(0,0,0,.18);
}}
[data-testid="stChatInput"] > div:focus-within {{
    border-color: {C["olive"]} !important;
}}

/* Textarea and its wrappers: no extra boxes */
[data-testid="stChatInput"] div[data-baseweb],
[data-testid="stChatInput"] textarea {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: {C["text"]};
    font-family: 'Mukta', system-ui, sans-serif;
}}

/* Send button */
[data-testid="stChatInput"] button {{
    background: {C["btn_bg"]} !important;
    color: {C["btn_text"]} !important;
    border-radius: 50%;
}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training ML models...")
def load_agent_module():
    import agent  # trains the models once and shares them across users
    return agent


agent_mod = load_agent_module()


class WebAgent(agent_mod.CareerAgent):
    """Same agent, but records tool calls and results for the page."""
    def run_tool(self, name, args):
        result = super().run_tool(name, args)
        self.tool_log.append((name, args, result))
        return result


# ---------------------------------------------------------------------------
# Chat history storage
# By default chats live in st.session_state: private to each visitor, and
# gone when they close the tab. On your own laptop you can also keep them in
# a file by adding  SAVE_CHATS = true  to .streamlit/secrets.toml.
# NEVER turn SAVE_CHATS on for the online version: every visitor would share
# one file and could read each other's chats.
# ---------------------------------------------------------------------------
CHAT_FILE = Path("chat_history.json")
try:
    SAVE_TO_DISK = bool(st.secrets.get("SAVE_CHATS", False))
except Exception:
    SAVE_TO_DISK = False


def load_chats():
    if "chats" not in st.session_state:
        chats = {}
        if SAVE_TO_DISK:
            try:
                chats = json.loads(CHAT_FILE.read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError):
                pass
        st.session_state.chats = chats
    return st.session_state.chats


def write_chats(chats):
    st.session_state.chats = chats
    if SAVE_TO_DISK:
        CHAT_FILE.write_text(json.dumps(chats, ensure_ascii=False, indent=1), encoding="utf-8")


def save_chat():
    chats = load_chats()
    first_user = next((t for r, t, _ in st.session_state.history if r == "user"), "New chat")
    chats[st.session_state.chat_id] = {
        "title": first_user[:40],
        "updated": time.time(),
        "history": st.session_state.history,
        "messages": st.session_state.agent.messages,   # the agent's memory
    }
    write_chats(chats)


def chat_as_markdown():
    """The current conversation as a text file people can download."""
    lines = ["# FinTech Career Agent conversation", ""]
    for role, text, _ in st.session_state.get("history", []):
        lines += [f"**{'You' if role == 'user' else 'Agent'}:**", "", text, ""]
    return "\n".join(lines)


def open_chat(chat_id):
    data = load_chats()[chat_id]
    agent = WebAgent()
    agent.messages = data["messages"]
    st.session_state.agent = agent
    st.session_state.history = [tuple(h) for h in data["history"]]
    st.session_state.chat_id = chat_id


def delete_chat(chat_id):
    chats = load_chats()
    chats.pop(chat_id, None)
    write_chats(chats)
    # If the deleted chat is the one on screen, start a fresh conversation
    if st.session_state.get("chat_id") == chat_id:
        for k in ("agent", "history", "chat_id"):
            st.session_state.pop(k, None)


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def render_route(result_json):
    """Draw the career_path tool result as a local-train route."""
    try:
        data = json.loads(result_json)
        stops = data["path"]
    except (ValueError, KeyError, TypeError):
        return
    labels = {0: "Now", 3: "Year 3", 5: "Year 5"}
    stations = "".join(
        f'<div class="station"><div class="dot"></div>'
        f'<div class="when">{labels.get(s["year"], "Year " + str(s["year"]))}</div>'
        f'<div class="title">{s["title"]}</div>'
        f'<div class="pay">₹{s["package_lpa"]:.1f} <small>LPA</small></div></div>'
        for s in stops)
    st.markdown(
        f'<div class="route"><h4>Your career line, starting as {data["starting_role"]}</h4>'
        f'<div class="route-line">{stations}</div></div>', unsafe_allow_html=True)


def render_answer(text, tools):
    for name, _, result in tools:
        if name == "career_path":
            render_route(result)
    st.markdown(text)
    if tools and st.session_state.get("show_details"):
        with st.expander(f"How the agent worked it out ({len(tools)} model calls)"):
            for name, args, _ in tools:
                st.code(f"{name}({args})", language="python")


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### About this project")
    st.write("An AI agent that uses machine learning models to plan FinTech "
             "careers for B.Com and BCA students in Mumbai.")
    st.markdown("**What the agent can check**\n- Likely job role and starting package\n"
                "- Career path at 3 and 5 years\n- Which certification to get next\n"
                "- FinTech companies in Mumbai")
    st.caption("Figures are estimates from an ML model trained on simulated data.")

    st.toggle("Show technical details", key="show_details", value=False)

    if st.button("Start a new conversation", use_container_width=True):
        for k in ("agent", "history", "chat_id"):
            st.session_state.pop(k, None)
        st.rerun()

    st.markdown("### Past chats")
    chats = load_chats()
    for cid, c in sorted(chats.items(), key=lambda kv: -kv[1]["updated"]):
        col_open, col_del = st.columns([5, 1], vertical_alignment="center")
        if col_open.button(c["title"], key=f"chat_{cid}", use_container_width=True):
            open_chat(cid)
            st.rerun()
        if col_del.button("✖", key=f"del_{cid}", help="Delete this chat"):
            delete_chat(cid)
            st.rerun()
    if not chats:
        st.caption("Your conversations will appear here.")
    if not SAVE_TO_DISK:
        st.caption("Chats are private to you and are cleared when you close this tab.")

    if st.session_state.get("history"):
        st.download_button("Download this chat", data=chat_as_markdown(),
                           file_name="fintech_career_chat.md", mime="text/markdown",
                           use_container_width=True)

if not os.environ.get("LLM_API_KEY"):
    st.error("No API key found. Add LLM_API_KEY to .streamlit/secrets.toml, then restart the app.")
    st.stop()

# ---------------- Header ----------------
st.markdown("""
<div class="hero">
  <span class="pill">Mumbai <b>·</b> FinTech <b>·</b> career planner</span>
  <h1>Plan your FinTech career in Mumbai</h1>
  <p>For B.Com and BCA students. Tell the agent your degree, CGPA, certifications
  and internships, and it will map your role, package and next steps.</p>
  <div class="stripe"></div>
</div>""", unsafe_allow_html=True)

# ---------------- Chat ----------------
if "agent" not in st.session_state:
    st.session_state.agent = WebAgent()
    st.session_state.history = []  # (role, text, tool_log)
    st.session_state.chat_id = uuid.uuid4().hex

EXAMPLES = [
    "I'm B.Com, 7.5 CGPA, have NISM. What should I do?",
    "BCA, 8.2 CGPA, Python certificate, 3 month internship. Plan my career.",
    "Which certification would raise my package the most? BCA, 7.0 CGPA, none yet.",
]

prompt = st.chat_input("Describe yourself, e.g. BCA, 8.2 CGPA, Python certificate")

if not st.session_state.history and not prompt:
    st.markdown("**Try one of these**")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            prompt = ex

for role, text, tools in st.session_state.history:
    with st.chat_message(role):
        if role == "assistant":
            render_answer(text, tools)
        else:
            st.markdown(text)

if prompt:
    st.session_state.history.append(("user", prompt, []))
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        agent = st.session_state.agent
        agent.tool_log = []
        with st.spinner("Checking your profile against the models..."):
            try:
                answer = agent.chat(prompt)
            except Exception as e:
                answer = f"The language model could not be reached: {e}"
        render_answer(answer, agent.tool_log)
    st.session_state.history.append(("assistant", answer, agent.tool_log))
    save_chat()
    st.rerun()