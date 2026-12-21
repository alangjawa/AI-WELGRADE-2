"""AI-WELGRADE · Localhost edition
AI-Based Visual Welding Assessment and Rubric Scoring System

Run on your own computer:
    pip install -r requirements.txt
    streamlit run app.py
Then open http://localhost:8501

The assessment logic (image pre-processing, model, rubric scoring, feedback text and
confidence rules) is the same as the live app at https://ai-welgrade.streamlit.app/.
Only the interface, the dashboard and the learning content are new.
"""

import base64
import html
import io
import json
import os
from datetime import datetime, timedelta, timezone

# The online server runs on UTC; inspections are in Malaysia, so every time shown or saved uses
# Malaysia time (UTC+8, no daylight saving).
MYT = timezone(timedelta(hours=8), "MYT")


def now_local():
    return datetime.now(MYT)
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from streamlit_option_menu import option_menu

import verify_ui
import weld_ai

from reportlab.graphics.shapes import Drawing, Rect
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


# =========================
# Basic setup
# =========================

st.set_page_config(
    page_title="AI-WELGRADE · Command Center",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="auto",
)

APP_DIR = Path(__file__).parent
ASSETS = APP_DIR / "assets"
MODEL_PATH = APP_DIR / "mig_welding_lite_model.onnx"
CLASS_NAMES_PATH = APP_DIR / "class_names.json"
FEEDBACK_CSV = APP_DIR / "user_evaluation_cqi.csv"

IMG_SIZE = (224, 224)
APP_VERSION = "AI-WELGRADE 4.0.4"

APP_URL = "https://ai-welgrade.streamlit.app/"
FORM_URL = "https://docs.google.com/forms/d/e/1FAIpQLSeCRriu80Pyo4lReS4_EvjOwczZJBIgp83hBwS7hMqpddbN5A/viewform"

PROJECT_TYPES = [
    "Project 1 - Straight Bead / Start-Stop",
    "Project 2 - Butt Joint",
]
WELDING_PROCESSES = ["GMAW / MIG", "SMAW", "GTAW / TIG", "FCAW", "Other"]

SAMPLES = {
    "butt_good": ("Butt joint · even bead", "sample_butt_good.jpg", "Project 2 - Butt Joint"),
    "moderate": ("Butt joint · uneven bead", "sample_moderate.jpg", "Project 2 - Butt Joint"),
    "bad": ("Straight bead · defects", "sample_bad.jpg", "Project 1 - Straight Bead / Start-Stop"),
}

# HUD palette (same as the CITEC 2027 presentation)
VOID, PANEL, LINE = "#03060C", "#0A1322", "#1B2B44"
CYAN, ARC, ARC2 = "#3BE8FF", "#FF7A1A", "#FFB648"
TEXT, MUTED, DIM = "#EAF3FB", "#9AAEC6", "#62768F"
CLASS_COLOURS = {"good_weld": "#34D399", "moderate_weld": "#FBBF24", "bad_weld": "#F87171"}
NAVY = "#10233f"  # PDF report stays print-friendly


# =========================
# Look and feel
# =========================

def show_html(markup):
    """Render HTML through st.markdown without Markdown treating indented lines as code."""
    lines = [line.strip() for line in markup.splitlines()]
    st.markdown(" ".join(line for line in lines if line), unsafe_allow_html=True)


show_html(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Big+Shoulders+Display:wght@700;800;900&family=Chakra+Petch:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {{ --void:{VOID}; --panel:{PANEL}; --line:{LINE}; --cyan:{CYAN}; --arc:{ARC}; --arc2:{ARC2};
        --text:{TEXT}; --muted:{MUTED}; --dim:{DIM}; --good:#34D399; --mod:#FBBF24; --bad:#F87171; }}

.stApp {{ background:
    radial-gradient(1100px 600px at 85% -10%, rgba(59,232,255,.10), transparent 60%),
    radial-gradient(900px 500px at -10% 110%, rgba(255,122,26,.08), transparent 60%),
    linear-gradient(rgba(59,232,255,.035) 1px, transparent 1px) 0 0/44px 44px,
    linear-gradient(90deg, rgba(59,232,255,.035) 1px, transparent 1px) 0 0/44px 44px,
    var(--void); }}
.block-container {{ padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1240px; }}
html, body, .stApp, .stMarkdown, p, li, label, input, textarea {{ font-family: 'IBM Plex Sans', sans-serif; }}
h1, h2, h3 {{ font-family: 'Big Shoulders Display', sans-serif !important; letter-spacing: .02em; text-transform: uppercase; color: var(--text) !important; }}
section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #060D19, #03060C); border-right: 1px solid var(--line); }}
section[data-testid="stSidebar"] div {{ overflow: hidden !important; }}
section[data-testid="stSidebar"] div[data-testid="stSidebarContent"] {{ overflow-y: auto !important; }}  /* short screens must be able to reach the last menu item */
@media (max-height: 760px) {{ .side-title .tagline {{ display: none; }} }}

/* buttons */
button[data-testid="stBaseButton-primary"] {{ background: linear-gradient(90deg, var(--cyan), #7CF3FF) !important; color: #021018 !important;
    border: 0 !important; font-family: 'Chakra Petch', sans-serif !important; font-weight: 700 !important; letter-spacing: .06em; text-transform: uppercase;
    box-shadow: 0 0 22px rgba(59,232,255,.35); }}
button[data-testid="stBaseButton-primary"] p {{ color: #021018 !important; font-weight: 700 !important; }}
button[data-testid="stBaseButton-primary"]:hover {{ box-shadow: 0 0 34px rgba(59,232,255,.6); }}
button[data-testid="stBaseButton-secondary"] {{ font-family: 'Chakra Petch', sans-serif !important; letter-spacing: .05em; text-transform: uppercase;
    border: 1px solid #2A4466 !important; background: rgba(10,19,34,.7) !important; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background: rgba(10,19,34,.62); border-color: var(--line) !important; border-radius: 16px; backdrop-filter: blur(6px); }}
div[data-testid="stMetric"] {{ background: rgba(10,19,34,.7); border: 1px solid var(--line); border-radius: 14px; padding: 12px 16px; }}

/* shared HUD pieces */
.hud {{ font-family: 'IBM Plex Sans', sans-serif; color: var(--text); }}
.k {{ font-family: 'Chakra Petch', sans-serif; font-size: 12px; letter-spacing: .22em; text-transform: uppercase; color: var(--cyan); }}
.k.arc {{ color: var(--arc2); }}
.sec {{ display: flex; align-items: baseline; gap: 14px; margin: 4px 0 6px; }}
.secwrap {{ margin-top: 36px; }}
.hl, .tile .hl {{ color: var(--cyan) !important; font-weight: 700; font-style: normal !important; }}
.sec b {{ font-family: 'Big Shoulders Display', sans-serif; font-size: 34px; font-weight: 800; letter-spacing: .03em; text-transform: uppercase; color: var(--text); line-height: 1; }}
.sec i {{ flex: 1; height: 1px; background: linear-gradient(90deg, rgba(59,232,255,.5), transparent); font-style: normal; }}
.note {{ color: var(--muted); font-size: 14px; margin-bottom: 12px; }}
.panel {{ position: relative; background: linear-gradient(160deg, rgba(14,28,48,.85), rgba(6,12,22,.85)); border: 1px solid var(--line);
         border-radius: 16px; padding: 18px 20px; }}
.panel.hot {{ border-color: rgba(59,232,255,.45); box-shadow: 0 0 0 1px rgba(59,232,255,.08), 0 0 40px rgba(59,232,255,.08) inset; }}
.brk::before, .brk::after {{ content: ""; position: absolute; width: 16px; height: 16px; border-color: var(--cyan); border-style: solid; }}
.brk::before {{ top: -1px; left: -1px; border-width: 2px 0 0 2px; border-radius: 6px 0 0 0; }}
.brk::after {{ bottom: -1px; right: -1px; border-width: 0 2px 2px 0; border-radius: 0 0 6px 0; }}
.chip {{ display: inline-flex; align-items: center; gap: 6px; font-family: 'Chakra Petch', sans-serif; font-size: 12px; letter-spacing: .08em;
        text-transform: uppercase; padding: 4px 10px; border-radius: 30px; border: 1px solid #2A4466; color: var(--muted); background: rgba(3,6,12,.5); }}
.chip .dot {{ width: 7px; height: 7px; border-radius: 50%; background: var(--good); box-shadow: 0 0 8px var(--good); animation: blink 2s infinite; }}
.chip.warn .dot {{ background: var(--bad); box-shadow: 0 0 8px var(--bad); }}
@keyframes blink {{ 50% {{ opacity: .35; }} }}

/* hero */
.hero {{ position: relative; overflow: hidden; border-radius: 22px; border: 1px solid rgba(59,232,255,.3); padding: 40px 42px 34px; min-height: 330px;
        background-size: cover; background-position: center; display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr); gap: 28px; align-items: end; }}
.hero .t {{ font-family: 'Big Shoulders Display', sans-serif; font-weight: 900; font-size: clamp(54px, 7.4vw, 104px); line-height: .9; letter-spacing: .01em;
           color: #fff; text-shadow: 0 0 30px rgba(59,232,255,.35); margin: 10px 0 6px; }}
.hero .t span {{ color: var(--cyan); }}
.hero .s {{ font-family: 'Chakra Petch', sans-serif; font-size: clamp(16px, 1.8vw, 21px); color: var(--arc2); letter-spacing: .04em; margin-bottom: 12px; }}
.hero p {{ color: #C8D6E6; font-size: 16px; max-width: 620px; margin: 0; line-height: 1.55; }}
.hero .beam {{ position: absolute; left: 0; right: 0; height: 2px; top: 0; background: linear-gradient(90deg, transparent, var(--cyan), transparent);
              box-shadow: 0 0 18px var(--cyan); animation: sweep 5s linear infinite; opacity: .7; }}
@keyframes sweep {{ 0% {{ top: 0; }} 100% {{ top: 100%; }} }}
.hero .stat {{ display: grid; gap: 10px; }}
.hero .stat div {{ background: rgba(3,6,12,.62); border: 1px solid rgba(59,232,255,.25); border-radius: 14px; padding: 12px 16px; backdrop-filter: blur(6px); }}
.hero .stat b {{ display: block; font-family: 'Big Shoulders Display', sans-serif; font-size: 40px; line-height: 1; color: #fff; }}
.hero .stat span {{ color: var(--muted); font-size: 13px; }}

/* tiles */
.grid {{ display: grid; gap: 14px; }}
.g2 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
.g3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
.g4 {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
.g5 {{ grid-template-columns: repeat(5, minmax(0, 1fr)); }}
.tile {{ position: relative; background: rgba(10,19,34,.78); border: 1px solid var(--line); border-radius: 16px; padding: 16px 18px; }}
.tile .n {{ position: absolute; top: 12px; right: 16px; font-family: 'Big Shoulders Display', sans-serif; font-size: 34px; color: #1E3350; font-weight: 800; }}
.tile .ic {{ width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center; font-size: 21px; margin-bottom: 10px;
            background: rgba(59,232,255,.1); border: 1px solid rgba(59,232,255,.35); }}
.tile b {{ display: block; font-family: 'Chakra Petch', sans-serif; font-size: 17px; letter-spacing: .03em; color: var(--text); margin-bottom: 3px; }}
.tile span, .tile li {{ color: var(--muted); font-size: 14px; line-height: 1.5; }}
.tile ul {{ margin: 6px 0 0 18px; padding: 0; }}
.kpi b {{ font-family: 'Big Shoulders Display', sans-serif; font-size: 44px; line-height: 1; color: #fff; }}
.kpi b small {{ font-size: 20px; color: var(--muted); }}
.kpi .k {{ margin-bottom: 6px; }}

/* class cards */
.kind {{ border-radius: 16px; overflow: hidden; background: rgba(10,19,34,.8); border: 1px solid var(--line); }}
.kind .img {{ position: relative; height: 150px; background-size: cover; background-position: center; }}
.kind .img::after {{ content: ""; position: absolute; inset: 0; background: linear-gradient(180deg, transparent 40%, rgba(3,6,12,.9)); }}
.kind .tag {{ position: absolute; left: 12px; bottom: 10px; z-index: 2; font-family: 'Chakra Petch', sans-serif; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; font-size: 14px; }}
.kind .body {{ padding: 12px 14px 14px; color: var(--muted); font-size: 14px; line-height: 1.5; }}

/* stepper */
.steps {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin: 4px 0 16px; }}
.steps div {{ font-family: 'Chakra Petch', sans-serif; font-size: 13px; letter-spacing: .08em; text-transform: uppercase; padding: 10px 12px; border-radius: 10px;
             border: 1px solid var(--line); color: var(--dim); background: rgba(10,19,34,.6); }}
.steps div i {{ font-style: normal; margin-right: 8px; opacity: .8; }}
.steps div.done {{ color: var(--good); border-color: rgba(52,211,153,.4); }}
.steps div.now {{ color: #021018; background: var(--cyan); border-color: var(--cyan); box-shadow: 0 0 18px rgba(59,232,255,.4); font-weight: 700; }}
.ph {{ display: flex; align-items: center; gap: 10px; font-family: 'Chakra Petch', sans-serif; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: var(--text); font-size: 16px; margin: 2px 0 8px; }}
.ph span {{ display: grid; place-items: center; width: 28px; height: 28px; border-radius: 8px; background: rgba(255,122,26,.15); border: 1px solid var(--arc); color: var(--arc2); font-size: 14px; }}
.tip {{ border-radius: 12px; padding: 10px 14px; font-size: 14px; margin-bottom: 8px; border: 1px solid var(--line); background: rgba(3,6,12,.5); color: #C8D6E6; }}
.tip b {{ color: var(--text); }}
.tip.ok {{ border-left: 3px solid var(--good); }}
.tip.no {{ border-left: 3px solid var(--bad); }}
.tip.info {{ border-left: 3px solid var(--cyan); }}
.tip.warn {{ border-left: 3px solid var(--mod); }}

/* scan frame */
.scan {{ position: relative; border-radius: 16px; overflow: hidden; border: 1px solid rgba(59,232,255,.35); }}
.scan img {{ display: block; width: 100%; }}
.scan .beam {{ position: absolute; left: 0; right: 0; height: 3px; background: linear-gradient(90deg, transparent, var(--cyan), transparent);
              box-shadow: 0 0 22px var(--cyan); animation: sweep 3.2s ease-in-out infinite alternate; }}
.scan .grid-o {{ position: absolute; inset: 0; background: linear-gradient(rgba(59,232,255,.09) 1px, transparent 1px) 0 0/32px 32px,
                linear-gradient(90deg, rgba(59,232,255,.09) 1px, transparent 1px) 0 0/32px 32px; }}
.scan .lbl {{ position: absolute; top: 10px; left: 10px; }}
.scan .res {{ position: absolute; bottom: 10px; right: 10px; font-family: 'Chakra Petch', sans-serif; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
             font-size: 13px; padding: 5px 12px; border-radius: 8px; color: #021018; }}

/* verdict */
.verdict {{ display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 22px; align-items: center; }}
.gauge {{ width: 150px; height: 150px; }}
.verdict .t {{ font-family: 'Big Shoulders Display', sans-serif; font-weight: 900; font-size: 50px; line-height: .95; text-transform: uppercase; }}
.verdict .m {{ color: #C8D6E6; font-size: 15px; margin-top: 8px; line-height: 1.5; }}
.score {{ display: flex; justify-content: space-between; align-items: flex-end; margin: 16px 0 10px; }}
.score .big {{ font-family: 'Big Shoulders Display', sans-serif; font-size: 66px; font-weight: 900; line-height: .9; color: #fff; }}
.score .big small {{ font-size: 26px; color: var(--muted); }}
.score .pct {{ font-family: 'Big Shoulders Display', sans-serif; font-size: 34px; color: var(--cyan); }}
.rows {{ display: grid; gap: 10px; }}
.row {{ display: grid; grid-template-columns: 136px minmax(0, 1fr) 54px; gap: 12px; align-items: center; font-size: 14px; color: var(--text); }}
.row .v {{ text-align: right; font-family: 'Chakra Petch', sans-serif; font-weight: 700; font-variant-numeric: tabular-nums; }}
.seg {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px; }}
.seg i {{ height: 12px; border-radius: 3px; background: #15243A; }}
.seg i.f {{ background: linear-gradient(90deg, var(--cyan), #8AF5FF); box-shadow: 0 0 8px rgba(59,232,255,.45); }}
.track {{ height: 12px; border-radius: 7px; background: #15243A; overflow: hidden; }}
.track i {{ display: block; height: 100%; border-radius: 7px; }}
.log {{ font-family: 'Chakra Petch', monospace; font-size: 13px; color: var(--muted); background: rgba(3,6,12,.7); border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px; line-height: 1.7; }}
.log b {{ color: var(--cyan); font-weight: 600; }}
.log em {{ color: var(--good); font-style: normal; }}

/* tables */
.tbl {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
.tbl th {{ text-align: left; font-family: 'Chakra Petch', sans-serif; font-size: 12px; letter-spacing: .14em; text-transform: uppercase; color: var(--cyan);
          border-bottom: 1px solid rgba(59,232,255,.35); padding: 10px 10px; }}
.tbl td {{ border-bottom: 1px solid var(--line); padding: 10px 10px; color: #C8D6E6; vertical-align: top; line-height: 1.5; }}
.tbl td b {{ color: var(--text); }}
.pill {{ white-space: nowrap; display: inline-block; padding: 2px 10px; border-radius: 20px; font-family: 'Chakra Petch', sans-serif; font-size: 12px; font-weight: 700; letter-spacing: .06em; color: #021018; }}

.limit {{ border: 1px solid rgba(248,113,113,.4); border-left: 4px solid var(--bad); background: rgba(248,113,113,.06); border-radius: 12px; padding: 16px 18px; color: #E4D3D3; line-height: 1.6; }}
.foot {{ color: var(--dim); font-size: 13px; text-align: center; padding-top: 34px; font-family: 'Chakra Petch', sans-serif; letter-spacing: .06em; }}
.side-title {{ text-align: center; margin: 2px 0 12px; }}
.side-title b {{ font-family: 'Big Shoulders Display', sans-serif; font-size: 34px; font-weight: 900; color: #fff; letter-spacing: .03em; text-shadow: 0 0 16px rgba(59,232,255,.4); }}
.side-title div {{ font-size: 12px; color: var(--muted); }}
.mini {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 10px 0; }}
.mini div {{ border: 1px solid var(--line); border-radius: 10px; padding: 8px 10px; background: rgba(10,19,34,.7); }}
.mini b {{ display: block; font-family: 'Big Shoulders Display', sans-serif; font-size: 26px; color: #fff; line-height: 1; }}
.mini span {{ font-size: 11px; color: var(--muted); font-family: 'Chakra Petch', sans-serif; letter-spacing: .1em; text-transform: uppercase; }}

@media (max-width: 860px) {{
  .hero {{ grid-template-columns: minmax(0, 1fr); padding: 28px 22px; }}
  .g3, .g4, .g5 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .g2 {{ grid-template-columns: minmax(0, 1fr); }}
  .steps {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .verdict {{ grid-template-columns: minmax(0, 1fr); }}
  .row {{ grid-template-columns: 110px minmax(0, 1fr) 48px; }}
}}
@media (prefers-reduced-motion: reduce) {{ .hero .beam, .scan .beam, .chip .dot {{ animation: none; }} }}
</style>
""")


# =========================
# Load model (ONNX Runtime is imported here so the rest of the app still opens if it is missing)
# =========================

@st.cache_resource(show_spinner="Starting the AI engine...")
def load_model_and_classes():
    model = weld_ai.OnnxModel(MODEL_PATH)
    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)
    return model, class_names


try:
    model, class_names = load_model_and_classes()
    MODEL_ERROR = None
except Exception as exc:  # keep the learning pages usable and explain the problem
    model = None
    MODEL_ERROR = f"{type(exc).__name__}: {exc}"
    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)

# Defect checker (v2.2): a second model, good vs bad, trained on ~2,000 public weld photos.
GUARD_PATH = APP_DIR / "weld_defect_guard.onnx"
GUARD_CFG_PATH = APP_DIR / "weld_defect_guard.json"


@st.cache_resource(show_spinner="Starting the defect checker...")
def load_guard():
    cfg = json.loads(GUARD_CFG_PATH.read_text()) if GUARD_CFG_PATH.exists() else {}
    m = weld_ai.OnnxModel(GUARD_PATH)
    z = np.load(APP_DIR / "weld_defect_guard_top.npz")
    m.top = (z["W"], z["b"])
    return m, cfg


guard, GUARD_CFG = None, {}
if model is not None and GUARD_PATH.exists():
    try:
        guard, GUARD_CFG = load_guard()
    except Exception:
        guard, GUARD_CFG = None, {}

# Retrained 'bad' detector (v3.3): grading layer retrained on the laptop from PBS lecturer-graded coupons.
BAD_HEAD_PATH = APP_DIR / "weld_grading_bad_head.npz"
BAD_HEAD_CFG_PATH = APP_DIR / "weld_grading_bad_head.json"


def file_stamp(*paths):
    """Changes when a file changes, so a retrained layer is reloaded without restarting the server."""
    return tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in paths if p.exists())


@st.cache_resource(show_spinner=False, max_entries=1)
def load_bad_head(stamp):
    z = np.load(BAD_HEAD_PATH)
    cfg = json.loads(BAD_HEAD_CFG_PATH.read_text()) if BAD_HEAD_CFG_PATH.exists() else {}
    return {k: z[k] for k in z.files}, cfg


bad_head, BAD_HEAD_CFG = None, {}
if model is not None and guard is not None and BAD_HEAD_PATH.exists():
    try:
        bad_head, BAD_HEAD_CFG = load_bad_head(file_stamp(BAD_HEAD_PATH, BAD_HEAD_CFG_PATH))
    except Exception:
        bad_head, BAD_HEAD_CFG = None, {}

# Defect gate (v3.0): EfficientNetV2-B0, defect vs no defect, trained on 14 public weld datasets.
# Used only to confirm each marked window; the whole-photo grade still uses the v2.2 defect checker,
# which grades PBS SMAW coupons better (11/15 instructor-graded photos vs 9/15).
GATE_PATH = APP_DIR / "weld_defect_gate.onnx"
GATE_CFG_PATH = APP_DIR / "weld_defect_gate.json"


@st.cache_resource(show_spinner="Starting the defect gate...")
def load_gate():
    cfg = json.loads(GATE_CFG_PATH.read_text()) if GATE_CFG_PATH.exists() else {}
    return weld_ai.OnnxModel(GATE_PATH), cfg


gate, GATE_CFG = None, {}
if model is not None and GATE_PATH.exists():
    try:
        gate, GATE_CFG = load_gate()
    except Exception:
        gate, GATE_CFG = None, {}

# Defect-type finder (v3.0): EfficientNetV2-B0, 8 classes (no defect + 7 defect types), trained on 14 public
# weld datasets (Roboflow Universe CC BY 4.0 + CC0). Scans along the weld bead window by window.
TYPES_PATH = APP_DIR / "weld_defect_types.onnx"
TYPES_CFG_PATH = APP_DIR / "weld_defect_types.json"


@st.cache_resource(show_spinner="Starting the defect-type finder...")
def load_types():
    cfg = json.loads(TYPES_CFG_PATH.read_text()) if TYPES_CFG_PATH.exists() else {}
    return weld_ai.OnnxModel(TYPES_PATH), cfg


types_model, TYPES_CFG = None, {}
if model is not None and TYPES_PATH.exists():
    try:
        types_model, TYPES_CFG = load_types()
    except Exception:
        types_model, TYPES_CFG = None, {}

# v3.1 defect marker: layer retrained on the lecturers' red-box marks on PBS coupons (see weld_ai.detect_defect_marks)
MARKS_PATH = APP_DIR / "weld_defect_marks_head.npz"
MARKS_CFG_PATH = APP_DIR / "weld_defect_marks_head.json"


@st.cache_resource(show_spinner=False, max_entries=1)
def load_marks_head(stamp):
    z = np.load(MARKS_PATH)
    return {k: z[k] for k in ("mu", "sd", "W", "b")}, json.loads(MARKS_CFG_PATH.read_text())


marks_head, MARKS_CFG = None, {}
if types_model is not None and MARKS_PATH.exists() and MARKS_CFG_PATH.exists():
    try:
        marks_head, MARKS_CFG = load_marks_head(file_stamp(MARKS_PATH, MARKS_CFG_PATH))
    except Exception:
        marks_head, MARKS_CFG = None, {}

# Defect-type key -> name in the Learning Hub DEFECTS table
TYPE_TO_DEFECT = {
    "porosity": "Porosity", "spatter": "Spatter", "undercut": "Undercut", "burn_through": "Burn-through",
    "crack": "Crack", "lack_of_fusion": "Overlap / cold lap", "uneven_bead": "Uneven bead / waviness",
}


# =========================
# Assessment logic (unchanged from the live app)
# =========================

def display_label(label):
    mapping = {
        "good_weld": "Good Weld",
        "moderate_weld": "Moderate Weld",
        "bad_weld": "Bad Weld"
    }
    return mapping.get(label, label)


def display_icon(label):
    mapping = {
        "good_weld": "✅",
        "moderate_weld": "⚠️",
        "bad_weld": "❌"
    }
    return mapping.get(label, "🔎")


def display_color(label):
    return CLASS_COLOURS.get(label, "#9AAEC6")


def confidence_status(confidence):
    if confidence >= 80:
        return "High Confidence", "The AI prediction is relatively confident."
    elif confidence >= 60:
        return "Moderate Confidence", "The AI prediction is usable but instructor review is recommended."
    else:
        return "Low Confidence", "Instructor review is strongly required before using this result."


def get_feedback(predicted_class):
    data = {
        "good_weld": {
            "summary": "The weld is visually classified as Good Weld.",
            "feedback": "The weld bead appears visually acceptable with relatively consistent bead shape, smooth appearance and minimal visible surface defects.",
            "improvement": "Maintain consistent travel speed, torch angle and arc control."
        },
        "moderate_weld": {
            "summary": "The weld is visually classified as Moderate Weld.",
            "feedback": "The weld appears visually acceptable but may show minor issues such as slight bead inconsistency, waviness, minor spatter or surface irregularity.",
            "improvement": "Improve travel speed consistency, torch angle stability and bead formation control."
        },
        "bad_weld": {
            "summary": "The weld is visually classified as Bad Weld.",
            "feedback": "The weld may contain obvious visual defects or poor bead formation. Possible issues may include severe spatter, visible porosity, undercut, overlap, burn-through, poor alignment or highly inconsistent bead appearance.",
            "improvement": "Repeat welding practice and focus on travel speed, torch angle, arc length and bead consistency."
        }
    }
    return data.get(predicted_class, data["moderate_weld"])


def predict_image(image):
    image = image.convert("RGB")
    resized = image.resize(IMG_SIZE)
    arr = np.array(resized)
    arr = np.expand_dims(arr, axis=0)

    prediction = model.predict(arr)[0]
    predicted_index = int(np.argmax(prediction))
    predicted_class = class_names[predicted_index]
    confidence = float(prediction[predicted_index] * 100)

    probabilities = {
        cls: float(prob * 100) for cls, prob in zip(class_names, prediction)
    }

    return predicted_class, confidence, probabilities


def rubric_scores(predicted_class, confidence, project_type):
    if predicted_class == "good_weld":
        base = {
            "Complete Weld": 5,
            "Defects": 4,
            "Weld Waviness": 4,
            "Travel Speed": 4,
            "Misalignment": 4
        }
        if confidence >= 85:
            base["Defects"] = 5
            base["Weld Waviness"] = 5
            base["Travel Speed"] = 5

    elif predicted_class == "moderate_weld":
        base = {
            "Complete Weld": 4,
            "Defects": 3,
            "Weld Waviness": 3,
            "Travel Speed": 3,
            "Misalignment": 3
        }
        if confidence < 65:
            base["Defects"] = 2
            base["Weld Waviness"] = 2

    else:
        base = {
            "Complete Weld": 2,
            "Defects": 1,
            "Weld Waviness": 2,
            "Travel Speed": 2,
            "Misalignment": 2
        }
        if confidence >= 80:
            base["Travel Speed"] = 1

    if project_type == "Project 1 - Straight Bead / Start-Stop":
        criteria = ["Complete Weld", "Defects", "Weld Waviness", "Travel Speed"]
        max_mark = 20
    else:
        criteria = ["Complete Weld", "Defects", "Weld Waviness", "Travel Speed", "Misalignment"]
        max_mark = 25

    selected = {c: base[c] for c in criteria}
    total = sum(selected.values())
    percentage = (total / max_mark) * 100

    return selected, total, max_mark, percentage


# ---------- Enhanced analysis (v2.1) ----------
# 1. Multi-view analysis: the photo is checked 6 times (full frame, 90% and 80% centre crops,
#    each also mirrored) and the probabilities are averaged. One odd view can no longer decide the result.
# 2. Defect-sensitive decision: calling a bad weld "good" is the costly mistake, so a weld is
#    reported as Bad when the bad-weld evidence is strong, even if Good has the highest probability.
#    Thresholds are set conservatively and can be tuned once instructor-verified photos are collected.
BAD_ALERT = 35.0      # average Bad Weld probability (%) that is enough to report Bad
BAD_VOTES = 3         # or: this many of the 6 views say Bad
GOOD_MIN = 60.0       # Good needs at least this probability (%) ...
DEFECT_SHARE = 40.0   # ... otherwise, if Moderate + Bad reach this (%), report Moderate



def predict_image_enhanced(image, defect_sensitive=True):
    ai = weld_ai.analyse(model, class_names, guard, image)
    probabilities, votes, raw_class = ai["probabilities"], ai["votes"], ai["raw_class"]
    agreement = ai["agreement"]

    final_class, note = raw_class, ""
    if defect_sensitive and "fused_class" in ai:
        # v2.2: two models agree on one defect score (see weld_ai.py)
        final_class = ai["fused_class"]
        if final_class != raw_class:
            note = (f"Changed from {display_label(raw_class)} to {display_label(final_class)}: the defect checker "
                    f"(trained on ~2,000 extra weld photos) gives a bad-weld probability of {ai['guard_p_bad']:.0f}%, "
                    f"and the combined defect score is {ai['fused_score']:.0f}/100.")
        confidence = ai["fused_confidence"]
        if bad_head is not None and final_class != "bad_weld":
            try:
                pb = float(weld_ai.bad_head_probs(model, guard, bad_head, image)[2])
                if pb >= float(BAD_HEAD_CFG.get("hybrid_bad", 0.70)):
                    note = (f"Changed from {display_label(final_class)} to Bad Weld: the 'bad' detector retrained on "
                            f"PBS lecturer-graded coupons gives a bad-weld probability of {pb * 100:.0f}%.")
                    final_class, confidence = "bad_weld", pb * 100
            except Exception:
                pass
        return {
            "predicted_class": final_class,
            "confidence": confidence,
            "probabilities": probabilities,
            "raw_class": raw_class,
            "agreement": agreement,
            "n_views": ai["n_views"],
            "decision_note": note,
            "guard_p_bad": ai["guard_p_bad"],
            "fused_score": ai["fused_score"],
        }
    if defect_sensitive:
        p_good = probabilities.get("good_weld", 0)
        p_mod = probabilities.get("moderate_weld", 0)
        p_bad = probabilities.get("bad_weld", 0)
        bad_votes = votes.count("bad_weld")
        if raw_class != "bad_weld" and (p_bad >= BAD_ALERT or bad_votes >= BAD_VOTES):
            final_class = "bad_weld"
            note = (f"Raised from {display_label(raw_class)} to Bad Weld: bad-weld probability is {p_bad:.0f}%"
                    + (f" and {bad_votes} of {len(votes)} views show bad-weld features." if bad_votes else
                       f", at or above the {BAD_ALERT:.0f}% alert level."))
        elif raw_class == "good_weld" and p_good < GOOD_MIN and (p_mod + p_bad) >= DEFECT_SHARE:
            final_class = "moderate_weld"
            note = (f"Raised from Good Weld to Moderate Weld: Good is only {p_good:.0f}% and "
                    f"defect classes together reach {p_mod + p_bad:.0f}%.")

    confidence = probabilities[final_class]
    return {
        "predicted_class": final_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "raw_class": raw_class,
        "agreement": agreement,
        "n_views": len(votes),
        "decision_note": note,
    }


def run_assessment(image, student_name, company, welding_process, project_type, defect_sensitive=True):
    ai = predict_image_enhanced(image, defect_sensitive)
    predicted_class, confidence, probabilities = ai["predicted_class"], ai["confidence"], ai["probabilities"]
    scores, total_score, max_mark, percentage = rubric_scores(predicted_class, confidence, project_type)
    status, status_message = confidence_status(confidence)
    if ai["agreement"] <= ai["n_views"] // 2 and status == "High Confidence":
        status, status_message = confidence_status(min(confidence, 79.9))
    boxes, marked, found = [], None, []
    if types_model is not None:
        try:
            # A weld graded Good must show a defect very clearly before it is marked.
            min_p = 0.85 if predicted_class == "good_weld" else weld_ai.TYPE_MIN_PROB
            if gate is not None:
                found = weld_ai.detect_defect_types(types_model, TYPES_CFG.get("types", []), image, min_prob=min_p,
                                                    guard=gate, guard_min=GATE_CFG.get("threshold", 0.62))
            else:
                found = weld_ai.detect_defect_types(types_model, TYPES_CFG.get("types", []), image, min_prob=min_p,
                                                    guard=guard)
            if predicted_class == "good_weld":
                # crack and burn-through fail a weld outright, so they cannot sit on a weld graded Good
                found = [d for d in found if d[1] not in ("crack", "burn_through")]
            if marks_head is not None:
                # v3.1: the lecturer-trained marker finds spatter / lack of fusion / uneven bead / undercut;
                # the old finder is kept only for the types the lecturers have not marked yet, and only on
                # welds not graded Good (on Good welds it gave false marks in the PBS test).
                # v3.2: plus the spatter-spot finder (round spatter balls / pits beside the bead). On a weld graded
                # Good only the clearest spatter is marked (at most 2 marks); other types would contradict the grade.
                good = predicted_class == "good_weld"
                new = weld_ai.detect_defect_marks(types_model, marks_head, MARKS_CFG, image)
                if good:
                    new = [d for d in new if d[1] == "spatter" and d[2] >= float(MARKS_CFG.get("good_threshold", 0.98))]
                try:
                    spots = weld_ai.detect_spatter_spots(image, min_score=float(MARKS_CFG.get(
                        "spot_min_good" if good else "spot_min", 20 if good else 15)), max_boxes=8)
                    # v4.0.4: the lecturer-trained layer must agree (chalk and heat marks looked like spatter)
                    spots = weld_ai.confirm_spots(types_model, marks_head, image, spots,
                                                  float(MARKS_CFG.get("spot_confirm", 0)))[:2 if good else 4]
                except Exception:
                    spots = []
                new = new + [s for s in spots if not any(weld_ai.overlaps(s[0], n[0]) for n in new)]
                keep = set(MARKS_CFG.get("old_finder_types", [])) if not good else set()
                old = [d for d in found if d[1] in keep and not any(weld_ai.overlaps(d[0], n[0]) for n in new)]
                limit = int(MARKS_CFG.get("max_marks_good", 2)) if good else int(MARKS_CFG.get("max_marks", 6))
                found = sorted(new + old, key=lambda d: -d[2])[:limit]
        except Exception:
            found = []
    if found:
        marked = weld_ai.draw_defect_types(image, found)
    elif guard is not None and predicted_class != "good_weld":
        try:
            boxes, _ = weld_ai.suspect_areas(guard, image)
            marked = weld_ai.draw_suspect_areas(image, boxes) if boxes else None
        except Exception:
            boxes, marked = [], None
    detected = {}
    for _, t, p in found:
        name = TYPE_TO_DEFECT.get(t, t)
        n, best = detected.get(name, (0, 0))
        detected[name] = (n + 1, max(best, p * 100))
    return {
        "defect_types": found,
        "detected_defects": detected,
        "guard_p_bad": ai.get("guard_p_bad"),
        "fused_score": ai.get("fused_score"),
        "suspect_boxes": boxes,
        "marked_image": marked,
        "defect_guide": defect_guide(predicted_class, project_type, list(detected)),
        "raw_class": ai["raw_class"],
        "agreement": ai["agreement"],
        "n_views": ai["n_views"],
        "decision_note": ai["decision_note"],
        "defect_sensitive": defect_sensitive,
        "student_name": student_name,
        "company": company,
        "welding_process": welding_process,
        "project_type": project_type,
        "image": image,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "confidence_status": status,
        "confidence_message": status_message,
        "scores": scores,
        "total_score": total_score,
        "max_mark": max_mark,
        "percentage": percentage,
        "feedback": get_feedback(predicted_class),
        "timestamp": now_local().strftime("%Y-%m-%d %H:%M:%S")
    }


# =========================
# Learning content (new)
# =========================

CRITERIA_GUIDE = {
    "Complete Weld": "The bead runs the full length of the joint, with a proper start and a filled crater at the stop.",
    "Defects": "Visible surface imperfections: porosity, spatter, undercut, overlap, cracks or burn-through.",
    "Weld Waviness": "How even the bead width and ripple pattern are along the length.",
    "Travel Speed": "Read from bead width and ripple spacing: too fast gives a narrow, peaked bead; too slow gives a wide, heavy bead.",
    "Misalignment": "Butt joint only: the two plates sit level and in line, with an even gap and no high-low.",
}

DEFECTS = [
    ("Porosity", "Small holes or pits on the bead surface.",
     "Lost gas shielding (draught, low or blocked gas flow), dirty, oily or rusty plate, long stick-out.",
     "Shield the work from wind, check gas flow and hoses, clean the plate, keep a short stick-out."),
    ("Spatter", "Metal droplets stuck around the weld.",
     "Voltage and wire speed not matched, arc too long, dirty nozzle or plate.",
     "Tune voltage against wire speed, shorten the arc, clean the nozzle, use anti-spatter."),
    ("Undercut", "A groove melted into the plate along the weld toe and not filled.",
     "Too much current or voltage, travel too fast, wrong torch angle.",
     "Reduce heat, slow down slightly, aim the wire at the joint, pause briefly at the toes."),
    ("Overlap / cold lap", "Weld metal rolls over the plate without fusing.",
     "Travel too slow, heat too low, torch angle pointing too far forward.",
     "Increase heat or travel speed, correct the work and travel angles."),
    ("Crack", "A sharp line or split in the bead, at the toe or in the crater.",
     "Fast cooling, high restraint, crater left unfilled, contaminated or high-carbon plate.",
     "Fill the crater, preheat thick or high-carbon plate, clean the joint, avoid rigid clamping."),
    ("Burn-through", "A hole melted right through the plate.",
     "Too much heat for the plate thickness, gap too wide, travel too slow.",
     "Reduce current, travel faster, tighten the fit-up, use a backing bar."),
    ("Uneven bead / waviness", "The bead width and ripples change along the joint.",
     "Unsteady hand, changing travel speed or arc length, poor body position.",
     "Brace your hands, practise a steady rhythm, keep the same stick-out and angle."),
    ("Incomplete weld / crater", "The bead stops short or leaves a hollow crater at the end.",
     "Arc released too early, no crater fill.",
     "Pause or back-step at the end to fill the crater before releasing the trigger."),
    ("Misalignment (high-low)", "One plate sits higher than the other in a butt joint.",
     "Poor fit-up or distortion from uneven tack welds.",
     "Check fit-up with a straight edge, tack on both ends and the middle, balance the heat."),
]

STANDARDS = [
    ("ISO 17637", "Non-destructive testing of welds — visual testing of fusion-welded joints.",
     "How a visual weld inspection is done: lighting, viewing distance and angle, what to record."),
    ("ISO 5817", "Welding — fusion-welded joints in steel, nickel, titanium and their alloys — quality levels for imperfections.",
     "Sets quality levels B (stringent), C (intermediate) and D (moderate) with limits for each imperfection."),
    ("ISO 6520-1", "Classification of geometric imperfections in metallic materials — fusion welding.",
     "The reference names and numbers for imperfections such as porosity, undercut and overlap."),
    ("AWS D1.1", "Structural Welding Code — Steel (American Welding Society).",
     "Visual inspection acceptance criteria used widely in structural steel fabrication."),
]


GUIDE_BY_CLASS = {
    "moderate_weld": ["Uneven bead / waviness", "Spatter", "Undercut", "Incomplete weld / crater"],
    "bad_weld": ["Porosity", "Undercut", "Overlap / cold lap", "Burn-through", "Spatter",
                 "Uneven bead / waviness", "Incomplete weld / crater"],
}


def detected_summary(result):
    """'Porosity (2 areas, up to 91%), Spatter (1 area, 74%)'"""
    parts = []
    for name, (n, best) in (result.get("detected_defects") or {}).items():
        parts.append(f"{name} ({n} area{'s' if n > 1 else ''}, {'up to ' if n > 1 else ''}{best:.0f}%)")
    return ", ".join(parts)


def defect_guide(predicted_class, project_type, detected=()):
    """Visual defects a student should look for (from the DEFECTS table): defects the AI found in the
    photo first, marked 'found by AI', then the usual defects for the AI class."""
    names = list(GUIDE_BY_CLASS.get(predicted_class, []))
    if names and not project_type.startswith("Project 1"):
        names.append("Misalignment (high-low)")
    table = {d[0]: d for d in DEFECTS}
    out = [(f"{n} (found by AI)",) + table[n][1:] for n in detected if n in table]
    return out + [table[n] for n in names if n in table and n not in detected]

# =========================
# Images and helpers
# =========================

@st.cache_data
def asset_b64(name):
    path = ASSETS / name
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode()


def load_sample(key):
    return Image.open(ASSETS / SAMPLES[key][1]).convert("RGB")


def image_b64(image, max_side=900):
    img = image.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def photo_check(image):
    """Simple photo-quality hints (brightness, contrast, sharpness, size). These do not change the AI result."""
    grey = np.asarray(image.convert("L").resize((320, 320)), dtype=np.float32)
    brightness = float(grey.mean())
    contrast = float(grey.std())
    lap = grey[1:-1, 1:-1] * 4 - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
    sharpness = float(lap.var())
    w, h = image.size
    checks = []
    if brightness < 60:
        checks.append(("warn", "Photo looks dark", "Add light or move closer to a window or lamp."))
    elif brightness > 205:
        checks.append(("warn", "Photo looks very bright", "Avoid glare or direct flash on the bead."))
    else:
        checks.append(("ok", "Lighting looks fine", f"Average brightness {brightness:.0f} / 255."))
    if contrast < 25:
        checks.append(("warn", "Low contrast", "The bead may not stand out from the plate. Try another angle."))
    if sharpness < 60:
        checks.append(("warn", "Photo may be blurred", "Hold the camera steady and tap to focus on the bead."))
    else:
        checks.append(("ok", "Photo looks sharp", "Focus is good enough for analysis."))
    if min(w, h) < 224:
        checks.append(("warn", "Small image", f"{w} × {h} px. The AI uses 224 × 224, so use a larger photo if you can."))
    return checks


def gauge_svg(value, colour, label, size=150):
    r = 62
    c = 2 * np.pi * r
    filled = max(0.0, min(100.0, value)) / 100 * c
    return f"""
    <svg class="gauge" viewBox="0 0 150 150" width="{size}" height="{size}" role="img" aria-label="{label} {value:.1f} percent">
      <circle cx="75" cy="75" r="{r}" fill="none" stroke="#15243A" stroke-width="11"/>
      <circle cx="75" cy="75" r="{r}" fill="none" stroke="{colour}" stroke-width="11" stroke-linecap="round"
        stroke-dasharray="{filled:.1f} {c:.1f}" transform="rotate(-90 75 75)" style="filter: drop-shadow(0 0 6px {colour})"/>
      <circle cx="75" cy="75" r="48" fill="none" stroke="#1B2B44" stroke-width="1" stroke-dasharray="2 5"/>
      <text x="75" y="76" text-anchor="middle" fill="#fff" font-family="Big Shoulders Display, sans-serif" font-size="34" font-weight="800">{value:.1f}%</text>
      <text x="75" y="98" text-anchor="middle" fill="#9AAEC6" font-family="Chakra Petch, sans-serif" font-size="10" letter-spacing="2">{label.upper()}</text>
    </svg>"""


def sparkline_svg(values, width=520, height=120):
    if not values:
        return ""
    n = len(values)
    xs = [20 + (width - 70) * (i / max(n - 1, 1)) for i in range(n)]
    ys = [height - 18 - (height - 36) * v / 100 for v in values]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"20,{height - 18} " + pts + f" {xs[-1]:.1f},{height - 18}"
    dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{CYAN}"/>' for x, y in zip(xs, ys))
    guide = "".join(
        f'<line x1="20" x2="{width - 40}" y1="{height - 18 - (height - 36) * g / 100:.1f}" y2="{height - 18 - (height - 36) * g / 100:.1f}" stroke="#1B2B44" stroke-dasharray="3 5"/>'
        f'<text x="{width - 2}" text-anchor="end" y="{height - 14 - (height - 36) * g / 100:.1f}" fill="#62768F" font-size="10" font-family="Chakra Petch">{g}%</text>'
        for g in (50, 80))
    return f"""
    <svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Score trend across this session">
      <defs><linearGradient id="sg" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="{CYAN}" stop-opacity=".35"/><stop offset="1" stop-color="{CYAN}" stop-opacity="0"/></linearGradient></defs>
      {guide}
      <polygon points="{area}" fill="url(#sg)"/>
      <polyline points="{pts}" fill="none" stroke="{CYAN}" stroke-width="2.5" style="filter: drop-shadow(0 0 4px {CYAN})"/>
      {dots}
    </svg>"""


def section(title, note=None, kicker=None):
    k = f'<div class="k">{html.escape(kicker)}</div>' if kicker else ""
    n = f'<div class="note">{note}</div>' if note else ""
    show_html(f'<div class="hud secwrap">{k}<div class="sec"><b>{title}</b><i></i></div>{n}</div>')


# =========================
# PDF report
# =========================

def create_pdf_report(result):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=30, bottomMargin=34)
    styles = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10, leading=14)
    heading = ParagraphStyle("Heading", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor(NAVY), spaceBefore=10, spaceAfter=6)
    white_title = ParagraphStyle("WT", parent=styles["Title"], fontSize=18, textColor=colors.white, alignment=0, spaceAfter=0, leading=22)
    white_small = ParagraphStyle("WS", parent=body, textColor=colors.HexColor("#c9d5e6"), fontSize=9.5)
    pdf_class = {"good_weld": "#16a34a", "moderate_weld": "#d97706", "bad_weld": "#dc2626"}
    class_colour = colors.HexColor(pdf_class.get(result["predicted_class"], "#334155"))
    width = A4[0] - 72

    story = []

    header = Table([[
        [Paragraph("AI-WELGRADE Assessment Report", white_title),
         Paragraph("AI-Based Visual Welding Assessment and Rubric Scoring System", white_small)],
        Paragraph(now_local().strftime("%d %b %Y, %H:%M"), ParagraphStyle("D", parent=white_small, alignment=2))
    ]], colWidths=[width * 0.72, width * 0.28])
    header.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(NAVY)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 14), ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("LINEBELOW", (0, 0), (-1, -1), 3, colors.HexColor("#3BE8FF")),
    ]))
    story += [header, Spacer(1, 12)]

    info_table = Table([
        ["Student / User Name", result.get("student_name") or "-"],
        ["Company / Class", result.get("company") or "-"],
        ["Welding Process", result.get("welding_process") or "-"],
        ["Project Type", result.get("project_type", "-")],
        ["Assessed at", result.get("timestamp", "-")],
    ], colWidths=[150, width - 150])
    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef4ff")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d0d7e2")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [info_table, Spacer(1, 12)]

    verdict = Table([[
        f'{display_label(result["predicted_class"])}',
        f'Confidence {result["confidence"]:.2f}%  ({result["confidence_status"]})',
        f'Score {result["total_score"]} / {result["max_mark"]}  ({result["percentage"]:.0f}%)'
    ]], colWidths=[width * 0.28, width * 0.42, width * 0.30])
    verdict.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), class_colour),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (0, 0), 15), ("FONTSIZE", (1, 0), (-1, 0), 10.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (2, 0), (2, 0), "RIGHT"),
        ("PADDING", (0, 0), (-1, -1), 10),
    ]))
    story += [verdict, Spacer(1, 12)]

    img = (result["marked_image"] if result.get("marked_image") is not None else result["image"]).copy()
    img.thumbnail((700, 700))
    img_buf = io.BytesIO()
    img.save(img_buf, format="JPEG", quality=85)
    img_buf.seek(0)
    photo_w = 170
    photo_h = photo_w * img.height / img.width
    if photo_h > 230:
        photo_h = 230
        photo_w = photo_h * img.width / img.height
    photo = RLImage(img_buf, width=photo_w, height=photo_h)

    def bar(score):
        d = Drawing(110, 10)
        d.add(Rect(0, 0, 110, 10, rx=4, ry=4, fillColor=colors.HexColor("#e2e7ee"), strokeColor=None))
        d.add(Rect(0, 0, 110 * score / 5, 10, rx=4, ry=4, fillColor=colors.HexColor(NAVY), strokeColor=None))
        return d

    rows = [["Criteria", "", "Score"]]
    for criterion, score in result["scores"].items():
        rows.append([criterion, bar(score), f"{score} / 5"])
    rows.append(["Total Score", "", f'{result["total_score"]} / {result["max_mark"]}'])
    rows.append(["Percentage", "", f'{result["percentage"]:.2f}%'])
    rubric = Table(rows, colWidths=[110, 120, 60])
    rubric.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("LINEBELOW", (0, 1), (-1, -1), 0.5, colors.HexColor("#d0d7e2")),
        ("BACKGROUND", (0, -2), (-1, -1), colors.HexColor("#eef4ff")),
        ("FONTNAME", (0, -2), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (2, 0), (2, -1), "RIGHT"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    note = Paragraph("<i>Criterion marks are estimated from the overall AI classification.</i>",
                     ParagraphStyle("N", parent=body, fontSize=8.5, textColor=colors.HexColor("#5b6b82")))
    side = Table([[photo, [Paragraph("Rubric Score", heading), rubric, Spacer(1, 4), note]]],
                 colWidths=[width - 300, 300])
    side.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story += [side, Spacer(1, 8)]

    probs = sorted(result["probabilities"].items(), key=lambda kv: -kv[1])
    story.append(Paragraph("Class Probability", heading))
    story.append(Paragraph(" &nbsp; | &nbsp; ".join(f"{display_label(k)}: <b>{v:.2f}%</b>" for k, v in probs), body))
    if "n_views" in result:
        story.append(Paragraph(
            f'Averaged over {result["n_views"]} views of the photo; {result["agreement"]} of {result["n_views"]} views agree. '
            f'Defect-sensitive mode: {"on" if result.get("defect_sensitive") else "off"}.', body))
    if result.get("decision_note"):
        story.append(Paragraph("<b>Defect-sensitive check:</b> " + html.escape(result["decision_note"]), body))

    story.append(Paragraph("Feedback", heading))
    story.append(Paragraph(result["feedback"]["summary"], body))
    story.append(Paragraph(result["feedback"]["feedback"], body))
    story.append(Paragraph("<b>Recommended Improvement:</b> " + result["feedback"]["improvement"], body))

    if result.get("defect_types"):
        story.append(Paragraph("Visual Defects Found by AI", heading))
        story.append(Paragraph(
            f'<b>Marked photo:</b> red boxes 1–{len(result["defect_types"])} show visual defects the defect-type finder '
            f'recognised: <b>{html.escape(detected_summary(result))}</b>. Each must be confirmed on the real weld.', body))
    elif result.get("suspect_boxes"):
        story.append(Paragraph(
            f'<b>Marked photo:</b> red boxes 1–{len(result["suspect_boxes"])} show where the defect checker found '
            "defect-like features (strongest first). They are not confirmed defect locations.", body))
    if result.get("defect_guide"):
        story.append(Paragraph("Visual Defect Checklist", heading))
        story.append(Paragraph("Inspect the weld (and the marked areas) for these defects. The instructor ticks what is observed.", body))
        cell = ParagraphStyle("Cell", parent=body, fontSize=8.5, leading=11)
        rows = [["Defect", "What to look for", "Likely cause", "How to fix", "Observed"]]
        for n, what, cause, fix in result["defect_guide"]:
            rows.append([Paragraph(f"<b>{n}</b>", cell), Paragraph(what, cell), Paragraph(cause, cell),
                         Paragraph(fix, cell), "[   ]"])
        guide = Table(rows, colWidths=[80, 110, 135, 135, width - 460], repeatRows=1)
        guide.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d0d7e2")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (-1, 1), (-1, -1), "CENTER"),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(guide)

    story.append(Paragraph("Important Limitation", heading))
    limitation = (
        "This system performs external visual image classification only. It does not assess internal penetration, "
        "internal fusion, metallurgical properties or actual weld strength. The generated score is an AI-assisted "
        "preliminary score and must not replace instructor judgement, physical measurement, destructive testing or "
        "non-destructive testing."
    )
    story.append(Paragraph(limitation, body))
    story.append(Spacer(1, 34))

    sign = Table([["Student signature", "", "Instructor verification (name, signature, date)"]],
                 colWidths=[width * 0.42, width * 0.16, width * 0.42])
    sign.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (0, 0), 0.8, colors.HexColor("#8a97a8")),
        ("LINEABOVE", (2, 0), (2, 0), 0.8, colors.HexColor("#8a97a8")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#5b6b82")),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(sign)
    story.append(Spacer(1, 10))
    story.append(Paragraph(f"Generated by AI-WELGRADE ({APP_VERSION})",
                           ParagraphStyle("F", parent=body, fontSize=8, textColor=colors.HexColor("#8a97a8"))))

    doc.build(story)
    buffer.seek(0)
    return buffer


def save_cqi(row):
    new_df = pd.DataFrame([row])

    if FEEDBACK_CSV.exists():
        old_df = pd.read_csv(FEEDBACK_CSV)
        all_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        all_df = new_df

    all_df.to_csv(FEEDBACK_CSV, index=False)
    return all_df


# =========================
# Session history (kept only while the browser tab is open)
# =========================

if "history" not in st.session_state:
    st.session_state["history"] = []


def add_to_history(result):
    thumb = result["image"].copy()
    thumb.thumbnail((240, 240))
    st.session_state["history"].append({
        "No.": len(st.session_state["history"]) + 1,
        "Time": result["timestamp"][11:16],
        "Name": result.get("student_name") or "-",
        "Class / Company": result.get("company") or "-",
        "Process": result.get("welding_process") or "-",
        "Project": "P1 Straight bead" if result["project_type"].startswith("Project 1") else "P2 Butt joint",
        "AI class": display_label(result["predicted_class"]),
        "Confidence %": round(result["confidence"], 1),
        "Score": f'{result["total_score"]} / {result["max_mark"]}',
        "Percent %": round(result["percentage"], 1),
        "Model class": display_label(result.get("raw_class", result["predicted_class"])),
        "Instructor verdict": VERDICTS[0],
        "_class": result["predicted_class"],
        "_thumb": image_b64(thumb, 240),
        "_jpeg": base64.b64decode(image_b64(result["image"], 1024)),
    })
    result["history_id"] = len(st.session_state["history"])


VERDICTS = ["Not checked", "AI is correct", "Good Weld", "Moderate Weld", "Bad Weld"]
LABEL_KEYS = {"Good Weld": "good_weld", "Moderate Weld": "moderate_weld", "Bad Weld": "bad_weld"}


def set_verdict(hid):
    if hid:
        st.session_state["history"][hid - 1]["Instructor verdict"] = st.session_state[f"verdict_{hid}"]


def verified_label(row):
    v = row["Instructor verdict"]
    if v == "AI is correct":
        return row["_class"]
    return LABEL_KEYS.get(v)


def retraining_zip():
    """Photos sorted into class folders by the instructor's verdict, ready for retraining the model."""
    import zipfile
    buf = io.BytesIO()
    rows = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for r in st.session_state["history"]:
            label = verified_label(r)
            folder = label if label else "unverified"
            name = f'{folder}/weld_{now_local():%Y%m%d}_{r["No."]:03d}.jpg'
            z.writestr(name, r["_jpeg"])
            rows.append({"file": name, "instructor_label": label or "", "ai_class": r["_class"],
                         "model_class": r["Model class"], "confidence": r["Confidence %"]})
        z.writestr("labels.csv", pd.DataFrame(rows).to_csv(index=False))
    return buf.getvalue()


def history_stats():
    h = st.session_state["history"]
    if not h:
        return None
    counts = {c: sum(1 for r in h if r["_class"] == c) for c in ("good_weld", "moderate_weld", "bad_weld")}
    return {
        "n": len(h),
        "avg_pct": float(np.mean([r["Percent %"] for r in h])),
        "avg_conf": float(np.mean([r["Confidence %"] for r in h])),
        "low": sum(1 for r in h if r["Confidence %"] < 60),
        "counts": counts,
        "trend": [r["Percent %"] for r in h],
        "checked": sum(1 for r in h if verified_label(r)),
        "corrected": sum(1 for r in h if verified_label(r) and verified_label(r) != r["_class"]),
    }


# =========================
# Small UI pieces
# =========================

def stepper(active):
    names = ["Details", "Weld photo", "AI scan", "Result & report"]
    cells = []
    for i, name in enumerate(names, start=1):
        cls = "done" if i < active else ("now" if i == active else "")
        mark = "✓" if i < active else f"0{i}"
        cells.append(f'<div class="{cls}"><i>{mark}</i>{name}</div>')
    show_html(f'<div class="hud steps">{"".join(cells)}</div>')


def panel_heading(num, text):
    show_html(f'<div class="ph"><span>{num}</span>{html.escape(text)}</div>')


def go_to(page_index):
    st.session_state["redirect_page"] = page_index
    st.rerun()


def reset_assessment():
    st.session_state.pop("assessment_result", None)
    st.session_state["student_name"] = ""
    st.session_state["company"] = ""
    st.session_state["welding_process"] = WELDING_PROCESSES[0]
    st.session_state["project_type"] = PROJECT_TYPES[0]
    st.session_state["input_method"] = "Upload Image"
    st.session_state["file_key_counter"] = st.session_state.get("file_key_counter", 0) + 1


def model_status_chip():
    if MODEL_ERROR:
        return '<span class="chip warn"><span class="dot"></span>AI engine offline</span>'
    return '<span class="chip"><span class="dot"></span>AI engine online</span>'


# =========================
# Navigation
# =========================

menu_options = ["Command Center", "Assess Weld", "Dashboard", "Learning Hub", "About", "Feedback", "Lecturer Portal"]
PAGE_KEYS = {"home": 0, "assessment": 1, "dashboard": 2, "learn": 3, "about": 4, "feedback": 5, "lecturer": 6}

# Links such as ?page=assessment&sample=butt_good open a page directly (useful for QR codes and demos)
params = st.query_params
if "query_handled" not in st.session_state:
    st.session_state["query_handled"] = True
    if params.get("sample") in SAMPLES:
        st.session_state["pending_sample"] = params.get("sample")
        st.session_state["redirect_page"] = 1
    elif params.get("verify"):      # sign-in link from a lecturer email
        st.session_state["redirect_page"] = PAGE_KEYS["lecturer"]
    elif params.get("page") in PAGE_KEYS:
        st.session_state["redirect_page"] = PAGE_KEYS[params.get("page")]

if "menu_option" not in st.session_state:
    st.session_state["menu_option"] = 0

manual_index = st.session_state.get("redirect_page", None)
if "redirect_page" in st.session_state:
    del st.session_state["redirect_page"]

logo_path = next((p for p in [APP_DIR / "pbs_logo.png", APP_DIR / "logo_pbs.png", APP_DIR / "logo.png"] if p.exists()), None)

with st.sidebar:
    if logo_path:
        col1, col2, col3 = st.columns([1, 6, 1])
        with col2:
            st.image(str(logo_path), width="stretch")
    show_html(f"""
        <div class="hud side-title">
          <b>AI-WELGRADE</b>
          <div class="tagline">AI-Based Visual Welding Assessment and Rubric Scoring System</div>
          <div style="margin-top:10px">{model_status_chip()}</div>
        </div>
    """)
    # The app keeps its own record of the current page, so in-page buttons ("Open dashboard") and
    # menu clicks always agree.
    if "nav" not in st.session_state:
        st.session_state["nav"] = menu_options[st.session_state["menu_option"]]
    if manual_index is not None:
        st.session_state["nav"] = menu_options[manual_index]

    def _menu_changed(key):
        if st.session_state.get(key) in menu_options:
            st.session_state["nav"] = st.session_state[key]

    option_menu(
        menu_title=None,
        options=menu_options,
        icons=["cpu", "camera", "bar-chart-line", "mortarboard", "info-circle", "chat-square-text", "person-check"],
        default_index=menu_options.index(st.session_state["nav"]),
        key="navigation_menu",
        manual_select=manual_index,
        on_change=_menu_changed,
        styles={
            "container": {"padding": "6px", "background-color": "rgba(10,19,34,.8)", "border-radius": "14px", "border": f"1px solid {LINE}"},
            "icon": {"font-size": "16px", "color": CYAN},
            "nav-link": {"font-size": "14px", "margin": "2px 0", "padding": "6px 14px", "border-radius": "10px", "color": TEXT,
                         "font-family": "Chakra Petch, sans-serif", "letter-spacing": ".06em", "--hover-color": "#11223A"},
            "nav-link-selected": {"background": "linear-gradient(90deg, rgba(59,232,255,.25), rgba(59,232,255,.05))",
                                  "color": "#fff", "font-weight": "700", "border": "1px solid rgba(59,232,255,.5)"},
        },
    )
    page = st.session_state["nav"]
    sidebar_stats_slot = st.empty()  # filled at the end, after this run's assessment is added
    st.caption(f"{APP_VERSION} · for teaching and learning. Your instructor confirms every final mark.")


# =========================
# Command Center (home dashboard)
# =========================

if page == "Command Center":
    hero_bg = asset_b64("example_good.jpg")
    stats = history_stats()
    show_html(f"""
        <div class="hud hero" style="background-image:linear-gradient(100deg, rgba(3,6,12,.97) 0%, rgba(3,6,12,.86) 48%, rgba(3,6,12,.45) 100%), url('data:image/jpeg;base64,{hero_bg}')">
          <div class="beam"></div>
          <div>
            <div style="display:flex;gap:8px;flex-wrap:wrap">{model_status_chip()}<span class="chip">MobileNetV2 · 224 × 224</span><span class="chip">Lite Mode</span></div>
            <div class="t">AI-<span>WELGRADE</span></div>
            <div class="s">Snap a weld. Get an AI-assisted score in seconds.</div>
            <p>Upload or capture a photo of a weld. The AI classifies it as Good, Moderate or Bad, gives a preliminary rubric score with feedback, and creates a PDF report. Your instructor confirms the final mark.</p>
          </div>
          <div class="stat">
            <div><b>≈90%</b><span>less assessment time per specimen</span></div>
            <div><b>4.79 / 5</b><span>mean user rating (40 respondents)</span></div>
            <div><b>2 × Silver</b><span>PERISA 2026 · POLYCCOM 2026</span></div>
          </div>
        </div>
    """)
    st.write("")
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 1.4])
    with c1:
        if st.button("Start assessment", type="primary", width="stretch", icon=":material/photo_camera:"):
            go_to(1)
    with c2:
        if st.button("Try a sample weld", width="stretch", icon=":material/science:"):
            st.session_state["pending_sample"] = "butt_good"
            go_to(1)
    with c3:
        if st.button("Learning hub", width="stretch", icon=":material/school:"):
            go_to(3)

    if MODEL_ERROR:
        st.error("The AI model could not be loaded on this computer, so analysis is switched off. "
                 "The learning pages still work. See **About → Run on localhost** for the fix.", icon=":material/error:")

    section("Session at a glance", "Live figures for this browser session. They reset when you close the tab.", "Dashboard")
    if stats:
        cnt = stats["counts"]
        show_html(f"""
            <div class="hud grid g4">
              <div class="tile kpi"><div class="k">Welds assessed</div><b>{stats["n"]}</b></div>
              <div class="tile kpi"><div class="k">Average score</div><b>{stats["avg_pct"]:.0f}<small>%</small></b></div>
              <div class="tile kpi"><div class="k">Average confidence</div><b>{stats["avg_conf"]:.0f}<small>%</small></b></div>
              <div class="tile kpi"><div class="k arc">Need instructor review</div><b>{stats["low"]}</b><span>confidence below 60%</span></div>
            </div>
            <div class="hud grid g3" style="margin-top:14px">
              <div class="tile kpi" style="border-color:rgba(52,211,153,.4)"><div class="k" style="color:var(--good)">Good weld</div><b>{cnt["good_weld"]}</b></div>
              <div class="tile kpi" style="border-color:rgba(251,191,36,.4)"><div class="k" style="color:var(--mod)">Moderate weld</div><b>{cnt["moderate_weld"]}</b></div>
              <div class="tile kpi" style="border-color:rgba(248,113,113,.4)"><div class="k" style="color:var(--bad)">Bad weld</div><b>{cnt["bad_weld"]}</b></div>
            </div>
        """)
    else:
        show_html("""
            <div class="hud panel brk">
              <div class="k">Standing by</div>
              <div style="font-family:'Big Shoulders Display';font-size:30px;font-weight:800;margin:4px 0 4px">NO WELDS SCANNED YET</div>
              <span style="color:var(--muted)">Run your first assessment, or try a sample weld. Your results, class mix and score trend will appear here and on the Session Dashboard.</span>
            </div>
        """)

    section("How it works", "Four steps, about two minutes per specimen including the photo.", "Workflow")
    steps = [
        ("📷", "Capture", "Take a photo with your phone or webcam, or upload one."),
        ("🧠", "AI scan", "MobileNetV2 checks the bead at 224 × 224 pixels."),
        ("📋", "Score", "Preliminary rubric marks out of 20 or 25, with feedback."),
        ("📄", "Report", "Download a PDF. Your instructor verifies and signs."),
    ]
    show_html('<div class="hud grid g4">' + "".join(
        f'<div class="tile"><span class="n">0{i}</span><div class="ic">{icon}</div><b>{title}</b><span>{text}</span></div>'
        for i, (icon, title, text) in enumerate(steps, start=1)) + "</div>")

    if verify_ui.enabled():
        section("Panduan Penggunaan", None, "Guide")
        verify_ui.guide(show_html)

    section("What the AI looks for", "Real student specimens from Politeknik Banting workshops.", "Classes")
    kinds = [
        ("example_good.jpg", "Good Weld", "good_weld", "Even bead width, smooth regular ripples, little spatter."),
        ("example_moderate.jpg", "Moderate Weld", "moderate_weld", "Acceptable, but with waviness, uneven width or some spatter."),
        ("example_bad.jpg", "Bad Weld", "bad_weld", "Obvious defects: gaps, porosity, undercut or a very irregular bead."),
    ]
    show_html('<div class="hud grid g3">' + "".join(
        f'<div class="kind"><div class="img" style="background-image:url(data:image/jpeg;base64,{asset_b64(img)})">'
        f'<span class="tag" style="color:{display_color(key)}">{title}</span></div><div class="body">{text}</div></div>'
        for img, title, key, text in kinds) + "</div>")

    section("Before you start", None, "Quick tips")
    show_html("""
        <div class="hud grid g3">
          <div class="tip ok"><b>Fill the frame</b> with the weld bead, from the start to the end of the run.</div>
          <div class="tip ok"><b>Even light.</b> No strong glare, flash reflection or deep shadow on the bead.</div>
          <div class="tip ok"><b>Square on</b> to the plate, about 20–30 cm away, in sharp focus.</div>
          <div class="tip no"><b>One specimen</b> per photo. Keep hands, tools and labels out of the picture.</div>
          <div class="tip info"><b>Clean the specimen</b> (remove loose spatter dust) so the bead surface is visible.</div>
          <div class="tip warn"><b>AI score is preliminary.</b> The instructor's verified mark is the final mark.</div>
        </div>
    """)
    show_html('<div class="foot">AI-WELGRADE · Global TVET Synergy: Driving Inclusive Innovation, Engineering the Future</div>')


# =========================
# Assess Weld
# =========================

elif page == "Assess Weld":
    if "file_key_counter" not in st.session_state:
        st.session_state["file_key_counter"] = 0
    if st.session_state.get("welding_process") not in WELDING_PROCESSES:
        st.session_state["welding_process"] = WELDING_PROCESSES[0]

    if MODEL_ERROR:
        st.error("The AI model could not be loaded, so analysis is not available on this computer.", icon=":material/error:")
        with st.expander("Technical detail"):
            st.code(MODEL_ERROR)
        st.info("Check that ONNX Runtime is installed (`pip install -r requirements.txt`) and that "
                "`mig_welding_lite_model.onnx` is in the same folder as app.py. You can still use the live app at "
                f"{APP_URL}", icon=":material/info:")
        st.stop()

    # A sample requested from Home or from a ?sample= link runs straight away
    pending = st.session_state.pop("pending_sample", None)
    if pending:
        sample_name, _, sample_project = SAMPLES[pending]
        st.session_state["project_type"] = sample_project
        st.session_state["input_method"] = "Use a Sample"
        st.session_state["sample_choice"] = pending
        with st.spinner("Scanning sample weld..."):
            res = run_assessment(
                load_sample(pending), st.session_state.get("student_name", "") or "Sample user",
                st.session_state.get("company", ""), st.session_state["welding_process"], sample_project,
                st.session_state.get("defect_sensitive", True))
        st.session_state["assessment_result"] = res
        add_to_history(res)

    result = st.session_state.get("assessment_result")

    col_head, col_reset = st.columns([3, 1], vertical_alignment="bottom")
    with col_head:
        show_html('<div class="hud"><div class="k">Module 02</div><div class="sec" style="margin-top:4px"><b>Weld assessment</b><i></i></div></div>')
    with col_reset:
        if st.button("Reset form", width="stretch", icon=":material/restart_alt:"):
            reset_assessment()
            st.rerun()

    student_name = st.session_state.get("student_name", "")
    image_ready = False
    progress_slot = st.empty()

    left, right = st.columns([1, 1.15], gap="medium")
    with left:
        with st.container(border=True):
            panel_heading("01", "Your details")
            student_name = st.text_input("Student / User Name", key="student_name", placeholder="e.g. Ali bin Abu")
            company = st.text_input("Company / Class", key="company", placeholder="e.g. DKM 3A")
            welding_process = st.selectbox("Welding Process", WELDING_PROCESSES, key="welding_process",
                                           help="The current AI model was trained on MIG (GMAW) specimens.")
            project_type = st.radio(
                "Welding Project Type",
                PROJECT_TYPES,
                key="project_type",
                captions=["4 criteria, marked out of 20", "5 criteria (adds Misalignment), marked out of 25"],
            )

    with right:
        with st.container(border=True):
            panel_heading("02", "Weld photo")
            input_method = st.radio(
                "Choose image input method",
                ["Upload Image", "Capture Image", "Use a Sample"],
                horizontal=True,
                key="input_method"
            )

            image = None
            if input_method == "Upload Image":
                image_file = st.file_uploader(
                    "Upload welding image",
                    type=["jpg", "jpeg", "png"],
                    help="Upload a clear welding image with proper lighting and visible weld bead.",
                    key=f"uploaded_file_{st.session_state['file_key_counter']}"
                )
                if image_file is not None:
                    image = Image.open(image_file).convert("RGB")
            elif input_method == "Capture Image":
                image_file = st.camera_input(
                    "Capture welding image",
                    key=f"camera_file_{st.session_state['file_key_counter']}"
                )
                if image_file is not None:
                    image = Image.open(image_file).convert("RGB")
            else:
                choice = st.selectbox("Sample weld", list(SAMPLES.keys()),
                                      format_func=lambda k: SAMPLES[k][0], key="sample_choice")
                image = load_sample(choice)

            image_ready = image is not None
            if image_ready:
                pc, qc = st.columns([1.1, 1])
                with pc:
                    show_html(f"""
                        <div class="scan"><img src="data:image/jpeg;base64,{image_b64(image, 700)}" alt="Weld photo preview">
                        <div class="grid-o"></div><div class="beam"></div><span class="lbl chip">Preview</span></div>
                    """)
                with qc:
                    show_html('<div class="k" style="margin-bottom:6px">Photo check</div>' + "".join(
                        f'<div class="tip {kind}"><b>{t}</b><br>{m}</div>' for kind, t, m in photo_check(image)))
            else:
                show_html("""
                    <div class="tip info"><b>Fill the frame</b> with the bead · <b>even light</b> · <b>square on</b>, 20–30 cm away · <b>one specimen</b> per photo.</div>
                """)

        defect_sensitive = st.toggle(
            "Defect-sensitive mode (recommended)", value=True, key="defect_sensitive",
            help="Checks 6 views of the photo and reports Bad or Moderate when the defect evidence is strong, "
                 "even if Good scores slightly higher. Reduces bad welds being passed as good.")
        if st.button("Run AI analysis", type="primary", icon=":material/radar:", disabled=not image_ready, width="stretch"):
            with st.spinner("Scanning weld bead from 6 views..."):
                res = run_assessment(image, student_name, company, welding_process, project_type, defect_sensitive)
            st.session_state["assessment_result"] = res
            add_to_history(res)
            st.rerun()

    if result is not None:
        active = 4
    elif image_ready:
        active = 3
    elif student_name.strip():
        active = 2
    else:
        active = 1
    with progress_slot.container():
        stepper(active)

    if result is not None:
        cls = result["predicted_class"]
        colour = display_color(cls)
        conf = result["confidence"]

        section("Result & rubric score", html.escape(
            f'{result.get("student_name") or "-"} · {result.get("company") or "-"} · {result["welding_process"]} · {result["project_type"]} · {result["timestamp"]}'),
            "Module 03 · Output")

        img_col, res_col = st.columns([1, 1.25], gap="large")
        with img_col:
            show_html(f"""
                <div class="scan"><img src="data:image/jpeg;base64,{image_b64(result["marked_image"] if result.get("marked_image") is not None else result["image"])}" alt="Assessed weld image with suspect areas marked">
                <div class="grid-o"></div><div class="beam"></div><span class="lbl chip">{"Defects found & marked" if result.get("defect_types") else "Suspect areas marked" if result.get("suspect_boxes") else "Assessed image"}</span>
                <span class="res" style="background:{colour}">{display_label(cls)}</span></div>
            """)
            if result.get("defect_types"):
                st.caption(f'Red boxes 1–{len(result["defect_types"])}: visual defects the defect-type finder recognised, '
                           f'with how sure it is. Found: {detected_summary(result)}. Confirm each one on the real weld.')
            elif result.get("suspect_boxes"):
                st.caption(f'Red boxes 1–{len(result["suspect_boxes"])}: areas where the defect checker found defect-like features, '
                           "strongest first. Inspect them closely; they are not confirmed defect locations.")
            probs_sorted = sorted(result["probabilities"].items(), key=lambda kv: -kv[1])
            show_html(f"""
                <div class="log" style="margin-top:12px">
                  <b>&gt;</b> image received · {result["image"].size[0]} × {result["image"].size[1]} px<br>
                  <b>&gt;</b> {result.get("n_views", 1)} views · 224 × 224 · RGB<br>
                  <b>&gt;</b> MobileNetV2 inference · 3 classes · views agree {result.get("agreement", 1)}/{result.get("n_views", 1)}<br>
                  <b>&gt;</b> model top class {display_label(result.get("raw_class", cls))}<br>
                  {f'<b>&gt;</b> defect checker · bad {result["guard_p_bad"]:.1f}% · combined defect score {result["fused_score"]:.0f}/100<br>' if result.get("guard_p_bad") is not None else ""}
                  {f'<b>&gt;</b> defect-type finder · {html.escape(detected_summary(result))}<br>' if result.get("defect_types") else ""}
                  {f'<b>&gt;</b> suspect areas marked · {len(result["suspect_boxes"])}<br>' if result.get("suspect_boxes") else ""}
                  <b>&gt;</b> final class <em>{display_label(cls)}</em> · {conf:.2f}%{" · defect-sensitive" if result.get("defect_sensitive") else ""}<br>
                  <b>&gt;</b> rubric · {len(result["scores"])} criteria · {result["total_score"]} / {result["max_mark"]}<br>
                  <b>&gt;</b> status · {result["confidence_status"].lower()} · instructor check required
                </div>
            """)
        with res_col:
            show_html(f"""
                <div class="panel hot brk">
                  <div class="verdict">
                    {gauge_svg(conf, colour, "confidence")}
                    <div>
                      <div class="k">AI classification</div>
                      <div class="t" style="color:{colour};text-shadow:0 0 22px {colour}55">{display_label(cls)}</div>
                      <div class="m">{html.escape(result["feedback"]["feedback"])}</div>
                      <div style="margin-top:10px"><span class="pill" style="background:{colour}">{result["confidence_status"]}</span></div>
                    </div>
                  </div>
                  {f'<div class="tip warn" style="margin:14px 0 0"><b>Defect-sensitive check:</b> {html.escape(result["decision_note"])}</div>' if result.get("decision_note") else ""}
                </div>
            """)
            rows = "".join(
                f'<div class="row" title="{html.escape(CRITERIA_GUIDE.get(name, ""))}"><span>{html.escape(name)}</span><div class="seg">'
                + "".join(f'<i class="{"f" if i < score else ""}"></i>' for i in range(5))
                + f'</div><span class="v">{score} / 5</span></div>'
                for name, score in result["scores"].items())
            show_html(f"""
                <div class="hud panel" style="margin-top:14px">
                  <div class="score">
                    <div><div class="k">Preliminary rubric score</div><div class="big">{result["total_score"]}<small> / {result["max_mark"]}</small></div></div>
                    <div class="pct">{result["percentage"]:.0f}%</div>
                  </div>
                  <div class="rows">{rows}</div>
                  <div class="note" style="margin:10px 0 0">Criterion marks are estimated from the overall AI classification. Hover a criterion to see what it means.</div>
                </div>
            """)

        prob_col, fb_col = st.columns(2, gap="medium")
        with prob_col:
            bars = "".join(
                f'<div class="row"><span>{display_label(k)}</span><div class="track">'
                f'<i style="width:{max(v, 1.5):.1f}%;background:{display_color(k)};box-shadow:0 0 10px {display_color(k)}88"></i></div>'
                f'<span class="v">{v:.1f}%</span></div>' for k, v in probs_sorted)
            show_html(f"""
                <div class="hud panel" style="margin-top:14px;height:100%">
                  <div class="k" style="margin-bottom:10px">How sure is the AI? · class probability</div>
                  <div class="rows">{bars}</div>
                  {f'<div class="k" style="margin:14px 0 8px">Defect checker · 2nd model</div><div class="row"><span>Bad / defect</span><div class="track"><i style="width:{max(result["guard_p_bad"], 1.5):.1f}%;background:#F87171"></i></div><span class="v">{result["guard_p_bad"]:.1f}%</span></div>' if result.get("guard_p_bad") is not None else ""}
                  <div class="note" style="margin:12px 0 0">High ≥ 80% · Moderate 60–79% · Low &lt; 60% (instructor review strongly required).</div>
                </div>
            """)
        with fb_col:
            keep = "Keep doing" if cls == "good_weld" else "Improve next"
            box = "ok" if cls == "good_weld" else "info"
            show_html(f"""
                <div class="hud panel" style="margin-top:14px;height:100%">
                  <div class="k" style="margin-bottom:10px">Feedback</div>
                  <div style="color:#C8D6E6;margin-bottom:8px">{html.escape(result["feedback"]["summary"])}</div>
                  <div class="tip {box}"><b>{keep}:</b> {html.escape(result["feedback"]["improvement"])}</div>
                  <div class="tip warn"><b>Instructor check required</b> before the mark is final.</div>
                </div>
            """)

        if result.get("defect_guide"):
            st.write("")
            cards = "".join(
                f'<div class="tile"><b>{n}</b><span>{what}</span><ul><li><b style="display:inline;font-size:14px;color:var(--arc2)">Likely cause:</b> {cause}</li>'
                f'<li><b style="display:inline;font-size:14px;color:var(--good)">Fix:</b> {fix}</li></ul></div>'
                for n, what, cause, fix in result["defect_guide"])
            show_html(f'<div class="hud"><div class="k" style="margin-bottom:6px">Visual defect guide · check the marked areas for these</div>'
                      f'<div class="grid g2">{cards}</div></div>')
        st.write("")
        with st.container(border=True):
            panel_heading("03", "Instructor verification")
            hid = result.get("history_id")
            st.radio(
                "Is the AI class correct? Your answer is saved in the dashboard and in the retraining pack.",
                VERDICTS, horizontal=True, key=f"verdict_{hid}",
                index=VERDICTS.index(st.session_state["history"][hid - 1]["Instructor verdict"]) if hid else 0,
                on_change=set_verdict, args=(hid,),
            )
            st.caption("Corrected photos are the most valuable data for retraining the model. Download them from the Dashboard.")

        if verify_ui.enabled():
            st.write("")
            with st.container(border=True):
                panel_heading("04", "Pengesahan pensyarah (pilihan)")
                verify_ui.student_form(result, APP_VERSION)

        st.write("")
        if conf < 60:
            st.error("Low confidence result. Instructor review is strongly required.", icon=":material/error:")
        elif conf < 80:
            st.warning("Moderate confidence result. Instructor review is recommended.", icon=":material/warning:")
        else:
            st.success("Prediction confidence is relatively high. Instructor verification is still required for final marking.", icon=":material/verified:")

        pdf_bytes = create_pdf_report(result).getvalue()
        if os.environ.get("AIW_TEST_PDF"):  # automated test only: keep a copy of the report
            Path(os.environ["AIW_TEST_PDF"]).write_bytes(pdf_bytes)
        d1, d2, d3, d4 = st.columns([1.2, 1.2, 1.2, 1.2])
        with d1:
            st.download_button(
                label="PDF report",
                data=pdf_bytes,
                file_name=f"AI_Welgrade_Report_{result['timestamp'].replace(':', '').replace(' ', '_')}.pdf",
                mime="application/pdf",
                type="primary",
                icon=":material/download:",
                width="stretch",
            )
        with d2:
            if st.button("Assess another weld", icon=":material/add_a_photo:", width="stretch"):
                st.session_state.pop("assessment_result", None)
                st.session_state["file_key_counter"] += 1
                st.rerun()
        with d3:
            if st.button("Open dashboard", icon=":material/monitoring:", width="stretch"):
                go_to(2)
        with d4:
            if st.button("How to improve", icon=":material/school:", width="stretch"):
                go_to(3)


# =========================
# Session Dashboard
# =========================

elif page == "Dashboard":
    show_html('<div class="hud"><div class="k">Module 04</div><div class="sec" style="margin-top:4px"><b>Session dashboard</b><i></i></div>'
              '<div class="note">Every weld assessed in this browser session. Nothing is stored on a server unless you send a result for lecturer verification; download the table before you close the tab.</div></div>')
    stats = history_stats()
    if not stats:
        show_html("""
            <div class="hud panel brk"><div class="k">No data yet</div>
            <div style="font-family:'Big Shoulders Display';font-size:30px;font-weight:800;margin:4px 0">RUN AN ASSESSMENT TO FILL THIS DASHBOARD</div>
            <span style="color:var(--muted)">Class mix, score trend, confidence and a full table of results will appear here.</span></div>
        """)
        st.write("")
        if st.button("Start assessment", type="primary", icon=":material/photo_camera:"):
            go_to(1)
    else:
        cnt = stats["counts"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Welds assessed", stats["n"])
        m2.metric("Average score", f'{stats["avg_pct"]:.1f}%')
        m3.metric("Average confidence", f'{stats["avg_conf"]:.1f}%')
        m4.metric("Need instructor review", stats["low"], help="Results with confidence below 60%")

        a, b = st.columns([1, 1.4], gap="medium")
        with a:
            total = max(stats["n"], 1)
            mix = "".join(
                f'<div class="row"><span>{display_label(k)}</span><div class="track"><i style="width:{cnt[k] / total * 100:.1f}%;background:{display_color(k)};box-shadow:0 0 10px {display_color(k)}88"></i></div>'
                f'<span class="v">{cnt[k]}</span></div>' for k in ("good_weld", "moderate_weld", "bad_weld"))
            pass_rate = (cnt["good_weld"] + cnt["moderate_weld"]) / total * 100
            show_html(f"""
                <div class="hud panel" style="height:100%"><div class="k" style="margin-bottom:12px">Class mix</div><div class="rows">{mix}</div>
                <div class="score" style="margin-top:18px"><div><div class="k">Visually acceptable</div><div class="big" style="font-size:52px">{pass_rate:.0f}<small>%</small></div></div></div>
                <div class="note" style="margin:0">Good + Moderate as a share of all welds assessed.</div></div>
            """)
        with b:
            show_html(f"""
                <div class="hud panel" style="height:100%"><div class="k" style="margin-bottom:6px">Score trend · percent per assessment</div>
                {sparkline_svg(stats["trend"])}
                <div class="note" style="margin:6px 0 0">Use it to see whether practice is improving across a class session.</div></div>
            """)

        section("Results", None, "Log")
        thumbs = "".join(
            f'<div class="kind"><div class="img" style="height:110px;background-image:url(data:image/jpeg;base64,{r["_thumb"]})">'
            f'<span class="tag" style="color:{display_color(r["_class"])}">#{r["No."]} · {r["AI class"]}</span></div>'
            f'<div class="body"><b style="color:var(--text)">{html.escape(str(r["Name"]))}</b><br>{r["Score"]} · {r["Confidence %"]}% conf · {r["Time"]}</div></div>'
            for r in reversed(st.session_state["history"][-8:]))
        show_html(f'<div class="hud grid g4">{thumbs}</div>')
        st.write("")
        df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in st.session_state["history"]])
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption(f'Instructor-checked: {stats["checked"]} of {stats["n"]} · corrected by instructor: {stats["corrected"]}. '
                   "The retraining pack sorts photos into class folders by the instructor's verdict.")
        c1, c3, c2 = st.columns([1.2, 1.4, 1.2])
        with c1:
            st.download_button("Download table (CSV)", df.to_csv(index=False).encode("utf-8"),
                               file_name=f"AI_Welgrade_session_{now_local():%Y%m%d_%H%M}.csv",
                               mime="text/csv", type="primary", icon=":material/table_view:", width="stretch")
        with c3:
            st.download_button("Retraining pack (ZIP)", retraining_zip(),
                               file_name=f"AI_Welgrade_retraining_{now_local():%Y%m%d_%H%M}.zip",
                               mime="application/zip", icon=":material/model_training:", width="stretch")
        with c2:
            if st.button("Clear session", icon=":material/delete_sweep:", width="stretch"):
                st.session_state["history"] = []
                st.rerun()


# =========================
# Learning Hub
# =========================

elif page == "Learning Hub":
    show_html('<div class="hud"><div class="k">Module 05</div><div class="sec" style="margin-top:4px"><b>Learning hub</b><i></i></div>'
              '<div class="note">Understand your score and what to practise next.</div></div>')
    t1, t2, t3, t4, t5 = st.tabs(["Rubric guide", "Common defects", "Photo guide", "Confidence & AI", "Standards"])

    with t1:
        rows = "".join(
            f'<tr><td><b>{name}</b></td><td>{desc}</td><td>{"Project 2 only" if name == "Misalignment" else "Projects 1 &amp; 2"}</td></tr>'
            for name, desc in CRITERIA_GUIDE.items())
        show_html(f"""
            <div class="hud panel"><table class="tbl"><tr><th>Criterion</th><th>What it means</th><th>Used in</th></tr>{rows}</table></div>
        """)
        st.write("")
        show_html("""
            <div class="hud grid g2">
              <div class="tile"><b>Project 1 · Straight bead / start-stop</b><span>4 criteria × 5 marks = <em class="hl">20 marks</em>.
              Complete Weld, Defects, Weld Waviness and Travel Speed.</span></div>
              <div class="tile"><b>Project 2 · Butt joint</b><span>5 criteria × 5 marks = <em class="hl">25 marks</em>.
              Adds Misalignment of the two plates.</span></div>
            </div>
        """)
        st.write("")
        base = [
            ("Good Weld", "good_weld", "5 · 4 · 4 · 4 · 4", "Defects, Waviness and Travel Speed rise to 5 when confidence ≥ 85%."),
            ("Moderate Weld", "moderate_weld", "4 · 3 · 3 · 3 · 3", "Defects and Waviness drop to 2 when confidence < 65%."),
            ("Bad Weld", "bad_weld", "2 · 1 · 2 · 2 · 2", "Travel Speed drops to 1 when confidence ≥ 80%."),
        ]
        rows = "".join(
            f'<tr><td><span class="pill" style="background:{display_color(k)}">{n}</span></td><td><b>{m}</b></td><td>{r}</td></tr>'
            for n, k, m, r in base)
        show_html(f"""
            <div class="hud panel"><div class="k" style="margin-bottom:8px">How the preliminary marks are set</div>
            <table class="tbl"><tr><th>AI class</th><th>Base marks (Complete · Defects · Waviness · Speed · Alignment)</th><th>Confidence adjustment</th></tr>{rows}</table></div>
        """)

    with t2:
        cards = "".join(
            f'<div class="tile"><b>{n}</b><span>{what}</span><ul><li><b style="display:inline;font-size:14px;color:var(--arc2)">Likely cause:</b> {cause}</li>'
            f'<li><b style="display:inline;font-size:14px;color:var(--good)">Fix:</b> {fix}</li></ul></div>'
            for n, what, cause, fix in DEFECTS)
        show_html(f'<div class="hud grid g2">{cards}</div>')
        st.caption("General GMAW (MIG) practice guidance. Always follow your instructor and the welding procedure specification (WPS) for your task.")

    with t3:
        g1, g2 = st.columns([1, 1.2], gap="medium")
        with g1:
            show_html(f"""
                <div class="scan"><img src="data:image/jpeg;base64,{asset_b64('sample_butt_good.jpg')}" alt="A well-framed butt joint photo">
                <div class="grid-o"></div><span class="lbl chip">Good example</span></div>
            """)
        with g2:
            show_html("""
                <div class="hud">
                <div class="tip ok"><b>Do</b> fill the frame with the whole bead, from start to crater.</div>
                <div class="tip ok"><b>Do</b> use even daylight or a workshop lamp from the side.</div>
                <div class="tip ok"><b>Do</b> hold the phone square to the plate, 20–30 cm away, and tap to focus.</div>
                <div class="tip ok"><b>Do</b> let the specimen cool and brush off loose dust first.</div>
                <div class="tip no"><b>Don't</b> use flash straight on a shiny bead; it hides the surface.</div>
                <div class="tip no"><b>Don't</b> put two specimens, hands, gloves or tools in one photo.</div>
                <div class="tip no"><b>Don't</b> crop so tight that the start or stop of the bead is cut off.</div>
                <div class="tip info">The app checks brightness, contrast and sharpness of each photo before you run the analysis.</div>
                </div>
            """)

    with t4:
        show_html("""
            <div class="hud grid g3">
              <div class="tile" style="border-color:rgba(52,211,153,.45)"><b style="color:var(--good)">High · 80% and above</b><span>The AI is relatively sure. The instructor still verifies before the mark is final.</span></div>
              <div class="tile" style="border-color:rgba(251,191,36,.45)"><b style="color:var(--mod)">Moderate · 60–79%</b><span>Usable, but instructor review is recommended. Retaking the photo can help.</span></div>
              <div class="tile" style="border-color:rgba(248,113,113,.45)"><b style="color:var(--bad)">Low · below 60%</b><span>Instructor review is strongly required. Check the photo quality and try again.</span></div>
            </div>
        """)
        st.write("")
        show_html("""
            <div class="hud panel"><div class="k" style="margin-bottom:8px">Inside the AI</div>
            <div class="grid g5">
              <div class="tile"><b>1 · Photo</b><span>Phone camera, webcam or file.</span></div>
              <div class="tile"><b>2 · 6 views</b><span>Full frame and two centre crops, each mirrored, at 224 × 224 px.</span></div>
              <div class="tile"><b>3 · Four models</b><span>PBS specimen model (Good/Moderate/Bad), a defect checker for the grade, plus a defect gate and a defect-type finder trained on 14 public weld datasets (45,100 labelled images, 3,557 unique photos). They find the weld bead, then name and mark porosity, spatter, undercut, burn-through, crack, cold lap and uneven bead.</span></div>
              <div class="tile"><b>4 · Decision</b><span>Averaged probabilities; defect-sensitive check guards against passing bad welds.</span></div>
              <div class="tile"><b>5 · Rubric</b><span>Preliminary marks from class and confidence.</span></div>
            </div></div>
        """)
        st.write("")
        show_html("""
            <div class="hud limit"><b>What the AI cannot see.</b> AI-WELGRADE performs external visual image classification only.
            It does not assess internal penetration, internal fusion, metallurgical properties or actual weld strength.
            The score is an AI-assisted preliminary score and must not replace instructor judgement, physical measurement,
            destructive testing or non-destructive testing.</div>
        """)

    with t5:
        rows = "".join(f'<tr><td><b>{c}</b></td><td>{t}</td><td>{w}</td></tr>' for c, t, w in STANDARDS)
        show_html(f"""
            <div class="hud panel"><table class="tbl"><tr><th>Standard</th><th>Title</th><th>Why it matters for visual assessment</th></tr>{rows}</table></div>
        """)
        st.caption("Listed for further learning. AI-WELGRADE is a teaching aid and does not certify compliance with any standard.")


# =========================
# About
# =========================

elif page == "About":
    show_html('<div class="hud"><div class="k">Module 06</div><div class="sec" style="margin-top:4px"><b>About AI-WELGRADE</b><i></i></div></div>')
    st.write(
        "AI-WELGRADE is a Lite Mode prototype for AI-assisted visual welding assessment. "
        "It analyses welding images and provides visual classification, preliminary rubric scoring and feedback, "
        "so that TVET instructors spend less time on routine visual marking and students get feedback straight away."
    )

    section("Innovation impact", None, "Why it matters")
    show_html("""
        <div class="hud grid g4">
          <div class="tile kpi"><div class="k">Time saved</div><b>≈90%</b><span>20–30 min down to 2–3 min per specimen</span></div>
          <div class="tile kpi"><div class="k">User rating</div><b>4.79<small> / 5</small></b><span>40 respondents: students, lecturers, others</span></div>
          <div class="tile kpi"><div class="k">Recognition</div><b>2× Silver</b><span>PERISA 2026 · POLYCCOM 2026</span></div>
          <div class="tile kpi"><div class="k">Cost to use</div><b>RM 0</b><span>runs in any browser; no special hardware</span></div>
        </div>
    """)

    section("Global TVET Synergy", "How the app answers the CITEC 2027 theme.", "Theme alignment")
    show_html("""
        <div class="hud grid g4">
          <div class="tile"><div class="ic">🌐</div><b>Inclusive</b><span>Works on any phone or laptop browser. No installation or paid licence for students.</span></div>
          <div class="tile"><div class="ic">⚙️</div><b>Engineering the future</b><span>Brings computer vision into the TVET welding workshop.</span></div>
          <div class="tile"><div class="ic">🧑‍🏫</div><b>Responsible AI</b><span>Human in the loop: every AI mark is preliminary until an instructor verifies it.</span></div>
          <div class="tile"><div class="ic">🍃</div><b>Paperless</b><span>Digital PDF reports and session records replace paper marking sheets.</span></div>
        </div>
    """)

    section("Model information", None, "System")
    show_html(f"""
        <div class="hud panel"><table class="tbl">
          <tr><th>Item</th><th>Detail</th></tr>
          <tr><td><b>Model type</b></td><td>MobileNetV2 transfer learning</td></tr>
          <tr><td><b>Classification classes</b></td><td>{", ".join(display_label(c) for c in class_names)}</td></tr>
          <tr><td><b>Input size</b></td><td>224 × 224 pixels, RGB</td></tr>
          <tr><td><b>Mode</b></td><td>Lite Mode visual classification</td></tr>
          <tr><td><b>Engine status</b></td><td>{"Online" if not MODEL_ERROR else "Offline: " + html.escape(MODEL_ERROR[:160])}</td></tr>
          <tr><td><b>Defect checker (grade)</b></td><td>{"Online" if guard is not None else "Offline"} · MobileNetV2, good vs bad, used in the overall grade</td></tr>
          <tr><td><b>Retrained &#39;bad&#39; detector (v3.3)</b></td><td>{"Online" if bad_head is not None else "Offline"} · grading layer retrained on the laptop from PBS lecturer-graded coupons (photos never uploaded); reports Bad when it is at least 70% sure. Fair test, one coupon left out at a time, 55 PBS photos: 43/55 correct grades (78%) vs 40/55 (73%) without it. Retested on 21 Dec 2026 with 38 more lecturer-graded photos (newest grade kept): 58/79 (73%), 44 different welds</td></tr>
          <tr><td><b>Defect gate (marks)</b></td><td>{"Online" if gate is not None else "Offline"} · EfficientNetV2-B0, defect vs no defect, test accuracy {GATE_CFG.get("test_accuracy", 0) * 100:.1f}% on {GATE_CFG.get("test_images", 0):,} unseen photo crops from public datasets (not PBS workshop photos)</td></tr>
          <tr><td><b>Defect-type finder</b></td><td>{"Online" if types_model is not None else "Offline"} · EfficientNetV2-B0, 8 classes (no defect, porosity, spatter, undercut, burn-through, crack, lack of fusion / cold lap, uneven bead / humping), test accuracy {TYPES_CFG.get("test_accuracy", 0) * 100:.1f}% on {TYPES_CFG.get("test_images", 0):,} unseen photo crops from public datasets (not PBS workshop photos)</td></tr>
          <tr><td><b>Lecturer-trained marker (v4.0.4)</b></td><td>{"Online" if marks_head is not None else "Offline"} · layer on the type finder retrained on PBS lecturers&#39; red-box marks (spatter, lack of fusion, uneven bead, undercut) + a spatter-spot finder for round spatter balls beside the bead. On a weld graded Good only the clearest spatter is marked (at most 2). Fair test on 64 workshop photos (103 lecturer boxes), tested welds left out of training: finds 56 of 103 boxes (v4.0.3: 44); 1 false mark on 13 photos where the lecturer rejected the marks or graded a clean weld (v4.0.3: 11)</td></tr>
          <tr><td><b>Where marks go</b></td><td>The weld bead is found first; only the bead and its toes are scanned</td></tr>
          <tr><td><b>Version</b></td><td>{APP_VERSION}</td></tr>
        </table></div>
    """)
    st.caption(
        "Training data credits: " + TYPES_CFG.get("attribution", "Roboflow Universe weld datasets (CC BY 4.0) and "
        "Welding Defect - Object Detection (sukmaadhiwijaya, CC0)") + ". The datasets are not included in this app; "
        "only the trained models are. Photos were de-duplicated and split by photo, so test figures come from photos "
        "the models never saw. The defect-type finder cannot yet recognise crater or misalignment, and it misses "
        "about 4 in 10 undercuts.")

    section("Important limitation", None, "Read before use")
    show_html("""
        <div class="hud limit">
        This system performs <b>external visual image classification only</b>. It does not assess internal penetration,
        internal fusion, metallurgical properties or actual weld strength.<br><br>
        The generated rubric score is an AI-assisted preliminary score and must not replace instructor judgement,
        physical measurement, destructive testing or non-destructive testing.<br><br>
        The image overlays in this app are visual effects only. They do not indicate confirmed defect locations.
        </div>
    """)

    section("Run on localhost", None, "Setup")
    st.code("pip install -r requirements.txt\nstreamlit run app.py\n# then open http://localhost:8501", language="bash")
    st.caption("On Windows you can also double-click run_localhost.bat in this folder.")


# =========================
# CQI Feedback
# =========================

elif page == "Lecturer Portal":
    verify_ui.lecturer_page(show_html)


elif page == "Feedback":
    show_html('<div class="hud"><div class="k">Module 07 · CQI</div><div class="sec" style="margin-top:4px"><b>Feedback</b><i></i></div>'
              '<div class="note">Please complete the evaluation form below. Your feedback is used for Continuous Quality Improvement (CQI) of AI-WELGRADE.</div></div>')
    st.link_button(
        "Having trouble loading the form? Open it in a new tab ↗",
        FORM_URL + "?usp=header",
        width="stretch"
    )
    st.markdown(
        """
        <style>
        iframe[data-testid="stIFrame"] { border-radius: 14px; border: 1px solid #1B2B44; filter: invert(0.92) hue-rotate(180deg); }
        </style>
        """,
        unsafe_allow_html=True,
    )
    components.iframe(FORM_URL + "?embedded=true", height=900, scrolling=True)


# =========================
# Sidebar session figures (drawn last so they include this run's result)
# =========================

_s = history_stats()
with sidebar_stats_slot.container():
    show_html(f"""
        <div class="hud mini">
          <div><b>{_s["n"] if _s else 0}</b><span>Assessed</span></div>
          <div><b>{f'{_s["avg_pct"]:.0f}%' if _s else "–"}</b><span>Avg score</span></div>
        </div>
    """)
