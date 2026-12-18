import io
import json
import os
import sqlite3
import tempfile
import uuid
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from tracker import Settings, hms, process_video

# -----------------------------------------------------------------------------
# Page Config (No Sidebar — Full-width clean SaaS layout)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Garment Worker Tracking · AI Analytics",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# Colors & Defaults
# -----------------------------------------------------------------------------
GREEN, AMBER, RED, BLUE, VIOLET, PINK = (
    "#10b981",
    "#f59e0b",
    "#ef4444",
    "#6366f1",
    "#8b5cf6",
    "#ec4899",
)
COL = {"High": GREEN, "Medium": AMBER, "Low": RED}

MODEL_LIST = [
    "yolo11n-pose.pt",
    "yolo11s-pose.pt",
    "yolo11m-pose.pt",
    "yolo11l-pose.pt",
]

DEFAULT_SETTINGS = {
    "model_name": "yolo11m-pose.pt",
    "conf": 0.35,
    "imgsz": 960,
    "stride": 1,
    "move_thresh": 0.006,
    "window_sec": 1.0,
    "min_seen": 2.0,
    "hi": 80,
    "lo": 50,
}

# -----------------------------------------------------------------------------
# Persistent SQLite History Store
# -----------------------------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history.db")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS analyses (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL,
            total_workers INTEGER NOT NULL,
            avg_working_pct REAL NOT NULL,
            duration_sec REAL NOT NULL,
            report_json TEXT NOT NULL,
            frame0_blob BLOB,
            merges_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def save_analysis(filename: str, report: dict, frame0_bytes: bytes | None, merges: list):
    aid = f"ANL-{uuid.uuid4().hex[:8].upper()}"
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    people = report.get("people", [])
    tot_p = sum(p["present_time_sec"] for p in people)
    tot_w = sum(p["working_time_sec"] for p in people)
    avg_pct = round(100 * tot_w / max(tot_p, 1e-6), 1)
    dur = float(report.get("video", {}).get("duration_sec", 0.0))

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO analyses (id, filename, created_at, status, total_workers, avg_working_pct, duration_sec, report_json, frame0_blob, merges_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            aid,
            filename,
            created_at,
            "Completed",
            len(people),
            avg_pct,
            dur,
            json.dumps(report, ensure_ascii=False),
            frame0_bytes,
            json.dumps(merges),
        ),
    )
    conn.commit()
    conn.close()
    return aid


def list_analyses():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, filename, created_at, status, total_workers, avg_working_pct, duration_sec FROM analyses ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def load_analysis(aid: str):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM analyses WHERE id = ?", (aid,)).fetchone()
    conn.close()
    if not row:
        return None
    return {
        "id": row["id"],
        "filename": row["filename"],
        "created_at": row["created_at"],
        "report": json.loads(row["report_json"]),
        "frame0": row["frame0_blob"],
        "merges": json.loads(row["merges_json"] or "[]"),
    }


def update_analysis_merges(aid: str, merges: list):
    if not aid:
        return
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE analyses SET merges_json = ? WHERE id = ?", (json.dumps(merges), aid))
    conn.commit()
    conn.close()


def delete_analysis(aid: str):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM analyses WHERE id = ?", (aid,))
    conn.commit()
    conn.close()


init_db()

# -----------------------------------------------------------------------------
# Session State Defaults
# -----------------------------------------------------------------------------
st.session_state.setdefault("page", "Overview")
st.session_state.setdefault("cfg", dict(DEFAULT_SETTINGS))
st.session_state.setdefault("merges", [])
st.session_state.setdefault("current_id", None)
st.session_state.setdefault("current_filename", None)
st.session_state.setdefault("confirm_delete_id", None)

# -----------------------------------------------------------------------------
# Global CSS — Clean Dark SaaS UI, Unified Upload Box & AI Loader Animation
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: #0a0e1a;
    color: #f8fafc;
}

/* Hide Sidebar Completely */
section[data-testid="stSidebar"],
button[data-testid="collapsedControl"] {
    display: none !important;
}

/* Fix Streamlit Default Top Header Overlay */
header[data-testid="stHeader"] {
    background: #0a0e1a !important;
    height: 2.5rem !important;
}

/* Increased padding-top so top buttons never get cut off */
.block-container {
    padding-top: 3.8rem !important;
    padding-bottom: 3rem !important;
    max-width: 1320px !important;
}

/* Top Badge */
.top-badge-green {
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #34d399;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 7px;
}
.dot-green {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 8px rgba(16, 185, 129, 0.8);
}

/* Hero Banner */
.hero-card {
    background: linear-gradient(115deg, #5b50f6 0%, #8b3ff2 52%, #f159a8 100%);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 20px;
    padding: 24px 30px;
    margin-bottom: 16px;
    box-shadow: 0 18px 45px rgba(99, 102, 241, 0.25);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 16px;
}
.hero-left {
    display: flex;
    align-items: center;
    gap: 14px;
}
.hero-icon-box {
    width: 46px; height: 46px;
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.28);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem;
}
.hero-title {
    margin: 0;
    font-size: 1.8rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #ffffff;
}
.hero-sub {
    margin: 4px 0 0;
    font-size: 0.9rem;
    color: rgba(255, 255, 255, 0.9);
}
.hero-pill {
    background: rgba(15, 23, 42, 0.28);
    border: 1px solid rgba(255, 255, 255, 0.28);
    backdrop-filter: blur(8px);
    color: #fff;
    padding: 8px 16px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 8px;
}

/* ALL Buttons — Crisp, High-Contrast, Easy to Read */
.stButton > button,
div[data-testid="stDownloadButton"] > button {
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    padding: 0.5rem 0.65rem !important;
    transition: all 0.2s ease !important;
    min-height: 44px !important;
    white-space: nowrap !important;
}

/* Secondary (Inactive) Buttons */
.stButton > button[kind="secondary"],
div[data-testid="stDownloadButton"] > button {
    background: #141c2f !important;
    border: 1px solid #2b3a55 !important;
    color: #f1f5f9 !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.22) !important;
}
.stButton > button[kind="secondary"]:hover,
div[data-testid="stDownloadButton"] > button:hover {
    background: #1e2942 !important;
    border-color: #6366f1 !important;
    color: #ffffff !important;
    transform: translateY(-1px);
}

/* Primary (Active) Gradient Buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(125deg, #6366f1 0%, #9b4df4 52%, #ec4899 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    color: #ffffff !important;
    box-shadow: 0 8px 22px rgba(139, 92, 246, 0.38) !important;
}
.stButton > button[kind="primary"]:hover {
    filter: brightness(1.08);
    transform: translateY(-1px);
    box-shadow: 0 12px 26px rgba(236, 72, 153, 0.36) !important;
}

/* Unified Single Upload Box (Streamlit st.container border wrapper) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #0f1626 !important;
    border: 1.5px dashed #3b4d70 !important;
    border-radius: 20px !important;
    padding: 20px 26px 22px !important;
    margin-bottom: 14px !important;
    transition: border-color 0.25s ease, box-shadow 0.25s ease !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #6366f1 !important;
    box-shadow: 0 8px 30px rgba(99, 102, 241, 0.14) !important;
}

.upload-header {
    text-align: center;
    padding: 6px 0 12px;
}
.upload-icon-box {
    width: 52px; height: 52px;
    margin: 0 auto 10px;
    border-radius: 14px;
    background: #172138;
    border: 1px solid #293652;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.45rem;
}
.upload-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 4px;
}
.upload-sub {
    font-size: 0.84rem;
    color: #94a3b8;
}

/* File Uploader inside the unified box */
div[data-testid="stFileUploader"] section {
    background: #141c2f !important;
    border: 1px solid #293652 !important;
    border-radius: 12px !important;
    padding: 10px 14px !important;
}
div[data-testid="stFileUploader"] button {
    background: #1e2942 !important;
    border: 1px solid #3b4d70 !important;
    color: #f8fafc !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
div[data-testid="stFileUploader"] small {
    color: #94a3b8 !important;
}

/* Video Processing / AI Loader Animation */
.ai-loader-card {
    background: linear-gradient(135deg, rgba(20, 28, 47, 0.95), rgba(30, 41, 66, 0.92));
    border: 1px solid rgba(139, 92, 246, 0.45);
    border-radius: 18px;
    padding: 20px 24px;
    margin: 14px 0;
    box-shadow: 0 12px 32px rgba(99, 102, 241, 0.25);
    display: flex;
    align-items: center;
    gap: 18px;
}
.ai-spinner {
    width: 44px;
    height: 44px;
    border-radius: 50%;
    border: 4px solid rgba(99, 102, 241, 0.2);
    border-top-color: #6366f1;
    border-right-color: #ec4899;
    animation: spinRing 0.9s linear infinite;
    flex-shrink: 0;
}
@keyframes spinRing {
    to { transform: rotate(360deg); }
}
.ai-loader-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 4px;
}
.ai-loader-sub {
    font-size: 0.84rem;
    color: #94a3b8;
}
.ai-bar-track {
    width: 100%;
    height: 8px;
    background: #0f172a;
    border-radius: 999px;
    margin-top: 10px;
    overflow: hidden;
}
.ai-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899, #6366f1);
    background-size: 200% 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
    animation: shimmerBar 1.8s linear infinite;
}
@keyframes shimmerBar {
    0% { background-position: 100% 0; }
    100% { background-position: -100% 0; }
}

/* KPI Stat Cards */
.kpi-card {
    background: #0f1626;
    border: 1px solid #1e293b;
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 12px;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.kpi-card:hover {
    border-color: #3b4d70;
    transform: translateY(-2px);
}
.kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
}
.kpi-badge-icon {
    width: 30px; height: 30px;
    border-radius: 9px;
    background: #172138;
    border: 1px solid #26334d;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.9rem;
}
.kpi-value {
    font-size: 1.8rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 6px;
}

.panel-card {
    background: #0f1626;
    border: 1px solid #1e293b;
    border-radius: 16px;
    padding: 20px 22px;
}

.empty-state {
    background: #0f1626;
    border: 1px dashed #293652;
    border-radius: 16px;
    padding: 36px 24px;
    text-align: center;
    color: #cbd5e1;
}

footer {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def kpi_html(label, value, sub="", icon="📊"):
    return (
        f'<div class="kpi-card">'
        f'  <div class="kpi-top">'
        f'    <span class="kpi-label">{label}</span>'
        f'    <span class="kpi-badge-icon">{icon}</span>'
        f'  </div>'
        f'  <div class="kpi-value">{value}</div>'
        f'  <div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def combine(ps):
    segs = sorted((s for p in ps for s in p["working_segments"]), key=lambda x: x["start_sec"])
    present = sum(p["present_time_sec"] for p in ps)
    work = sum(p["working_time_sec"] for p in ps)
    hm = {
        k: round(sum(p["hand_movement"][k] for p in ps), 3)
        for k in ("left_total_px", "right_total_px", "left_total_normalized", "right_total_normalized")
    }
    hm["avg_normalized_per_sec"] = round(
        (hm["left_total_normalized"] + hm["right_total_normalized"]) / max(present, 1e-6), 4
    )
    return {
        "person_id": min(p["person_id"] for p in ps),
        "merged_ids": sorted(p["person_id"] for p in ps),
        "first_seen_sec": min(p["first_seen_sec"] for p in ps),
        "last_seen_sec": max(p["last_seen_sec"] for p in ps),
        "present_time_sec": round(present, 2),
        "present_time": hms(present),
        "working_time_sec": round(work, 2),
        "working_time": hms(work),
        "idle_time_sec": round(present - work, 2),
        "idle_time": hms(present - work),
        "working_percent": round(100 * work / max(present, 1e-6), 1),
        "hand_movement": hm,
        "working_segments": segs,
    }


def apply_merges(people, groups):
    by, used, out = {p["person_id"]: p for p in people}, set(), []
    for g in groups:
        ps = [by[i] for i in g if i in by and i not in used]
        if len(ps) > 1:
            used.update(p["person_id"] for p in ps)
            out.append(combine(ps))
    out += [p for p in people if p["person_id"] not in used]
    return sorted(out, key=lambda p: p["person_id"])


def level(pct, hi, lo):
    return "High" if pct >= hi else ("Medium" if pct >= lo else "Low")


def build_df(people, hi, lo):
    rows = []
    for p in people:
        hm = p["hand_movement"]
        rows.append(
            {
                "ID": p["person_id"],
                "Level": level(p["working_percent"], hi, lo),
                "Present (s)": p["present_time_sec"],
                "Working (s)": p["working_time_sec"],
                "Idle (s)": p["idle_time_sec"],
                "Working %": p["working_percent"],
                "Left hand": hm["left_total_normalized"],
                "Right hand": hm["right_total_normalized"],
                "Movement/s": hm["avg_normalized_per_sec"],
                "Segments": len(p["working_segments"]),
            }
        )
    return pd.DataFrame(rows)


def style_plotly(fig, height=340, title=""):
    fig.update_layout(
        title=dict(text=title, font=dict(color="#f1f5f9", size=15)),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0f1626",
        font=dict(color="#cbd5e1", family="Inter, sans-serif"),
        margin=dict(t=48, b=16, l=16, r=16),
        xaxis=dict(gridcolor="rgba(148,163,184,0.1)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.1)"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def get_active_data():
    if "report" not in st.session_state:
        return None
    base = st.session_state["report"]
    people = apply_merges(base["people"], st.session_state["merges"])
    df = build_df(people, active_cfg["hi"], active_cfg["lo"]) if people else pd.DataFrame()
    return base, people, df


active_cfg = st.session_state["cfg"]

# -----------------------------------------------------------------------------
# Top Utility Bar (Settings, History & Status Badge)
# -----------------------------------------------------------------------------
tb1, tb2, tb3 = st.columns([1.2, 1.2, 5.6])
with tb1:
    if st.button("⚙️ Settings", key="top_settings", use_container_width=True, type="primary" if st.session_state["page"] == "Settings" else "secondary"):
        st.session_state["page"] = "Settings"
        st.rerun()
with tb2:
    if st.button("🕒 History", key="top_history", use_container_width=True, type="primary" if st.session_state["page"] == "History" else "secondary"):
        st.session_state["page"] = "History"
        st.rerun()
with tb3:
    st.markdown(
        '<div style="text-align:right; padding-top:6px;">'
        '<span class="top-badge-green"><span class="dot-green"></span>Engine Ready</span>'
        "</div>",
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# Hero Header
# -----------------------------------------------------------------------------
st.markdown(
    """
<div class="hero-card">
    <div class="hero-left">
        <div class="hero-icon-box">🧵</div>
        <div>
            <h1 class="hero-title">Garment Worker Tracking</h1>
            <p class="hero-sub">AI-Powered YOLO11 Pose + ByteTrack Analytics · Hand Movement · Productivity Intelligence</p>
        </div>
    </div>
    <div class="hero-pill"><span class="dot-green"></span> Engine Ready · YOLO11-Pose</div>
</div>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Main 7 Navigation Buttons
# -----------------------------------------------------------------------------
NAV_BUTTONS = [
    ("Overview", "📊 Overview"),
    ("Video", "🎬 Video"),
    ("Worker detail", "👷 Worker detail"),
    ("Timeline", "⏱ Timeline"),
    ("Heatmap", "🔥 Heatmap"),
    ("Merge IDs", "🔀 Merge IDs"),
    ("Export", "📥 Export"),
]
nav_cols = st.columns(len(NAV_BUTTONS))
for idx, (key, label) in enumerate(NAV_BUTTONS):
    is_active = st.session_state["page"] == key
    if nav_cols[idx].button(
        label,
        key=f"nav_{key}",
        use_container_width=True,
        type="primary" if is_active else "secondary",
    ):
        st.session_state["page"] = key
        st.rerun()

st.write("")

# =============================================================================
# 1. OVERVIEW (Unified Upload Box + Dashboard Summary)
# =============================================================================
if st.session_state["page"] == "Overview":
    # Single Unified Upload + Analysis Box
    with st.container(border=True):
        st.markdown(
            """
            <div class="upload-header">
                <div class="upload-icon-box">☁️</div>
                <div class="upload-title">Upload Garment Floor Video</div>
                <div class="upload-sub">Drag &amp; drop or browse · Supports MP4, MOV, AVI, MKV (up to 500MB)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        up = st.file_uploader(
            "Browse Video File",
            type=["mp4", "mov", "avi", "mkv"],
            label_visibility="collapsed",
        )

        if up is not None:
            size_mb = round(len(up.getvalue()) / (1024 * 1024), 2)
            st.write("")
            u1, u2 = st.columns([3, 2])
            with u1:
                st.video(up)
            with u2:
                st.markdown(
                    f"""
                    <div class="panel-card" style="background:#141c2f;">
                        <div class="kpi-label">Selected Video</div>
                        <div style="font-size:1.05rem; font-weight:700; color:#fff; margin:6px 0 10px; word-break:break-all;">{up.name}</div>
                        <div style="font-size:0.86rem; color:#cbd5e1; line-height:1.85;">
                            📦 <b>Size:</b> {size_mb} MB<br>
                            🤖 <b>Model:</b> {active_cfg['model_name']}<br>
                            📐 <b>Image Size:</b> {active_cfg['imgsz']}px · <b>Stride:</b> {active_cfg['stride']}<br>
                            🎯 <b>Confidence:</b> {active_cfg['conf']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.write("")
                if st.button("▶ Start AI Analysis", type="primary", use_container_width=True):
                    wd = tempfile.mkdtemp(prefix="gwt_")
                    path = os.path.join(wd, up.name)
                    with open(path, "wb") as f:
                        f.write(up.getbuffer())

                    loader_box = st.empty()

                    def show_loader(p):
                        pct = int(p * 100)
                        loader_box.markdown(
                            f"""
                            <div class="ai-loader-card">
                                <div class="ai-spinner"></div>
                                <div style="flex:1;">
                                    <div style="display:flex; justify-content:space-between; align-items:center;">
                                        <span class="ai-loader-title">⚡ AI Analyzing Video...</span>
                                        <span style="font-weight:800; color:#34d399; font-size:1.05rem;">{pct}%</span>
                                    </div>
                                    <div class="ai-loader-sub">
                                        Running <b>{active_cfg['model_name']}</b> Pose Estimation &amp; ByteTrack on <b>{up.name}</b>
                                    </div>
                                    <div class="ai-bar-track">
                                        <div class="ai-bar-fill" style="width:{pct}%;"></div>
                                    </div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    show_loader(0.02)
                    try:
                        vp, rep = process_video(
                            path,
                            wd,
                            Settings(
                                model_name=active_cfg["model_name"],
                                conf=active_cfg["conf"],
                                imgsz=active_cfg["imgsz"],
                                vid_stride=active_cfg["stride"],
                                move_thresh=active_cfg["move_thresh"],
                                window_sec=active_cfg["window_sec"],
                                min_seen_sec=active_cfg["min_seen"],
                            ),
                            progress_cb=show_loader,
                        )
                    except Exception as exc:
                        loader_box.empty()
                        st.error(f"Processing failed: {exc}")
                        st.stop()

                    loader_box.empty()
                    f0 = os.path.join(wd, "frame0.jpg")
                    vbytes = open(vp, "rb").read()
                    f0bytes = open(f0, "rb").read() if os.path.exists(f0) else None
                    aid = save_analysis(up.name, rep, f0bytes, [])

                    st.session_state.update(
                        report=rep,
                        merges=[],
                        video_bytes=vbytes,
                        frame0=f0bytes,
                        current_id=aid,
                        current_filename=up.name,
                    )
                    st.success(f"✅ Analysis complete! Saved to History as **{aid}**.")
                    st.rerun()

    st.write("")

    data = get_active_data()
    if data is None:
        c1, c2 = st.columns(2)
        c1.markdown(kpi_html("ACTIVE WORKERS", "—", "Upload a video to detect workers", "👥"), unsafe_allow_html=True)
        c2.markdown(kpi_html("AVG. PRODUCTIVITY", "—", "Real-time YOLO11-Pose analytics", "📈"), unsafe_allow_html=True)
    else:
        base, people, df = data
        if df.empty:
            st.warning("No workers detected. Adjust thresholds in **Settings**.")
        else:
            tot_p, tot_w = df["Present (s)"].sum(), df["Working (s)"].sum()
            tot_idle = tot_p - tot_w
            avg_pct = round(100 * tot_w / max(tot_p, 1e-6), 1)
            active_workers = int((df["Working %"] >= active_cfg["lo"]).sum())

            st.markdown(f"#### Overview · `{st.session_state.get('current_filename') or 'Loaded Report'}`")

            k = st.columns(4)
            k[0].markdown(kpi_html("ACTIVE WORKERS", f"{active_workers} / {len(df)}", f'{base["video"]["duration_sec"]}s video analyzed', "👥"), unsafe_allow_html=True)
            k[1].markdown(kpi_html("AVG. PRODUCTIVITY", f"{avg_pct}%", "Time-weighted working rate", "📈"), unsafe_allow_html=True)
            k[2].markdown(kpi_html("TOTAL WORKING TIME", hms(tot_w), "Combined active duration", "⏱️"), unsafe_allow_html=True)
            k[3].markdown(kpi_html("IDLE TIME", hms(tot_idle), "Combined idle duration", "⏸️"), unsafe_allow_html=True)

            c1, c2 = st.columns([3, 2])
            d_sort = df.sort_values("Working %", ascending=False)
            bar_fig = go.Figure(
                go.Bar(
                    x=[f"ID {i}" for i in d_sort["ID"]],
                    y=d_sort["Working %"],
                    marker_color=[COL[l] for l in d_sort["Level"]],
                    text=d_sort["Working %"].astype(str) + "%",
                    textposition="outside",
                )
            )
            bar_fig.update_layout(yaxis_range=[0, 114])
            c1.plotly_chart(style_plotly(bar_fig, 340, "Working % per Worker"), use_container_width=True)

            pie_fig = go.Figure(
                go.Pie(labels=["Working", "Idle"], values=[tot_w, tot_idle], hole=0.62, marker_colors=[GREEN, "#334155"])
            )
            c2.plotly_chart(style_plotly(pie_fig, 340, "Total Working vs Idle"), use_container_width=True)

            a, b = st.columns(2)
            stk = go.Figure(
                [
                    go.Bar(name="Working", x=[f"ID {i}" for i in df["ID"]], y=df["Working (s)"], marker_color=GREEN),
                    go.Bar(name="Idle", x=[f"ID {i}" for i in df["ID"]], y=df["Idle (s)"], marker_color="#475569"),
                ]
            )
            stk.update_layout(barmode="stack")
            a.plotly_chart(style_plotly(stk, 320, "Working / Idle Seconds"), use_container_width=True)

            hand = go.Figure(
                [
                    go.Bar(name="Left Hand", x=[f"ID {i}" for i in df["ID"]], y=df["Left hand"], marker_color=BLUE),
                    go.Bar(name="Right Hand", x=[f"ID {i}" for i in df["ID"]], y=df["Right hand"], marker_color=PINK),
                ]
            )
            hand.update_layout(barmode="group")
            b.plotly_chart(style_plotly(hand, 320, "Hand Movement (Normalized)"), use_container_width=True)

            st.subheader("🏆 Leaderboard")
            st.dataframe(
                df.sort_values("Working %", ascending=False),
                hide_index=True,
                use_container_width=True,
                column_config={"Working %": st.column_config.ProgressColumn("Working %", min_value=0, max_value=100, format="%.1f%%")},
            )


# =============================================================================
# 2. VIDEO
# =============================================================================
elif st.session_state["page"] == "Video":
    st.markdown("### 🎬 Annotated Video")
    if st.session_state.get("video_bytes"):
        st.video(st.session_state["video_bytes"])
        st.caption("🟢 Green label = WORKING · 🔴 Red label = IDLE · Hand trail shows tracked movement.")
    else:
        st.markdown('<div class="empty-state"><b>No video available in this session.</b><br>Upload and analyze a video in <b>Overview</b> to play the annotated output.</div>', unsafe_allow_html=True)


# =============================================================================
# 3. WORKER DETAIL
# =============================================================================
elif st.session_state["page"] == "Worker detail":
    data = get_active_data()
    if data is None or data[2].empty:
        st.info("Analyze a video or load a report from History first.")
    else:
        base, people, df = data
        st.markdown("### 👷 Worker Detail")
        pid = st.selectbox("Select Worker", df["ID"].tolist(), format_func=lambda i: f"ID {i}")
        p = next(x for x in people if x["person_id"] == pid)
        r = df[df["ID"] == pid].iloc[0]
        if p.get("merged_ids"):
            st.caption(f"Merged IDs: {p['merged_ids']}")

        a, b = st.columns([1, 2])
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=r["Working %"],
                number={"suffix": "%", "font": {"color": "#f8fafc"}},
                title={"text": f"Productivity · {r['Level']}", "font": {"color": "#cbd5e1"}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": COL[r["Level"]]},
                    "steps": [
                        {"range": [0, active_cfg["lo"]], "color": "rgba(239,68,68,0.22)"},
                        {"range": [active_cfg["lo"], active_cfg["hi"]], "color": "rgba(245,158,11,0.22)"},
                        {"range": [active_cfg["hi"], 100], "color": "rgba(16,185,129,0.22)"},
                    ],
                },
            )
        )
        a.plotly_chart(style_plotly(gauge, 290, f"ID {pid}"), use_container_width=True)

        with b:
            m = st.columns(4)
            m[0].markdown(kpi_html("Present", p["present_time"], f'{p["present_time_sec"]}s', "⏳"), unsafe_allow_html=True)
            m[1].markdown(kpi_html("Working", p["working_time"], f'{p["working_time_sec"]}s', "⚡"), unsafe_allow_html=True)
            m[2].markdown(kpi_html("Idle", p["idle_time"], f'{p["idle_time_sec"]}s', "⏸️"), unsafe_allow_html=True)
            m[3].markdown(kpi_html("Segments", len(p["working_segments"]), f'{p["first_seen_sec"]}s → {p["last_seen_sec"]}s', "📊"), unsafe_allow_html=True)

            hm = p["hand_movement"]
            hf = go.Figure(go.Bar(x=["Left", "Right"], y=[hm["left_total_normalized"], hm["right_total_normalized"]], marker_color=[BLUE, PINK]))
            st.plotly_chart(style_plotly(hf, 195, "Hand Movement (Normalized)"), use_container_width=True)

        st.markdown(f"**First seen:** {p['first_seen_sec']}s → **Last seen:** {p['last_seen_sec']}s")
        st.dataframe(pd.DataFrame(p["working_segments"]), hide_index=True, use_container_width=True)


# =============================================================================
# 4. TIMELINE
# =============================================================================
elif st.session_state["page"] == "Timeline":
    data = get_active_data()
    if data is None or data[2].empty:
        st.info("Analyze a video or load a report from History first.")
    else:
        _, people, _ = data
        st.markdown("### ⏱ Worker Activity Timeline")
        gf = go.Figure()
        for p in people:
            lb = f"ID {p['person_id']}"
            gf.add_trace(
                go.Bar(
                    y=[lb],
                    x=[p["last_seen_sec"] - p["first_seen_sec"]],
                    base=[p["first_seen_sec"]],
                    orientation="h",
                    marker_color="#334155",
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            for s in p["working_segments"]:
                gf.add_trace(
                    go.Bar(
                        y=[lb],
                        x=[s["end_sec"] - s["start_sec"]],
                        base=[s["start_sec"]],
                        orientation="h",
                        marker_color=GREEN,
                        showlegend=False,
                        hovertemplate=f"{lb}<br>{s['start_sec']}s → {s['end_sec']}s<extra></extra>",
                    )
                )
        gf.update_layout(barmode="overlay", xaxis_title="seconds", yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_plotly(gf, max(320, 36 * len(people) + 120), "Gray = Present · Green = Working"), use_container_width=True)


# =============================================================================
# 5. HEATMAP
# =============================================================================
elif st.session_state["page"] == "Heatmap":
    data = get_active_data()
    if data is None or data[2].empty:
        st.info("Analyze a video or load a report from History first.")
    else:
        base, _, _ = data
        st.markdown("### 🔥 Hand Movement Heatmap")
        pts = base.get("analytics", {}).get("heat_points") or []
        if not pts:
            st.info("No heatmap data found for this report.")
        else:
            W, H = base["video"]["width"], base["video"]["height"]
            hf = go.Figure(
                go.Histogram2d(
                    x=[q[0] for q in pts],
                    y=[q[1] for q in pts],
                    nbinsx=48,
                    nbinsy=27,
                    colorscale="Turbo",
                    opacity=0.62,
                    zmin=1,
                )
            )
            if st.session_state.get("frame0"):
                img = Image.open(io.BytesIO(st.session_state["frame0"]))
                hf.add_layout_image(
                    dict(source=img, xref="x", yref="y", x=0, y=0, sizex=W, sizey=H, sizing="stretch", layer="below", xanchor="left", yanchor="top")
                )
            hf.update_xaxes(range=[0, W], showgrid=False)
            hf.update_yaxes(range=[H, 0], showgrid=False)
            st.plotly_chart(style_plotly(hf, 520, "High-Density Work Zones"), use_container_width=True)


# =============================================================================
# 6. MERGE IDs
# =============================================================================
elif st.session_state["page"] == "Merge IDs":
    data = get_active_data()
    if data is None or data[2].empty:
        st.info("Analyze a video or load a report from History first.")
    else:
        base, _, _ = data
        st.markdown("### 🔀 Merge IDs")
        st.write("If ByteTrack splits one worker into multiple IDs, merge them here to combine their stats.")
        ids = [p["person_id"] for p in base["people"]]
        sel = st.multiselect("Select IDs to merge", ids, format_func=lambda i: f"ID {i}")
        x, y = st.columns(2)
        if x.button("➕ Merge", use_container_width=True, type="primary") and len(sel) > 1:
            st.session_state["merges"].append(sel)
            update_analysis_merges(st.session_state.get("current_id"), st.session_state["merges"])
            st.rerun()
        if y.button("↩ Reset all merges", use_container_width=True):
            st.session_state["merges"] = []
            update_analysis_merges(st.session_state.get("current_id"), [])
            st.rerun()
        if st.session_state["merges"]:
            st.success("Active merges: " + " | ".join(" + ".join(f"ID {i}" for i in g) for g in st.session_state["merges"]))

        sug = []
        bp = sorted(base["people"], key=lambda q: q["first_seen_sec"])
        for a_ in bp:
            for b_ in bp:
                gap = b_["first_seen_sec"] - a_["last_seen_sec"]
                if a_ is not b_ and -0.05 <= gap <= 1.5:
                    sug.append({"Ends": f"ID {a_['person_id']}", "Starts": f"ID {b_['person_id']}", "Gap (s)": round(gap, 2)})
        if sug:
            st.caption("Possible same-person pairs:")
            st.dataframe(pd.DataFrame(sug), hide_index=True, use_container_width=True)


# =============================================================================
# 7. EXPORT
# =============================================================================
elif st.session_state["page"] == "Export":
    data = get_active_data()
    if data is None or data[2].empty:
        st.info("Analyze a video or load a report from History first.")
    else:
        base, people, df = data
        st.markdown("### 📥 Export Reports")
        out = dict(base)
        out["people"], out["total_people"] = people, len(people)
        seg_rows = [{"ID": p["person_id"], **s} for p in people for s in p["working_segments"]]
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            df.to_excel(xw, sheet_name="Summary", index=False)
            pd.DataFrame(seg_rows, columns=["ID", "start_sec", "end_sec", "start", "end"]).to_excel(
                xw, sheet_name="Working segments", index=False
            )
        e = st.columns(4)
        e[0].download_button("⬇ JSON report", json.dumps(out, indent=2, ensure_ascii=False), "output_report.json", "application/json", use_container_width=True)
        e[1].download_button("⬇ CSV summary", df.to_csv(index=False), "summary.csv", "text/csv", use_container_width=True)
        e[2].download_button("⬇ Excel report", buf.getvalue(), "report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
        if st.session_state.get("video_bytes"):
            e[3].download_button("⬇ Annotated video", st.session_state["video_bytes"], "output_tracked.mp4", "video/mp4", use_container_width=True)


# =============================================================================
# HISTORY (Top Utility Button)
# =============================================================================
elif st.session_state["page"] == "History":
    st.markdown("### 🕒 Persistent Analysis History")
    records = list_analyses()
    if not records:
        st.markdown('<div class="empty-state"><b>No saved analyses yet.</b><br>Completed runs are saved automatically to <code>history.db</code>.</div>', unsafe_allow_html=True)
    else:
        for rec in records:
            r1, r2, r3, r4 = st.columns([3, 2, 1, 1])
            with r1:
                st.markdown(f"**{rec['filename']}**  \n<span style='color:#94a3b8; font-size:0.8rem;'>`{rec['id']}` · {rec['created_at']}</span>", unsafe_allow_html=True)
            with r2:
                st.markdown(f"👷 **{rec['total_workers']}** workers · ⚡ **{rec['avg_working_pct']}%** · ⏱ `{rec['duration_sec']}s`")
            with r3:
                if st.button("View Details", key=f"view_{rec['id']}", use_container_width=True, type="primary"):
                    loaded = load_analysis(rec["id"])
                    if loaded:
                        st.session_state.update(
                            report=loaded["report"], frame0=loaded["frame0"], merges=loaded["merges"],
                            video_bytes=None, current_id=loaded["id"], current_filename=loaded["filename"], page="Overview",
                        )
                        st.rerun()
            with r4:
                if st.button("🗑 Delete", key=f"del_{rec['id']}", use_container_width=True):
                    st.session_state["confirm_delete_id"] = rec["id"]

            if st.session_state.get("confirm_delete_id") == rec["id"]:
                st.warning(f"Delete **{rec['id']} ({rec['filename']})** permanently?")
                cc1, cc2, _ = st.columns([1, 1, 4])
                if cc1.button("Confirm Delete", key=f"conf_{rec['id']}", type="primary"):
                    delete_analysis(rec["id"])
                    st.session_state["confirm_delete_id"] = None
                    if st.session_state.get("current_id") == rec["id"]:
                        st.session_state.pop("report", None)
                    st.rerun()
                if cc2.button("Cancel", key=f"canc_{rec['id']}"):
                    st.session_state["confirm_delete_id"] = None
                    st.rerun()
            st.divider()

    st.markdown("#### 📂 Import Saved JSON Report")
    saved_json = st.file_uploader("Upload a previously exported JSON report", type=["json"], label_visibility="collapsed")
    if saved_json is not None and st.button("Load JSON Report", type="primary"):
        rep = json.load(saved_json)
        aid = save_analysis(f"JSON: {saved_json.name}", rep, None, [])
        st.session_state.update(report=rep, video_bytes=None, frame0=None, merges=[], current_id=aid, current_filename=saved_json.name, page="Overview")
        st.rerun()


# =============================================================================
# SETTINGS (Top Utility Button)
# =============================================================================
elif st.session_state["page"] == "Settings":
    st.markdown("### ⚙️ Analysis Settings")
    c1, c2 = st.columns(2)
    with c1:
        model_name = st.selectbox("YOLO Model", MODEL_LIST, index=MODEL_LIST.index(active_cfg["model_name"]))
        conf = st.slider("Detection Confidence", 0.10, 0.90, float(active_cfg["conf"]), 0.05)
        imgsz = st.select_slider("Image Size (px)", [480, 640, 800, 960, 1280], value=active_cfg["imgsz"])
        stride = st.slider("Frame Stride", 1, 4, int(active_cfg["stride"]))
    with c2:
        move_thresh = st.slider("Movement Threshold", 0.001, 0.030, float(active_cfg["move_thresh"]), 0.001, format="%.3f")
        window_sec = st.slider("Analysis Window (sec)", 0.5, 3.0, float(active_cfg["window_sec"]), 0.5)
        min_seen = st.slider("Min Seen Duration (sec)", 0.0, 5.0, float(active_cfg["min_seen"]), 0.5)
        hi = st.slider("High Productivity ≥ (%)", 50, 100, int(active_cfg["hi"]))
        lo = st.slider("Low Productivity < (%)", 0, 79, int(active_cfg["lo"]))

    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("💾 Save Settings", type="primary", use_container_width=True):
        st.session_state["cfg"] = {
            "model_name": model_name, "conf": conf, "imgsz": imgsz, "stride": stride,
            "move_thresh": move_thresh, "window_sec": window_sec, "min_seen": min_seen,
            "hi": hi, "lo": lo,
        }
        st.success("✅ Settings saved!")
    if b2.button("↩ Reset Default", use_container_width=True):
        st.session_state["cfg"] = dict(DEFAULT_SETTINGS)
        st.rerun()