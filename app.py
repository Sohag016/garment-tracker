import base64
import io
import json
import os
import tempfile

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from tracker import Settings, hms, process_video

st.set_page_config(page_title="Garment Worker Tracking", page_icon="🧵", layout="wide")

GREEN, AMBER, RED, BLUE = "#10b981", "#f59e0b", "#ef4444", "#6366f1"
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1400px;}
.hero {background: linear-gradient(120deg,#4f46e5,#7c3aed 55%,#ec4899); color:#fff;
  padding: 28px 34px; border-radius: 20px; margin-bottom: 22px;
  box-shadow: 0 10px 30px rgba(79,70,229,.25);}
.hero h1 {margin:0; font-size: 2.1rem; color:#fff;}
.hero p {margin:6px 0 0; opacity:.9;}
.kpi {background: var(--secondary-background-color); border-radius: 16px; padding: 16px 18px;
  border-left: 5px solid var(--c); box-shadow: 0 2px 10px rgba(0,0,0,.06);}
.kpi .l {font-size:.78rem; text-transform:uppercase; letter-spacing:.05em; opacity:.65;}
.kpi .v {font-size:1.7rem; font-weight:700; line-height:1.25;}
.kpi .s {font-size:.8rem; opacity:.6;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {border-radius: 10px 10px 0 0; padding: 8px 16px;}
div[data-testid="stDownloadButton"] button, .stButton button {border-radius: 12px; font-weight: 600;}
</style>
<div class="hero"><h1>🧵 Garment Worker Tracking</h1>
<p>YOLO11 Pose + ByteTrack · per worker hand movement, working time, productivity analytics</p></div>
""", unsafe_allow_html=True)


def kpi(label, value, sub="", color=BLUE):
    return (f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>')


def combine(ps):
    segs = sorted((s for p in ps for s in p["working_segments"]), key=lambda x: x["start_sec"])
    present = sum(p["present_time_sec"] for p in ps)
    work = sum(p["working_time_sec"] for p in ps)
    hm = {k: round(sum(p["hand_movement"][k] for p in ps), 3) for k in
          ("left_total_px", "right_total_px", "left_total_normalized", "right_total_normalized")}
    hm["avg_normalized_per_sec"] = round(
        (hm["left_total_normalized"] + hm["right_total_normalized"]) / max(present, 1e-6), 4)
    return {"person_id": min(p["person_id"] for p in ps),
            "merged_ids": sorted(p["person_id"] for p in ps),
            "first_seen_sec": min(p["first_seen_sec"] for p in ps),
            "last_seen_sec": max(p["last_seen_sec"] for p in ps),
            "present_time_sec": round(present, 2), "present_time": hms(present),
            "working_time_sec": round(work, 2), "working_time": hms(work),
            "idle_time_sec": round(present - work, 2), "idle_time": hms(present - work),
            "working_percent": round(100 * work / max(present, 1e-6), 1),
            "hand_movement": hm, "working_segments": segs}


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


COL = {"High": GREEN, "Medium": AMBER, "Low": RED}

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    model_name = st.selectbox("Model", ["yolo11n-pose.pt", "yolo11s-pose.pt",
                                        "yolo11m-pose.pt", "yolo11l-pose.pt"], index=2,
                              help="n = fast, l = accurate")
    conf = st.slider("Detection confidence", 0.1, 0.9, 0.35, 0.05)
    imgsz = st.select_slider("Image size", [480, 640, 800, 960, 1280], 960)
    stride = st.slider("Frame stride", 1, 4, 1, help="2 dile ekta frame skip (fast, kom accurate)")
    move_thresh = st.slider("Move threshold", 0.001, 0.03, 0.006, 0.001, format="%.3f",
                            help="Besi dile 'working' kom dekhabe")
    window_sec = st.slider("Window (sec)", 0.5, 3.0, 1.0, 0.5)
    min_seen = st.slider("Min seen (sec)", 0.0, 5.0, 2.0, 0.5)
    st.divider()
    st.subheader("🎯 Productivity levels")
    hi = st.slider("High  ≥ (%)", 50, 100, 80)
    lo = st.slider("Low  < (%)", 0, 79, 50)
    st.divider()
    saved = st.file_uploader("📂 Ager JSON report dekhte chai?", type=["json"])
    if saved is not None and st.button("Load report"):
        st.session_state.update(report=json.load(saved), video_bytes=None, frame0=None, merges=[])

# ---------------- upload + analyze ----------------
up = st.file_uploader("🎞️ Video upload korun", type=["mp4", "mov", "avi", "mkv"])
if up and st.button("▶ Analyze", type="primary"):
    wd = tempfile.mkdtemp(prefix="gwt_")
    path = os.path.join(wd, up.name)
    with open(path, "wb") as f:
        f.write(up.getbuffer())
    bar = st.progress(0.0, text="Processing...")
    try:
        vp, rep = process_video(
            path, wd, Settings(model_name=model_name, conf=conf, imgsz=imgsz, vid_stride=stride,
                               move_thresh=move_thresh, window_sec=window_sec, min_seen_sec=min_seen),
            progress_cb=lambda p: bar.progress(p, text=f"Processing... {int(p * 100)}%"))
    except Exception as e:
        bar.empty()
        st.error(f"Processing fail: {e}")
        st.stop()
    bar.empty()
    f0 = os.path.join(wd, "frame0.jpg")
    st.session_state.update(
        report=rep, merges=[],
        video_bytes=open(vp, "rb").read(),
        frame0=open(f0, "rb").read() if os.path.exists(f0) else None)

if "report" not in st.session_state:
    st.info("👆 Video upload kore **Analyze** click korun. Result ekhane dashboard hishebe dekhabe.")
    st.stop()

base = st.session_state["report"]
st.session_state.setdefault("merges", [])
people = apply_merges(base["people"], st.session_state["merges"])
if not people:
    st.warning("Kono person paoa jayni. Sidebar theke 'Min seen' kombiye abar try korun.")
    st.stop()

rows = []
for p in people:
    hm = p["hand_movement"]
    rows.append({"ID": p["person_id"], "Level": level(p["working_percent"], hi, lo),
                 "Present (s)": p["present_time_sec"], "Working (s)": p["working_time_sec"],
                 "Idle (s)": p["idle_time_sec"], "Working %": p["working_percent"],
                 "Left hand": hm["left_total_normalized"], "Right hand": hm["right_total_normalized"],
                 "Movement/s": hm["avg_normalized_per_sec"], "Segments": len(p["working_segments"])})
df = pd.DataFrame(rows)
tot_p, tot_w = df["Present (s)"].sum(), df["Working (s)"].sum()
avg_pct = round(100 * tot_w / max(tot_p, 1e-6), 1)
best, worst = df.loc[df["Working %"].idxmax()], df.loc[df["Working %"].idxmin()]
ana = base.get("analytics", {})

c = st.columns(5)
c[0].markdown(kpi("Workers", len(df), f'{base["video"]["duration_sec"]}s video', BLUE), unsafe_allow_html=True)
c[1].markdown(kpi("Avg working", f"{avg_pct}%", "time-weighted", GREEN), unsafe_allow_html=True)
c[2].markdown(kpi("Total working", hms(tot_w), f"idle {hms(tot_p - tot_w)}", AMBER), unsafe_allow_html=True)
c[3].markdown(kpi("Top worker", f'ID {int(best["ID"])}', f'{best["Working %"]}% working', GREEN), unsafe_allow_html=True)
c[4].markdown(kpi("Lowest", f'ID {int(worst["ID"])}', f'{worst["Working %"]}% working', RED), unsafe_allow_html=True)
st.write("")

tabs = st.tabs(["📊 Overview", "🎬 Video", "👷 Worker detail", "⏱ Timeline",
                "🔥 Heatmap", "🔀 Merge IDs", "📥 Export"])

# ---- Overview ----
with tabs[0]:
    a, b = st.columns([3, 2])
    d = df.sort_values("Working %", ascending=False)
    fig = go.Figure(go.Bar(x=[f"ID {i}" for i in d["ID"]], y=d["Working %"],
                           marker_color=[COL[l] for l in d["Level"]],
                           text=d["Working %"].astype(str) + "%", textposition="outside"))
    fig.update_layout(title="Working % per worker", height=360, yaxis_range=[0, 112],
                      margin=dict(t=50, b=10, l=10, r=10))
    a.plotly_chart(fig, use_container_width=True)
    pie = go.Figure(go.Pie(labels=["Working", "Idle"], values=[tot_w, tot_p - tot_w], hole=.6,
                           marker_colors=[GREEN, "#cbd5e1"]))
    pie.update_layout(title="Total working vs idle", height=360, margin=dict(t=50, b=10, l=10, r=10))
    b.plotly_chart(pie, use_container_width=True)

    a, b = st.columns(2)
    stk = go.Figure([go.Bar(name="Working", x=[f"ID {i}" for i in df["ID"]], y=df["Working (s)"], marker_color=GREEN),
                     go.Bar(name="Idle", x=[f"ID {i}" for i in df["ID"]], y=df["Idle (s)"], marker_color="#cbd5e1")])
    stk.update_layout(barmode="stack", title="Working / idle seconds", height=330, margin=dict(t=50, b=10, l=10, r=10))
    a.plotly_chart(stk, use_container_width=True)
    hand = go.Figure([go.Bar(name="Left hand", x=[f"ID {i}" for i in df["ID"]], y=df["Left hand"], marker_color=BLUE),
                      go.Bar(name="Right hand", x=[f"ID {i}" for i in df["ID"]], y=df["Right hand"], marker_color="#ec4899")])
    hand.update_layout(barmode="group", title="Hand movement (normalized)", height=330, margin=dict(t=50, b=10, l=10, r=10))
    b.plotly_chart(hand, use_container_width=True)

    if ana.get("per_second"):
        ps = pd.DataFrame(ana["per_second"])
        line = go.Figure([go.Scatter(x=ps["t"], y=ps["people"], name="People visible", fill="tozeroy", line_color=BLUE),
                          go.Scatter(x=ps["t"], y=ps["working"], name="Working", fill="tozeroy", line_color=GREEN)])
        line.update_layout(title="Activity over time", xaxis_title="seconds", height=300, margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(line, use_container_width=True)

    st.subheader("🏆 Leaderboard")
    st.dataframe(df.sort_values("Working %", ascending=False), hide_index=True, use_container_width=True,
                 column_config={"Working %": st.column_config.ProgressColumn(
                     "Working %", min_value=0, max_value=100, format="%.1f%%")})

# ---- Video ----
with tabs[1]:
    if st.session_state.get("video_bytes"):
        st.video(st.session_state["video_bytes"])
        st.caption("Green label = WORKING, red label = IDLE. Hand trail dekhte pabe.")
    else:
        st.info("Saved JSON load kora hoyeche, tai video nei.")

# ---- Worker detail ----
with tabs[2]:
    pid = st.selectbox("Worker", df["ID"].tolist(), format_func=lambda i: f"ID {i}")
    p = next(x for x in people if x["person_id"] == pid)
    r = df[df["ID"] == pid].iloc[0]
    if p.get("merged_ids"):
        st.caption(f"Merged IDs: {p['merged_ids']}")
    a, b = st.columns([1, 2])
    g = go.Figure(go.Indicator(mode="gauge+number", value=r["Working %"], number={"suffix": "%"},
                               title={"text": f"Productivity · {r['Level']}"},
                               gauge={"axis": {"range": [0, 100]}, "bar": {"color": COL[r["Level"]]},
                                      "steps": [{"range": [0, lo], "color": "#fee2e2"},
                                                {"range": [lo, hi], "color": "#fef3c7"},
                                                {"range": [hi, 100], "color": "#d1fae5"}]}))
    g.update_layout(height=300, margin=dict(t=60, b=10, l=20, r=20))
    a.plotly_chart(g, use_container_width=True)
    with b:
        m = st.columns(4)
        m[0].metric("Present", p["present_time"], f'{p["present_time_sec"]}s')
        m[1].metric("Working", p["working_time"], f'{p["working_time_sec"]}s')
        m[2].metric("Idle", p["idle_time"], f'{p["idle_time_sec"]}s')
        m[3].metric("Segments", len(p["working_segments"]))
        hm = p["hand_movement"]
        hf = go.Figure(go.Bar(x=["Left", "Right"], y=[hm["left_total_normalized"], hm["right_total_normalized"]],
                              marker_color=[BLUE, "#ec4899"]))
        hf.update_layout(title="Hand movement (normalized)", height=200, margin=dict(t=40, b=10, l=10, r=10))
        st.plotly_chart(hf, use_container_width=True)
    st.markdown(f"**First seen** {p['first_seen_sec']}s → **last seen** {p['last_seen_sec']}s")
    st.dataframe(pd.DataFrame(p["working_segments"]), hide_index=True, use_container_width=True)

# ---- Timeline ----
with tabs[3]:
    gf = go.Figure()
    labels = [f"ID {p['person_id']}" for p in people]
    for p, lb in zip(people, labels):
        gf.add_trace(go.Bar(y=[lb], x=[p["last_seen_sec"] - p["first_seen_sec"]], base=[p["first_seen_sec"]],
                            orientation="h", marker_color="#e2e8f0", hoverinfo="skip", showlegend=False))
        for s in p["working_segments"]:
            gf.add_trace(go.Bar(y=[lb], x=[s["end_sec"] - s["start_sec"]], base=[s["start_sec"]], orientation="h",
                                marker_color=GREEN, showlegend=False,
                                hovertemplate=f"{lb}<br>{s['start_sec']}s → {s['end_sec']}s<extra></extra>"))
    gf.update_layout(barmode="overlay", title="Gray = present · Green = working", xaxis_title="seconds",
                     height=max(300, 34 * len(people) + 120), yaxis=dict(autorange="reversed"),
                     margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(gf, use_container_width=True)

# ---- Heatmap ----
with tabs[4]:
    pts = ana.get("heat_points") or []
    if not pts:
        st.info("Heatmap data nei (notun video analyze korle paben).")
    else:
        W, H = base["video"]["width"], base["video"]["height"]
        hf = go.Figure(go.Histogram2d(x=[q[0] for q in pts], y=[q[1] for q in pts], nbinsx=48, nbinsy=27,
                                      colorscale="Turbo", opacity=.6, zmin=1))
        if st.session_state.get("frame0"):
            img = Image.open(io.BytesIO(st.session_state["frame0"]))
            hf.add_layout_image(dict(source=img, xref="x", yref="y", x=0, y=0, sizex=W, sizey=H,
                                     sizing="stretch", layer="below", xanchor="left", yanchor="top"))
        hf.update_xaxes(range=[0, W], showgrid=False)
        hf.update_yaxes(range=[H, 0], showgrid=False)
        hf.update_layout(title="Jekhane hater kaj beshi hoyeche", height=520, margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(hf, use_container_width=True)

# ---- Merge IDs ----
with tabs[5]:
    st.write("Ek manush er ID bodle gele (tracking break), ekhane tader merge korle ek-i worker hishebe dekhabe.")
    ids = [p["person_id"] for p in base["people"]]
    sel = st.multiselect("Merge korar IDs", ids, format_func=lambda i: f"ID {i}")
    x, y = st.columns(2)
    if x.button("➕ Merge") and len(sel) > 1:
        st.session_state["merges"].append(sel)
        st.rerun()
    if y.button("↩ Reset all merges"):
        st.session_state["merges"] = []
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
        st.caption("Possible same-person pairs (ek jon-er shesh hote na hote arek jon shuru):")
        st.dataframe(pd.DataFrame(sug), hide_index=True, use_container_width=True)

# ---- Export ----
with tabs[6]:
    out = dict(base)
    out["people"], out["total_people"] = people, len(people)
    seg_rows = [{"ID": p["person_id"], **s} for p in people for s in p["working_segments"]]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
                df.to_excel(xw, sheet_name="Summary", index=False)
                pd.DataFrame(seg_rows, columns=["ID", "start_sec", "end_sec", "start", "end"]).to_excel(
            xw, sheet_name="Working segments", index=False)
    e = st.columns(4)
    e[0].download_button("⬇ JSON report", json.dumps(out, indent=2, ensure_ascii=False),
                         "output_report.json", "application/json", use_container_width=True)
    e[1].download_button("⬇ CSV summary", df.to_csv(index=False), "summary.csv", "text/csv",
                         use_container_width=True)
    e[2].download_button("⬇ Excel report", buf.getvalue(), "report.xlsx",
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                         use_container_width=True)
    if st.session_state.get("video_bytes"):
        e[3].download_button("⬇ Annotated video", st.session_state["video_bytes"],
                             "output_tracked.mp4", "video/mp4", use_container_width=True)
