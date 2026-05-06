"""
app.py - Smart Electricity Theft Detection Dashboard
Production-ready Streamlit web app with modern UI, real-time predictions, and rich visualizations.
"""

import io
import os
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Electricity Theft Detection",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — Dark industrial-electric theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@300;400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: #090d14;
    color: #c8d6e5;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1520 0%, #080c14 100%);
    border-right: 1px solid #1a2740;
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #00d4ff;
}

/* ── Header ── */
.main-header {
    background: linear-gradient(135deg, #0d1a2e 0%, #0a1525 50%, #0d1a2e 100%);
    border: 1px solid #1a3050;
    border-radius: 12px;
    padding: 28px 36px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.main-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #00d4ff, #0066ff, #00d4ff);
    animation: shimmer 3s infinite;
}
@keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position: 200% center; }
}
.main-header h1 {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2.6rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0;
    letter-spacing: 2px;
}
.main-header .subtitle {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    color: #00d4ff;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 4px;
}

/* ── KPI Cards ── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin: 20px 0;
}
.kpi-card {
    background: linear-gradient(135deg, #0f1c2e 0%, #0b1520 100%);
    border: 1px solid #1a3050;
    border-radius: 10px;
    padding: 20px 24px;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s, border-color 0.2s;
}
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: #00d4ff44;
}
.kpi-card::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
}
.kpi-card.blue::after  { background: #00d4ff; }
.kpi-card.red::after   { background: #ff3d5a; }
.kpi-card.green::after { background: #00e676; }
.kpi-card.yellow::after { background: #ffc107; }
.kpi-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #5a7a9a;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.kpi-value {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2.4rem;
    font-weight: 700;
    line-height: 1;
}
.kpi-value.blue   { color: #00d4ff; }
.kpi-value.red    { color: #ff3d5a; }
.kpi-value.green  { color: #00e676; }
.kpi-value.yellow { color: #ffc107; }
.kpi-sub {
    font-size: 0.75rem;
    color: #4a6a8a;
    margin-top: 4px;
}

/* ── Section headers ── */
.section-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.3rem;
    font-weight: 600;
    color: #ffffff;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    padding-bottom: 8px;
    border-bottom: 1px solid #1a3050;
    margin: 28px 0 16px;
}

/* ── Status badges ── */
.badge-theft  { background: #ff1a3520; color: #ff3d5a; border: 1px solid #ff3d5a44; padding: 3px 10px; border-radius: 4px; font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; }
.badge-normal { background: #00e67620; color: #00e676; border: 1px solid #00e67644; padding: 3px 10px; border-radius: 4px; font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; }

/* ── Alert box ── */
.alert-box {
    border-radius: 8px;
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 0.9rem;
    border-left: 4px solid;
}
.alert-danger  { background: #1a050a; border-color: #ff3d5a; color: #ff8099; }
.alert-success { background: #051a0a; border-color: #00e676; color: #00e676; }
.alert-info    { background: #041526; border-color: #00d4ff; color: #00d4ff; }
.alert-warn    { background: #1a1005; border-color: #ffc107; color: #ffc107; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #0055cc, #003d99) !important;
    color: white !important;
    border: 1px solid #0066ff44 !important;
    border-radius: 6px !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    letter-spacing: 1.5px !important;
    padding: 10px 28px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0066ff, #004acc) !important;
    border-color: #00d4ff88 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px #0055cc44 !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid #1a3050 !important;
    border-radius: 8px !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    border: 2px dashed #1a3050 !important;
    border-radius: 10px !important;
    background: #0a1525 !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background: #0d1a2e !important;
    border: 1px solid #1a3050 !important;
    border-radius: 6px !important;
    color: #c8d6e5 !important;
}

/* ── Radio & Select ── */
.stRadio > label, .stSelectbox > label {
    color: #7a9ab5 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 1px !important;
}

/* ── Progress bar ── */
.stProgress > div > div {
    background: linear-gradient(90deg, #0055cc, #00d4ff) !important;
}

/* ── Divider ── */
hr { border-color: #1a3050 !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #090d14; }
::-webkit-scrollbar-thumb { background: #1a3050; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>⚡ ELECTRICITY THEFT AI</h1>
    <div class="subtitle">Smart Electricity Theft Detection System · Powered by Isolation Forest</div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    mode = st.radio(
        "DETECTION MODE",
        ["🚀 Train & Predict (Auto)", "📂 Use Saved Model"],
        index=0,
        help="Auto mode trains a fresh model on your uploaded data. Saved Model mode uses a pre-trained model."
    )

    st.markdown("---")
    st.markdown("### 🎛️ Display Options")
    show_raw_data    = st.checkbox("Show Raw Data Preview", value=True)
    show_theft_only  = st.checkbox("Show Theft Cases Only", value=False)
    n_preview_rows   = st.slider("Preview Rows", 5, 100, 20)

    st.markdown("---")
    st.markdown("### 📊 Chart Theme")
    chart_theme = st.selectbox("Color Scheme", ["Electric Blue", "Crimson Alert", "Neon Green"])

    st.markdown("---")
    st.markdown("""
    <div style='font-family: IBM Plex Mono; font-size: 0.65rem; color: #2a4a6a; line-height: 1.8;'>
    MODEL: Isolation Forest<br>
    CONTAMINATION: 5%<br>
    ESTIMATORS: 200<br>
    FEATURES: 12 engineered<br>
    VERSION: 2.1.0
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CHART COLORS
# ─────────────────────────────────────────────
THEME_COLORS = {
    "Electric Blue":  {"theft": "#ff3d5a", "normal": "#00d4ff",  "accent": "#0055cc"},
    "Crimson Alert":  {"theft": "#ff1744", "normal": "#ff9100",  "accent": "#b71c1c"},
    "Neon Green":     {"theft": "#ff3d5a", "normal": "#69ff47",  "accent": "#00c853"},
}
colors = THEME_COLORS[chart_theme]

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(13,26,46,0.6)",
    font=dict(family="IBM Plex Mono", color="#7a9ab5", size=11),
    title_font=dict(family="Rajdhani", color="#c8d6e5", size=16),
    xaxis=dict(gridcolor="#1a3050", linecolor="#1a3050", zerolinecolor="#1a3050"),
    yaxis=dict(gridcolor="#1a3050", linecolor="#1a3050", zerolinecolor="#1a3050"),
    margin=dict(t=50, b=40, l=50, r=20),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1a3050"),
)


# ─────────────────────────────────────────────
# FILE UPLOAD
# ─────────────────────────────────────────────
st.markdown('<div class="section-title">📁 Upload Dataset</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Drop your electricity dataset here",
    type=["csv", "xlsx", "xls", "pdf"],
    help="Supports CSV, Excel (.xlsx/.xls), and PDF files with tabular data. No specific column names required."
)

if uploaded_file is None:
    # Landing state
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="kpi-card blue">
            <div class="kpi-label">Supported Formats</div>
            <div class="kpi-value blue" style="font-size:1.4rem;">CSV · XLSX · PDF</div>
            <div class="kpi-sub">Any column structure</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="kpi-card green">
            <div class="kpi-label">ML Algorithm</div>
            <div class="kpi-value green" style="font-size:1.4rem;">Isolation Forest</div>
            <div class="kpi-sub">Unsupervised anomaly detection</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="kpi-card yellow">
            <div class="kpi-label">Auto Feature Eng.</div>
            <div class="kpi-value yellow" style="font-size:1.4rem;">12 Features</div>
            <div class="kpi-sub">mean · std · max · min · more</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="alert-box alert-info">
        ⚡ <strong>Getting Started:</strong> Upload any electricity consumption dataset above.
        The system automatically detects numeric columns, engineers features, and flags suspicious usage patterns.
        No column name configuration required.
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def cached_load(file_bytes, filename):
    import predict_engine as pe
    import io
    return pe.load_file(io.BytesIO(file_bytes), filename)

file_bytes = uploaded_file.read()
filename   = uploaded_file.name

with st.spinner(f"🔍 Parsing **{filename}**..."):
    try:
        import predict_engine as pe
        df_raw = pe.load_file(io.BytesIO(file_bytes), filename)
        st.markdown(f"""
        <div class="alert-box alert-success">
            ✅ File loaded successfully: <strong>{filename}</strong> —
            {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns
        </div>
        """, unsafe_allow_html=True)
    except Exception as e:
        st.markdown(f"""
        <div class="alert-box alert-danger">
            ❌ <strong>File Load Error:</strong> {e}
        </div>
        """, unsafe_allow_html=True)
        st.stop()


# ─────────────────────────────────────────────
# RAW DATA PREVIEW
# ─────────────────────────────────────────────
if show_raw_data:
    with st.expander("🔎 Raw Data Preview", expanded=False):
        st.dataframe(df_raw.head(n_preview_rows), use_container_width=True)
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Rows", f"{df_raw.shape[0]:,}")
        col_b.metric("Columns", df_raw.shape[1])
        col_c.metric("Missing Values", f"{df_raw.isnull().sum().sum():,}")


# ─────────────────────────────────────────────
# COLUMN DETECTION REPORT
# ─────────────────────────────────────────────
ts_cols = pe.detect_time_series_columns(df_raw)
with st.expander("⚙️ Auto-Detected Consumption Columns", expanded=False):
    if ts_cols:
        st.markdown(f"""
        <div class="alert-box alert-info">
            🔎 Detected <strong>{len(ts_cols)}</strong> consumption/numeric columns automatically.
        </div>
        """, unsafe_allow_html=True)
        st.write(", ".join([f"`{c}`" for c in ts_cols[:30]]) + ("..." if len(ts_cols) > 30 else ""))
    else:
        st.markdown("""
        <div class="alert-box alert-danger">
            ⚠️ No numeric consumption columns detected. Please check your dataset format.
        </div>
        """, unsafe_allow_html=True)
        st.stop()


# ─────────────────────────────────────────────
# PREDICT BUTTON
# ─────────────────────────────────────────────
st.markdown('<div class="section-title">🤖 Detection Engine</div>', unsafe_allow_html=True)

col_btn1, col_btn2, _ = st.columns([2, 2, 6])
run_predict = col_btn1.button("⚡ RUN DETECTION", use_container_width=True)

if not run_predict and "results" not in st.session_state:
    st.markdown("""
    <div class="alert-box alert-warn">
        ⚠️ Click <strong>RUN DETECTION</strong> to start the AI analysis.
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────
# RUN MODEL
# ─────────────────────────────────────────────
if run_predict:
    progress_bar = st.progress(0, text="Initializing detection engine...")
    import time

    try:
        progress_bar.progress(15, text="Engineering features...")
        time.sleep(0.2)

        if "Train" in mode:
            progress_bar.progress(40, text="Training Isolation Forest model...")
            time.sleep(0.3)
            results, model, pipeline, meta = pe.train_and_predict(df_raw)
        else:
            progress_bar.progress(40, text="Loading saved model...")
            time.sleep(0.2)
            model, pipeline, meta = pe.load_model_artifacts()
            if model is None:
                raise FileNotFoundError(
                    "No saved model found. Switch to 'Train & Predict' mode or train a model first."
                )
            results = pe.predict(df_raw, model, pipeline, meta)

        progress_bar.progress(80, text="Generating analytics...")
        time.sleep(0.2)
        st.session_state["results"] = results
        progress_bar.progress(100, text="✅ Detection complete!")
        time.sleep(0.3)
        progress_bar.empty()

    except Exception as e:
        progress_bar.empty()
        st.markdown(f"""
        <div class="alert-box alert-danger">
            ❌ <strong>Detection Error:</strong> {e}
        </div>
        """, unsafe_allow_html=True)
        st.stop()


# ─────────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────────
results = st.session_state.get("results")
if results is None:
    st.stop()

total     = len(results)
n_theft   = (results["prediction"] == "Theft").sum()
n_normal  = (results["prediction"] == "Normal").sum()
theft_pct = n_theft / total * 100 if total > 0 else 0
avg_kWh   = results["mean_kWh"].mean()


# ── KPI CARDS ──
st.markdown('<div class="section-title">📊 Detection Summary</div>', unsafe_allow_html=True)
st.markdown(f"""
<div class="kpi-grid">
    <div class="kpi-card blue">
        <div class="kpi-label">Total Customers</div>
        <div class="kpi-value blue">{total:,}</div>
        <div class="kpi-sub">Records analyzed</div>
    </div>
    <div class="kpi-card red">
        <div class="kpi-label">Theft Cases</div>
        <div class="kpi-value red">{n_theft:,}</div>
        <div class="kpi-sub">Anomalies flagged</div>
    </div>
    <div class="kpi-card green">
        <div class="kpi-label">Normal Cases</div>
        <div class="kpi-value green">{n_normal:,}</div>
        <div class="kpi-sub">Legitimate consumers</div>
    </div>
    <div class="kpi-card yellow">
        <div class="kpi-label">Theft Rate</div>
        <div class="kpi-value yellow">{theft_pct:.1f}%</div>
        <div class="kpi-sub">Avg consumption: {avg_kWh:.1f} kWh</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Alert banner
if theft_pct > 10:
    st.markdown(f"""<div class="alert-box alert-danger">
        🚨 <strong>HIGH ALERT:</strong> {theft_pct:.1f}% of customers flagged for potential electricity theft.
        Immediate investigation recommended.
    </div>""", unsafe_allow_html=True)
elif theft_pct > 5:
    st.markdown(f"""<div class="alert-box alert-warn">
        ⚠️ <strong>WARNING:</strong> {theft_pct:.1f}% theft rate detected. Review flagged accounts.
    </div>""", unsafe_allow_html=True)
else:
    st.markdown(f"""<div class="alert-box alert-success">
        ✅ <strong>LOW RISK:</strong> {theft_pct:.1f}% theft rate — within expected anomaly threshold.
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# VISUALIZATIONS
# ─────────────────────────────────────────────
st.markdown('<div class="section-title">📈 Visual Analytics</div>', unsafe_allow_html=True)

display_df = results.copy()
display_df["Customer_Index"] = range(len(display_df))

# ── Row 1: Scatter + Pie ──
col1, col2 = st.columns([3, 2])

with col1:
    fig_scatter = go.Figure()
    for label, clr in [("Normal", colors["normal"]), ("Theft", colors["theft"])]:
        mask = display_df["prediction"] == label
        fig_scatter.add_trace(go.Scatter(
            x=display_df[mask]["Customer_Index"],
            y=display_df[mask]["mean_kWh"],
            mode="markers",
            name=label,
            marker=dict(
                color=clr,
                size=6 if label == "Normal" else 9,
                opacity=0.7 if label == "Normal" else 1.0,
                symbol="circle" if label == "Normal" else "diamond",
                line=dict(color=clr, width=0.5) if label == "Normal" else dict(color="#ffffff", width=1),
            ),
        ))
    fig_scatter.update_layout(
        **PLOTLY_LAYOUT,
        title="Customer Consumption Pattern · Theft vs Normal",
        xaxis_title="Customer Index",
        yaxis_title="Mean Consumption (kWh)",
        height=350,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with col2:
    fig_pie = go.Figure(go.Pie(
        labels=["Normal", "Theft"],
        values=[n_normal, n_theft],
        hole=0.55,
        marker=dict(colors=[colors["normal"], colors["theft"]],
                    line=dict(color="#090d14", width=2)),
        textfont=dict(family="IBM Plex Mono", size=11, color="#c8d6e5"),
        hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
    ))
    fig_pie.add_annotation(
        text=f"<b>{theft_pct:.1f}%</b><br>Theft",
        x=0.5, y=0.5, showarrow=False,
        font=dict(family="Rajdhani", size=18, color="#ff3d5a"),
    )
    fig_pie.update_layout(
        **PLOTLY_LAYOUT,
        title="Detection Distribution",
        height=350,
        showlegend=True,
    )
    st.plotly_chart(fig_pie, use_container_width=True)


# ── Row 2: Histogram + Box ──
col3, col4 = st.columns(2)

with col3:
    fig_hist = go.Figure()
    for label, clr in [("Normal", colors["normal"]), ("Theft", colors["theft"])]:
        mask = display_df["prediction"] == label
        fig_hist.add_trace(go.Histogram(
            x=display_df[mask]["mean_kWh"],
            name=label,
            marker_color=clr,
            opacity=0.75,
            nbinsx=40,
        ))
    fig_hist.update_layout(
        **PLOTLY_LAYOUT,
        title="Consumption Distribution · Normal vs Theft",
        xaxis_title="Mean Consumption (kWh)",
        yaxis_title="Customer Count",
        barmode="overlay",
        height=330,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col4:
    fig_box = go.Figure()
    for label, clr in [("Normal", colors["normal"]), ("Theft", colors["theft"])]:
        mask = display_df["prediction"] == label
        fig_box.add_trace(go.Box(
            y=display_df[mask]["mean_kWh"],
            name=label,
            marker_color=clr,
            line=dict(color=clr),
            boxmean="sd",
        ))
    fig_box.update_layout(
        **PLOTLY_LAYOUT,
        title="Consumption Box Plot · Statistical Comparison",
        yaxis_title="Mean Consumption (kWh)",
        height=330,
    )
    st.plotly_chart(fig_box, use_container_width=True)


# ── Row 3: Anomaly score + Std deviation ──
col5, col6 = st.columns(2)

with col5:
    fig_score = go.Figure()
    for label, clr in [("Normal", colors["normal"]), ("Theft", colors["theft"])]:
        mask = display_df["prediction"] == label
        fig_score.add_trace(go.Scatter(
            x=display_df[mask]["Customer_Index"],
            y=display_df[mask]["anomaly_score"],
            mode="markers",
            name=label,
            marker=dict(color=clr, size=5, opacity=0.6),
        ))
    fig_score.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.2)",
                        annotation_text="Decision Boundary", annotation_font_color="#5a7a9a")
    fig_score.update_layout(
        **PLOTLY_LAYOUT,
        title="Anomaly Score Distribution",
        xaxis_title="Customer Index",
        yaxis_title="Anomaly Score (lower = more suspicious)",
        height=300,
    )
    st.plotly_chart(fig_score, use_container_width=True)

with col6:
    fig_std = go.Figure()
    for label, clr in [("Normal", colors["normal"]), ("Theft", colors["theft"])]:
        mask = display_df["prediction"] == label
        fig_std.add_trace(go.Scatter(
            x=display_df[mask]["mean_kWh"],
            y=display_df[mask]["std_kWh"],
            mode="markers",
            name=label,
            marker=dict(color=clr, size=5, opacity=0.65),
        ))
    fig_std.update_layout(
        **PLOTLY_LAYOUT,
        title="Mean vs Std Deviation · Consumption Volatility",
        xaxis_title="Mean Consumption (kWh)",
        yaxis_title="Std Deviation (kWh)",
        height=300,
    )
    st.plotly_chart(fig_std, use_container_width=True)


# ─────────────────────────────────────────────
# RESULTS TABLE
# ─────────────────────────────────────────────
st.markdown('<div class="section-title">📋 Prediction Results</div>', unsafe_allow_html=True)

# Filter option
if show_theft_only:
    table_data = results[results["prediction"] == "Theft"].copy()
    st.markdown(f"""<div class="alert-box alert-danger">
        🔍 Showing <strong>theft cases only</strong> ({len(table_data):,} records)
    </div>""", unsafe_allow_html=True)
else:
    table_data = results.copy()

# Format the display columns
display_cols = [c for c in table_data.columns if c not in ("prediction_raw",)]
display_table = table_data[display_cols].copy()

# Round numeric columns
for col in ["mean_kWh", "std_kWh", "max_kWh", "anomaly_score"]:
    if col in display_table.columns:
        display_table[col] = display_table[col].round(3)

# Show with color coding
def style_prediction(val):
    if val == "Theft":
        return "background-color: #1a0508; color: #ff3d5a; font-weight: bold;"
    return "background-color: #051a0d; color: #00e676;"

styled = display_table.head(n_preview_rows).style.applymap(
    style_prediction, subset=["prediction"]
)
st.dataframe(styled, use_container_width=True, height=380)

st.caption(f"Showing {min(n_preview_rows, len(display_table))} of {len(display_table):,} records")


# ─────────────────────────────────────────────
# DOWNLOAD
# ─────────────────────────────────────────────
st.markdown('<div class="section-title">⬇️ Export Results</div>', unsafe_allow_html=True)

col_dl1, col_dl2, _ = st.columns([2, 2, 6])

csv_data = results.drop(columns=["prediction_raw"], errors="ignore").to_csv(index=False)
col_dl1.download_button(
    label="📥 Download All Results",
    data=csv_data,
    file_name="theft_detection_results.csv",
    mime="text/csv",
    use_container_width=True,
)

theft_only_csv = results[results["prediction"] == "Theft"].drop(columns=["prediction_raw"], errors="ignore").to_csv(index=False)
col_dl2.download_button(
    label="🚨 Download Theft Cases",
    data=theft_only_csv,
    file_name="theft_cases_only.csv",
    mime="text/csv",
    use_container_width=True,
)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align: center; font-family: IBM Plex Mono; font-size: 0.65rem; color: #1a3050; padding: 10px;'>
    ELECTROGUARD AI · Smart Electricity Theft Detection · Isolation Forest v2.1 · Production Build
</div>
""", unsafe_allow_html=True)