
import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import json
import os
import cv2
import pandas as pd
from datetime import datetime
from PIL import Image, ImageOps
from torchvision.models import wide_resnet50_2
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision import transforms

# =====================================================
# CONFIG
# =====================================================

st.set_page_config(
    page_title="INSPECTAI | Industrial Intelligence",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "history" not in st.session_state:
    st.session_state.history = []

# =====================================================
# DESIGN SYSTEM
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080E19;
    --panel: #0D1726;
    --panel2: #111E30;
    --line: #26384D;
    --blue: #38BDF8;
    --cyan: #22D3EE;
    --white: #EAF2FC;
    --muted: #8294AB;
    --green: #34D399;
    --red: #FB7185;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--white);
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1600px;
    padding: 1.5rem 2.5rem 2rem 2.5rem;
}

[data-testid="stSidebar"] {
    background: #0A1422;
    border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] > div {
    padding: 1.5rem 1rem;
}

.brand {
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -1px;
    color: #F8FAFC;
}

.brand span {
    color: var(--cyan);
}

.brand-sub {
    color: #71839A;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    margin-top: 4px;
}

.nav-label {
    font-size: 12px;
    color: #8298B0;
    letter-spacing: 2px;
    font-weight: 700;
    margin: 26px 0 10px 0;
}

.nav-active {
    background: #142A40;
    border: 1px solid #285273;
    border-left: 3px solid var(--cyan);
    border-radius: 6px;
    padding: 13px 12px;
    color: #E0F2FE;
    font-size: 16px;
    font-weight: 700;
}

.nav-item {
    padding: 13px 12px;
    color: #B8C9DC;
    font-size: 16px;
    font-weight: 600;
    border-bottom: 1px solid #18283B;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    font-size: 16px !important;
    font-weight: 600 !important;
    color: #DCE8F6 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 9px 8px;
    border-radius: 6px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] input {
    accent-color: #22D3EE;
}

.sidebar-footer {
    border-top: 1px solid var(--line);
    margin-top: 30px;
    padding-top: 15px;
    color: #70839A;
    font-size: 11px;
    line-height: 2;
}

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--line);
    padding: 0 0 18px 0;
    margin-bottom: 22px;
}

.topbar-title {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    color: #DCE8F6;
}

.topbar-sub {
    color: var(--muted);
    font-size: 10px;
    margin-top: 5px;
}

.system-pill {
    border: 1px solid #176B57;
    background: #0D2926;
    color: #6EE7B7;
    border-radius: 4px;
    padding: 7px 11px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 1px;
}

.hero {
    background: linear-gradient(110deg, #10243A, #102C43 70%, #12384A);
    border: 1px solid #2A4D68;
    border-radius: 8px;
    padding: 27px 30px;
    position: relative;
    margin-bottom: 22px;
}

.hero:before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    height: 100%;
    width: 3px;
    background: var(--cyan);
}

.hero-kicker {
    color: var(--cyan);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
}

.hero-title {
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -0.8px;
    color: white;
    margin-top: 9px;
}

.hero-desc {
    font-size: 12px;
    color: #A8BCD0;
    margin-top: 8px;
}

.section-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--line);
    padding-bottom: 10px;
    margin: 25px 0 14px 0;
}

.section-name {
    color: #E5EDF7;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.2px;
}

.section-code {
    color: #68819C;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px;
}

.kpi {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 17px;
    position: relative;
    min-height: 105px;
}

.kpi:before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 38px;
    height: 2px;
    background: var(--blue);
}

.kpi-label {
    color: #8EA1B8;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.2px;
}

.kpi-value {
    color: #F1F5F9;
    font-size: 25px;
    font-weight: 800;
    margin-top: 11px;
}

.kpi-note {
    color: #647B95;
    font-size: 9px;
    margin-top: 4px;
}

.panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 17px;
}

.panel-heading {
    color: #E2EAF4;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    border-bottom: 1px solid #26384D;
    padding-bottom: 12px;
    margin-bottom: 14px;
}

.panel-note {
    color: #7D91A9;
    font-size: 10px;
}

.result-good {
    border: 1px solid #176B57;
    background: #0D2926;
    color: #6EE7B7;
    padding: 13px;
    border-radius: 5px;
    font-size: 12px;
    font-weight: 700;
}

.result-bad {
    border: 1px solid #A33F58;
    background: #301A27;
    color: #FDA4AF;
    padding: 13px;
    border-radius: 5px;
    font-size: 12px;
    font-weight: 700;
}

.data-row {
    display: flex;
    justify-content: space-between;
    border-bottom: 1px solid #223247;
    padding: 11px 0;
    font-size: 11px;
}

.data-label {
    color: #8194AA;
}

.data-value {
    color: #E7EEF8;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 500;
}

.stButton button, .stDownloadButton button {
    background: #087EAC;
    color: white;
    border: 1px solid #168BB8;
    border-radius: 5px;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.5px;
    min-height: 42px;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: #09658B;
    border-color: var(--cyan);
    color: white;
}

[data-testid="stFileUploader"] {
    background: #101D2E;
    border: 1px dashed #3B5976;
    border-radius: 6px;
    padding: 12px;
}

div[data-testid="stImage"] {
    border: 1px solid #2A3D54;
    border-radius: 5px;
    overflow: hidden;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    border-bottom: 1px solid var(--line);
}

.stTabs [data-baseweb="tab"] {
    color: #94A3B8;
    font-size: 11px;
}

.stTabs [aria-selected="true"] {
    color: var(--cyan) !important;
}

div[data-testid="stAlert"] {
    border-radius: 5px;
}

hr {
    border-color: var(--line);
}

.footer {
    margin-top: 35px;
    border-top: 1px solid var(--line);
    padding-top: 16px;
    text-align: center;
    color: #637991;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px;
    letter-spacing: 1px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# MODEL PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    backbone = wide_resnet50_2(weights=None)

    extractor = create_feature_extractor(
        backbone,
        return_nodes={
            "layer2": "layer2",
            "layer3": "layer3"
        }
    )

    extractor.load_state_dict(
        torch.load(
            os.path.join(
                MODEL_DIR,
                "wide_resnet50_feature_extractor.pth"
            ),
            map_location=device,
            weights_only=True
        )
    )

    extractor = extractor.to(device)
    extractor.eval()

    memory_bank = torch.load(
        os.path.join(MODEL_DIR, "patchcore_coreset.pt"),
        map_location=device,
        weights_only=True
    )

    with open(
        os.path.join(MODEL_DIR, "model_config.json"),
        "r"
    ) as file:
        config = json.load(file)

    return extractor, memory_bank.to(device), config


try:
    feature_extractor, coreset, config = load_model()
    threshold = float(config["threshold"])
    model_loaded = True
    model_error = None

except Exception as error:
    model_loaded = False
    model_error = str(error)


# =====================================================
# PREPROCESSING
# =====================================================

preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def prepare_image(image):

    image = image.convert("RGB")

    image = ImageOps.pad(
        image,
        (256, 256),
        color=(0, 0, 0)
    )

    return preprocess(image)


# =====================================================
# FEATURE EXTRACTION
# =====================================================

@torch.no_grad()
def extract_features(image):

    image = image.unsqueeze(0).to(device)

    features = feature_extractor(image)

    f2 = features["layer2"]
    f3 = features["layer3"]

    f3 = F.interpolate(
        f3,
        size=f2.shape[-2:],
        mode="bilinear",
        align_corners=False
    )

    combined = torch.cat([f2, f3], dim=1)

    return combined.permute(
        0, 2, 3, 1
    ).reshape(-1, 1536)


# =====================================================
# PREDICTION
# =====================================================

@torch.no_grad()
def predict(image):

    patches = extract_features(
        prepare_image(image)
    )

    distances = torch.cdist(
        patches,
        coreset
    )

    patch_scores = distances.min(dim=1).values

    score = patch_scores.max().item()

    heatmap = patch_scores.reshape(
        32, 32
    ).cpu().numpy()

    prediction = (
        "Defective" if score > threshold else "Normal"
    )

    return score, prediction, heatmap


# =====================================================
# VISUALIZATION
# =====================================================

def make_visuals(image, heatmap):

    resized = cv2.resize(
        heatmap,
        (image.width, image.height)
    )

    normalized = (
        (resized - resized.min()) /
        (resized.max() - resized.min() + 1e-8)
    )

    colored = cv2.applyColorMap(
        np.uint8(255 * normalized),
        cv2.COLORMAP_JET
    )

    colored = cv2.cvtColor(
        colored,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        np.array(image.convert("RGB")),
        0.6,
        colored,
        0.4,
        0
    )

    return Image.fromarray(colored), Image.fromarray(overlay)


# =====================================================
# SIDEBAR WITH WORKING NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">INSPECT<span>AI</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-sub">INDUSTRIAL INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="nav-label">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Overview Dashboard",
            "Image Inspection",
            "Inspection History",
            "Model Information"
        ],
        label_visibility="collapsed",
        key="navigation"
    )

    st.markdown(
        '<div class="nav-label">SYSTEM STATUS</div>',
        unsafe_allow_html=True
    )

    if model_loaded:
        st.success("AI ENGINE ONLINE")
    else:
        st.error("AI ENGINE OFFLINE")

    st.caption(f"COMPUTE: {str(device).upper()}")

    st.markdown(
        '<div class="nav-label">MODEL DETAILS</div>',
        unsafe_allow_html=True
    )

    st.caption("ENGINE: PatchCore")
    st.caption("BACKBONE: Wide ResNet50-2")
    st.caption("DATASET: MVTec LOCO AD")
    st.caption("CATEGORY: Screw Bag")

    st.markdown(
        '<div class="sidebar-footer">'
        'INSPECTAI v1.0<br>'
        'COMPUTER VISION SYSTEM'
        '</div>',
        unsafe_allow_html=True
    )


# =====================================================
# PAGE SETTINGS
# =====================================================

show_dashboard = page == "Overview Dashboard"
show_inspection = page == "Image Inspection"
show_history = page == "Inspection History"
show_model = page == "Model Information"


# =====================================================
# TOP BAR
# =====================================================

page_titles = {
    "Overview Dashboard": "QUALITY CONTROL / OVERVIEW",
    "Image Inspection": "QUALITY CONTROL / IMAGE INSPECTION",
    "Inspection History": "QUALITY CONTROL / INSPECTION HISTORY",
    "Model Information": "SYSTEM / MODEL INFORMATION"
}

status_html = (
    '<span class="system-pill">● SYSTEM ONLINE</span>'
    if model_loaded
    else '<span class="system-pill">● SYSTEM OFFLINE</span>'
)

st.markdown(f"""
<div class="topbar">
    <div>
        <div class="topbar-title">{page_titles[page]}</div>
        <div class="topbar-sub">Industrial assembly monitoring workspace</div>
    </div>
    {status_html}
</div>
""", unsafe_allow_html=True)


# =====================================================
# HERO
# =====================================================

if show_dashboard:

    st.markdown("""
    <div class="hero">
        <div class="hero-kicker">AI-POWERED INDUSTRIAL QUALITY ASSURANCE</div>
        <div class="hero-title">Industrial Assembly Inspection</div>
        <div class="hero-desc">
            Deep learning based anomaly detection and visual inspection
            for industrial assembly components.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# KPI CALCULATIONS
# =====================================================

history = st.session_state.history

total = len(history)

normal_count = sum(
    1 for item in history if item["Result"] == "Normal"
)

defect_count = sum(
    1 for item in history if item["Result"] == "Defective"
)

normal_rate = (
    normal_count / total * 100 if total else 0
)


# =====================================================
# KPI DASHBOARD
# =====================================================

if show_dashboard:

    st.markdown("""
    <div class="section-head">
        <div class="section-name">SYSTEM PERFORMANCE</div>
        <div class="section-code">01 / LIVE METRICS</div>
    </div>
    """, unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)

    kpis = [
        (k1, "TOTAL INSPECTIONS", total, "Images analyzed in this session"),
        (k2, "NORMAL IMAGES", normal_count, "Classified as normal"),
        (k3, "DEFECTIVE IMAGES", defect_count, "Potential anomalies detected"),
        (k4, "NORMAL RATE", f"{normal_rate:.1f}%", "Share of normal predictions")
    ]

    for col, label, value, note in kpis:

        with col:

            st.markdown(f"""
            <div class="kpi">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-note">{note}</div>
            </div>
            """, unsafe_allow_html=True)


# =====================================================
# INSPECTION WORKSPACE
# =====================================================

if show_dashboard or show_inspection:

    st.markdown("""
    <div class="section-head">
        <div class="section-name">VISUAL INSPECTION CONSOLE</div>
        <div class="section-code">02 / IMAGE ANALYSIS</div>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.75, 1], gap="large")

    with left:

        st.markdown(
            '<div class="panel-heading">IMAGE INPUT / ASSEMBLY SAMPLE</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Upload screw bag assembly image",
            type=["jpg", "jpeg", "png"],
            key="inspection_uploader"
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded assembly image",
                use_container_width=True
            )

        else:

            st.markdown("""
            <div class="panel">
                <div style="text-align:center;padding:55px 10px;">
                    <div style="font-size:38px;color:#38BDF8;">⬡</div>
                    <div style="font-size:13px;font-weight:700;margin-top:10px;">
                        INSPECTION IMAGE REQUIRED
                    </div>
                    <div class="panel-note" style="margin-top:8px;">
                        Upload a JPG or PNG image to start analysis.
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with right:

        st.markdown(
            '<div class="panel-heading">INSPECTION CONTROL</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="data-row"><span class="data-label">Model</span>'
            '<span class="data-value">PatchCore</span></div>'
            '<div class="data-row"><span class="data-label">Backbone</span>'
            '<span class="data-value">WRN50-2</span></div>'
            '<div class="data-row"><span class="data-label">Input size</span>'
            '<span class="data-value">256 × 256</span></div>'
            f'<div class="data-row"><span class="data-label">Threshold</span>'
            f'<span class="data-value">{threshold:.3f}</span></div>'
            if model_loaded else
            '<div class="data-row"><span class="data-label">Model</span>'
            '<span class="data-value">Unavailable</span></div>',
            unsafe_allow_html=True
        )

        st.markdown("")

        if uploaded_file is not None and model_loaded:

            if st.button(
                "▶  RUN AI INSPECTION",
                use_container_width=True
            ):

                with st.spinner("Running anomaly detection..."):

                    score, prediction, heatmap = predict(image)

                    heatmap_image, overlay = make_visuals(
                        image,
                        heatmap
                    )

                    st.session_state.latest_result = {
                        "image": image,
                        "heatmap": heatmap_image,
                        "overlay": overlay,
                        "score": score,
                        "prediction": prediction,
                        "filename": uploaded_file.name
                    }

                    st.session_state.history.insert(0, {
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "Image": uploaded_file.name,
                        "Result": prediction,
                        "Score": round(score, 4)
                    })

                    st.rerun()

        elif not model_loaded:
            st.error("Model is not loaded.")


# =====================================================
# RESULTS
# =====================================================

if (show_dashboard or show_inspection) and "latest_result" in st.session_state:

    result = st.session_state.latest_result

    st.markdown("""
    <div class="section-head">
        <div class="section-name">ANOMALY LOCALIZATION</div>
        <div class="section-code">03 / VISUAL OUTPUT</div>
    </div>
    """, unsafe_allow_html=True)

    a, b, c = st.columns(3)

    with a:
        st.markdown("**ORIGINAL IMAGE**")
        st.image(result["image"], use_container_width=True)

    with b:
        st.markdown("**ANOMALY HEATMAP**")
        st.image(result["heatmap"], use_container_width=True)

    with c:
        st.markdown("**DETECTION OVERLAY**")
        st.image(result["overlay"], use_container_width=True)

    st.markdown("""
    <div class="section-head">
        <div class="section-name">INSPECTION DIAGNOSTICS</div>
        <div class="section-code">04 / DECISION REPORT</div>
    </div>
    """, unsafe_allow_html=True)

    x, y = st.columns([1, 1])

    with x:

        if result["prediction"] == "Defective":

            st.markdown(
                '<div class="result-bad">⚠ POTENTIAL ANOMALY DETECTED</div>',
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                '<div class="result-good">✓ NORMAL / NO ANOMALY ABOVE THRESHOLD</div>',
                unsafe_allow_html=True
            )

        st.markdown("")

        st.markdown(
            f'<div class="data-row"><span class="data-label">Image</span>'
            f'<span class="data-value">{result["filename"]}</span></div>'
            f'<div class="data-row"><span class="data-label">Prediction</span>'
            f'<span class="data-value">{result["prediction"]}</span></div>'
            f'<div class="data-row"><span class="data-label">Anomaly score</span>'
            f'<span class="data-value">{result["score"]:.5f}</span></div>'
            f'<div class="data-row"><span class="data-label">Threshold</span>'
            f'<span class="data-value">{threshold:.5f}</span></div>',
            unsafe_allow_html=True
        )

    with y:

        st.markdown('<div class="panel">', unsafe_allow_html=True)

        st.markdown("**ANOMALY SCORE VS THRESHOLD**")

        st.progress(
            min(result["score"] / max(threshold * 1.5, 1e-8), 1.0)
        )

        st.caption(
            "The bar is a relative visualization of the anomaly score, "
            "not a probability or confidence percentage."
        )

        st.markdown('</div>', unsafe_allow_html=True)

    report = f"""
INSPECTAI INDUSTRIAL INSPECTION REPORT

Image: {result['filename']}
Prediction: {result['prediction']}
Anomaly Score: {result['score']:.5f}
Decision Threshold: {threshold:.5f}
Inspection Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Model: PatchCore-style anomaly detection
Backbone: Wide ResNet50-2
Dataset: MVTec LOCO AD
Category: Screw Bag

Note: Experimental model output. Not a certified
industrial quality-control decision.
"""

    st.download_button(
        "↓ DOWNLOAD INSPECTION REPORT",
        data=report,
        file_name="InspectAI_Report.txt",
        mime="text/plain"
    )


# =====================================================
# ANALYTICS AND HISTORY
# =====================================================

if show_dashboard or show_history:

    st.markdown("""
    <div class="section-head">
        <div class="section-name">INSPECTION ANALYTICS</div>
        <div class="section-code">05 / SESSION DATA</div>
    </div>
    """, unsafe_allow_html=True)

    if show_dashboard:

        chart_col, history_col = st.columns([1, 1], gap="large")

        with chart_col:

            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**CLASSIFICATION DISTRIBUTION**")

            if total > 0:

                distribution = pd.DataFrame({
                    "Classification": ["Normal", "Defective"],
                    "Inspections": [normal_count, defect_count]
                })

                st.bar_chart(
                    distribution.set_index("Classification")
                )

            else:
                st.info("Analytics will appear after your first inspection.")

            st.markdown('</div>', unsafe_allow_html=True)

        with history_col:

            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**RECENT INSPECTION RECORDS**")

            if history:

                history_df = pd.DataFrame(history)

                st.dataframe(
                    history_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No inspection records available yet.")

            st.markdown('</div>', unsafe_allow_html=True)

    else:

        st.markdown("**COMPLETE INSPECTION HISTORY**")

        if history:

            history_df = pd.DataFrame(history)

            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "↓ DOWNLOAD INSPECTION HISTORY",
                data=history_df.to_csv(index=False),
                file_name="InspectAI_Inspection_History.csv",
                mime="text/csv"
            )

        else:
            st.info("No inspection records available yet. Run an inspection first.")


# =====================================================
# NEW SECTION: INSPECTION TREND ANALYSIS
# =====================================================

if show_dashboard or show_history:

    st.markdown("""
    <div class="section-head">
        <div class="section-name">INSPECTION TREND ANALYSIS</div>
        <div class="section-code">07 / PERFORMANCE TRENDS</div>
    </div>
    """, unsafe_allow_html=True)

    if history:

        trend_df = pd.DataFrame(history).copy()

        # Convert scores to numeric values
        trend_df["Score"] = pd.to_numeric(
            trend_df["Score"],
            errors="coerce"
        )

        trend_df = trend_df.dropna(subset=["Score"])

        # History is newest first, so reverse it
        # to display inspections chronologically
        trend_df = trend_df.iloc[::-1].reset_index(drop=True)

        trend_df["Inspection"] = range(
            1, len(trend_df) + 1
        )

        # ---------------------------------------------
        # LINE CHARTS
        # ---------------------------------------------

        trend_col1, trend_col2 = st.columns(2, gap="large")

        with trend_col1:

            st.markdown(
                '<div class="panel-heading">ANOMALY SCORE TREND</div>',
                unsafe_allow_html=True
            )

            score_chart = trend_df[
                ["Inspection", "Score"]
            ].set_index("Inspection")

            score_chart = score_chart.rename(
                columns={"Score": "Anomaly Score"}
            )

            # Add the model decision threshold
            if model_loaded:
                score_chart["Decision Threshold"] = threshold

            st.line_chart(
                score_chart,
                use_container_width=True,
                height=300
            )

            st.caption(
                "Anomaly score variation across inspected images. "
                "The threshold line represents the model decision boundary."
            )

        with trend_col2:

            st.markdown(
                '<div class="panel-heading">CLASSIFICATION TREND</div>',
                unsafe_allow_html=True
            )

            # Calculate cumulative normal and defective inspections
            trend_df["Normal"] = (
                trend_df["Result"] == "Normal"
            ).astype(int).cumsum()

            trend_df["Defective"] = (
                trend_df["Result"] == "Defective"
            ).astype(int).cumsum()

            classification_chart = trend_df[
                ["Inspection", "Normal", "Defective"]
            ].set_index("Inspection")

            st.line_chart(
                classification_chart,
                use_container_width=True,
                height=300
            )

            st.caption(
                "Cumulative count of normal and defective inspection results."
            )

        # ---------------------------------------------
        # TREND SUMMARY
        # ---------------------------------------------

        st.markdown("""
        <div class="section-head">
            <div class="section-name">TREND SUMMARY</div>
            <div class="section-code">08 / STATISTICAL OVERVIEW</div>
        </div>
        """, unsafe_allow_html=True)

        summary1, summary2, summary3 = st.columns(3)

        with summary1:

            st.metric(
                "AVERAGE ANOMALY SCORE",
                f"{trend_df['Score'].mean():.4f}"
            )

        with summary2:

            st.metric(
                "HIGHEST ANOMALY SCORE",
                f"{trend_df['Score'].max():.4f}"
            )

        with summary3:

            st.metric(
                "INSPECTIONS ANALYZED",
                len(trend_df)
            )

    else:

        st.info(
            "Trend charts will appear after you complete your first inspection."
        )


# =====================================================
# MODEL INFORMATION
# =====================================================

if show_dashboard or show_model:

    st.markdown("""
    <div class="section-head">
        <div class="section-name">MODEL INFORMATION</div>
        <div class="section-code">06 / AI ARCHITECTURE</div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("MODEL INFORMATION AND LIMITATIONS", expanded=show_model):

        st.write("""
        **Architecture:** PatchCore-style unsupervised anomaly detection.

        **Feature extraction:** Wide ResNet50-2 using layer2 and layer3.

        **Memory bank:** Coreset of representative normal image patches.

        **Scoring:** Nearest-neighbor patch distances, with maximum
        patch score used for image-level prediction.

        **Dataset:** MVTec LOCO AD, screw_bag category.

        **Limitation:** This is an experimental portfolio prototype.
        Its performance is not sufficient to claim certified industrial
        inspection capability. Logical anomalies may be particularly
        challenging for local visual feature-based detection.
        """)

        if model_loaded:
            st.success("Model loaded successfully.")
            st.write(f"**Compute device:** {device}")
            st.write(f"**Decision threshold:** {threshold:.5f}")
            st.write(f"**Memory bank shape:** {tuple(coreset.shape)}")
        else:
            st.error("Model could not be loaded.")
            st.code(model_error)


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    INSPECTAI &nbsp; | &nbsp; INDUSTRIAL ASSEMBLY DEFECT DETECTION
    <br><br>
    DEEP LEARNING · COMPUTER VISION · PATCHCORE
    <br>
    RESEARCH & PORTFOLIO DEMONSTRATION
</div>
""", unsafe_allow_html=True)
