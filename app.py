import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import plotly.graph_objects as go
import base64
import os

# Mengimpor fungsi pipeline modular dari folder utils
from utils.preprocessing import preprocess_image
from utils.prediction import load_optimal_threshold, predict_pneumonia, generate_gradcam_heatmap

# CONFIG PAGE
st.set_page_config(
    page_title="Early Detection of Pneumonia Dashboard",
    page_icon="🔍",
    layout="wide"
)

# ── GLOBAL CSS: BRIGHT ACADEMIC MEDICAL THEME ─────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700;800&family=Lora:ital,wght@0,400;0,600;1,400&display=swap');

:root {
    /* Core Palette — Bright Academic */
    --bg:           #F0F6FF;
    --bg-subtle:    #E8F1FB;
    --card:         #FFFFFF;
    --card-border:  #C8DEFF;
    
    --primary:      #1A6FD8;
    --primary-light:#3D8EFF;
    --primary-soft: #E0ECFF;
    
    --teal:         #00A8A8;
    --teal-soft:    #D6F5F5;
    
    --danger:       #E03030;
    --danger-soft:  #FFF0F0;
    --danger-border:#FFB3B3;
    
    --success:      #0095A8;
    --success-soft: #E0F8FA;
    --success-border:#7FD9E0;
    
    --warn:         #D97706;
    --warn-soft:    #FFFBEB;
    
    --text-dark:    #0D1F3C;
    --text-mid:     #2B4674;
    --text-light:   #5B7BAE;
    --text-muted:   #8BAAD4;
    
    --shadow-sm:    0 2px 8px rgba(26,111,216,.08);
    --shadow-md:    0 6px 28px rgba(26,111,216,.13);
    --shadow-lg:    0 16px 48px rgba(26,111,216,.16);
    --radius-sm:    10px;
    --radius-md:    16px;
    --radius-lg:    22px;
}

*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    font-family: 'Sora', sans-serif;
    color: var(--text-dark);
}

/* ── HIDE STREAMLIT CHROME ── */
[data-testid="stHeader"]          { background: transparent !important; height: 0 !important; }
[data-testid="stAppDeployButton"] { display: none !important; }
#MainMenu, footer                 { display: none !important; }

/* ── HAMBURGER ── */
[data-testid="stHeader"] > div:first-child > button {
    position: fixed !important; top: 22px !important; left: 14px !important;
    z-index: 999999;
    background: var(--primary) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    width: 40px !important; height: 36px !important;
    box-shadow: 0 4px 14px rgba(26,111,216,.35) !important;
    transition: all .25s ease;
}
[data-testid="stHeader"] > div:first-child > button:hover {
    background: var(--primary-light) !important;
    transform: scale(1.06);
}

/* ── MAIN CONTAINER ── */
[data-testid="stMainBlockContainer"] {
    padding: 2rem 2.5rem 2rem !important;
    max-width: 1440px;
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: linear-gradient(175deg, #0D1F3C 0%, #1A3A6B 45%, #1A6FD8 100%) !important;
    border-right: none !important;
}
[data-testid="stSidebar"] * { color: #C8DEFF !important; }
[data-testid="stSidebar"] hr { border-color: rgba(200,222,255,.18) !important; margin: 1.2rem 0 !important; }
[data-testid="stSidebar"] .stMarkdown h2 {
    font-family: 'Lora', serif !important;
    font-size: 1rem !important;
    letter-spacing: .04em;
    color: #E0ECFF !important;
    text-transform: uppercase;
}

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: rgba(255,255,255,.08) !important;
    border: 1px solid rgba(255,255,255,.18) !important;
    border-radius: var(--radius-md) !important;
    backdrop-filter: blur(10px) !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] p,
[data-testid="stSidebar"] [data-testid="stAlert"] div {
    color: #C8DEFF !important;
    font-size: .84rem !important;
    line-height: 1.65 !important;
}

/* ── DASHBOARD HEADER ── */
.dash-header {
    background: linear-gradient(115deg, #1246A0 0%, #1A6FD8 40%, #3DA8D8 80%, #00C9C9 100%);
    border-radius: var(--radius-lg);
    padding: 2.2rem 2.8rem;
    margin-bottom: 2rem;
    display: flex;
    align-items: center;
    gap: 1.4rem;
    box-shadow: var(--shadow-lg);
    position: relative;
    overflow: hidden;
}
.dash-header::before {
    content: '';
    position: absolute;
    inset: 0;
    background: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Ccircle cx='30' cy='30' r='28' stroke='rgba(255,255,255,.06)' stroke-width='1'/%3E%3C/g%3E%3C/svg%3E") repeat;
    opacity: .7;
    pointer-events: none;
}
.dash-header::after {
    content: '';
    position: absolute;
    top: -40px; right: -60px;
    width: 260px; height: 260px;
    border-radius: 50%;
    background: rgba(255,255,255,.07);
    pointer-events: none;
}
.dash-header-icon {
    font-size: 3.2rem;
    line-height: 1;
    filter: drop-shadow(0 3px 10px rgba(0,0,0,.3));
    position: relative;
    z-index: 1;
}
.dash-header-title {
    font-family: 'Lora', serif;
    font-size: 2.1rem;
    color: #FFFFFF;
    margin: 0;
    line-height: 1.15;
    position: relative;
    z-index: 1;
}
.dash-header-sub {
    font-size: .88rem;
    color: rgba(255,255,255,.8);
    margin: .3rem 0 0;
    font-weight: 400;
    letter-spacing: .02em;
    position: relative;
    z-index: 1;
}
.dash-header-badge {
    margin-left: auto;
    display: flex;
    flex-direction: column;
    gap: .4rem;
    position: relative;
    z-index: 1;
}
.dash-header-pill {
    background: rgba(255,255,255,.18);
    border: 1px solid rgba(255,255,255,.3);
    border-radius: 20px;
    padding: .28rem .85rem;
    font-size: .75rem;
    color: #fff;
    font-weight: 600;
    letter-spacing: .04em;
    backdrop-filter: blur(8px);
    white-space: nowrap;
}

/* ── SECTION LABELS ── */
.card-title {
    font-family: 'Lora', serif;
    font-size: 1.1rem;
    color: var(--text-dark);
    margin: 0 0 1.1rem;
    display: flex;
    align-items: center;
    gap: .55rem;
    padding-bottom: .65rem;
    border-bottom: 2px solid var(--primary-soft);
}

/* ── COLUMN CARDS ── */
[data-testid="column"]:nth-child(1) > div:first-child,
[data-testid="column"]:nth-child(2) > div:first-child {
    background: var(--card) !important;
    border-radius: var(--radius-lg) !important;
    padding: 1.8rem 2rem !important;
    box-shadow: var(--shadow-md) !important;
    border: 1px solid var(--card-border) !important;
    min-height: 220px;
}

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] {
    background: var(--primary-soft) !important;
    border-radius: var(--radius-md) !important;
    padding: .3rem !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: #FAFCFF !important;
    border: 2px dashed var(--primary) !important;
    border-radius: var(--radius-sm) !important;
    transition: all .2s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--primary-light) !important;
    background: #F0F6FF !important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] div { color: var(--text-mid) !important; }
[data-testid="stFileUploaderDropzone"] button {
    background: var(--primary) !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    color: #fff !important;
    transition: background .2s;
}
[data-testid="stFileUploaderDropzone"] button:hover { background: var(--primary-light) !important; }

/* File name chip */
[data-testid="stFileUploaderFile"] {
    background: var(--primary-soft) !important;
    border-radius: 10px !important;
    border: 1px solid var(--card-border) !important;
    padding: 6px 12px !important;
}
[data-testid="stFileUploaderFile"] div,
[data-testid="stFileUploaderFile"] span,
[data-testid="stFileUploaderFile"] p {
    color: var(--text-dark) !important;
    font-weight: 700 !important;
}

/* ── IMAGE ── */
[data-testid="stImage"] img {
    border-radius: var(--radius-md) !important;
    box-shadow: var(--shadow-md) !important;
    border: 2px solid var(--card-border) !important;
}

/* ── METRIC ── */
[data-testid="stMetric"] {
    background: var(--primary-soft);
    border-radius: var(--radius-sm);
    padding: .75rem 1.1rem !important;
    border: 1px solid var(--card-border);
}
[data-testid="stMetricLabel"] { color: var(--text-light) !important; font-size: .78rem !important; font-weight: 600 !important; letter-spacing: .04em !important; text-transform: uppercase; }
[data-testid="stMetricValue"] { color: var(--primary) !important; font-size: 1.6rem !important; font-weight: 800 !important; }

/* ── DIAGNOSIS BADGE ── */
.diag-badge {
    border-radius: var(--radius-md);
    padding: 1.2rem 1.6rem;
    font-size: 1.35rem;
    font-weight: 700;
    font-family: 'Lora', serif;
    display: flex;
    align-items: center;
    gap: .75rem;
    margin-bottom: 1.1rem;
    letter-spacing: .01em;
    position: relative;
    overflow: hidden;
}
.diag-badge::before {
    content: '';
    position: absolute;
    right: -20px; top: -20px;
    width: 100px; height: 100px;
    border-radius: 50%;
    opacity: .12;
}
.diag-pneumonia {
    background: var(--danger-soft);
    border: 2px solid var(--danger-border);
    color: var(--danger);
    box-shadow: 0 4px 20px rgba(224,48,48,.12);
}
.diag-pneumonia::before { background: var(--danger); }
.diag-normal {
    background: var(--success-soft);
    border: 2px solid var(--success-border);
    color: var(--success);
    box-shadow: 0 4px 20px rgba(0,149,168,.12);
}
.diag-normal::before { background: var(--success); }

/* ── RECOMMENDATION BOX ── */
.reco-box {
    background: var(--bg-subtle);
    border-radius: var(--radius-md);
    padding: 1.2rem 1.4rem;
    border: 1px solid var(--card-border);
    border-left: 5px solid var(--primary);
    margin-top: .65rem;
}
.reco-box.reco-danger  { border-left-color: var(--danger);  background: var(--danger-soft); border-color: var(--danger-border); }
.reco-box.reco-success { border-left-color: var(--success); background: var(--success-soft); border-color: var(--success-border); }
.reco-box h4 {
    margin: 0 0 .75rem;
    font-size: .92rem;
    color: var(--text-dark);
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: .4rem;
}
.reco-item {
    display: flex;
    align-items: flex-start;
    gap: .6rem;
    margin-bottom: .55rem;
    font-size: .86rem;
    color: var(--text-mid);
    line-height: 1.55;
}
.reco-item span.dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    margin-top: .46rem;
    flex-shrink: 0;
}
.reco-danger .dot  { background: var(--danger); }
.reco-success .dot { background: var(--success); }

/* ── EXPANDER ── */
[data-testid="stExpander"] {
    background: var(--card) !important;
    border-radius: var(--radius-sm) !important;
    border: 1px solid var(--card-border) !important;
    margin-top: .9rem !important;
    box-shadow: var(--shadow-sm) !important;
}
[data-testid="stExpander"] summary {
    font-weight: 700 !important;
    color: var(--text-dark) !important;
    font-size: .88rem !important;
}
[data-testid="stExpander"] p,
[data-testid="stExpander"] div { color: var(--text-mid) !important; font-size: .87rem !important; }

/* ── SPINNER ── */
[data-testid="stSpinner"] { color: var(--primary) !important; }

/* ── DIVIDER ── */
hr { border-color: var(--card-border) !important; margin: 1.5rem 0 !important; }

/* ── FOOTER ── */
.site-footer {
    text-align: center;
    font-size: .8rem;
    color: var(--text-muted);
    padding: 1.2rem 0 .5rem;
    letter-spacing: .03em;
}
.site-footer strong { color: var(--text-light); }

/* ── INFO TAG IN RESULT ── */
.meta-tag {
    display: inline-flex;
    align-items: center;
    gap: .3rem;
    background: var(--primary-soft);
    border: 1px solid var(--card-border);
    border-radius: 20px;
    padding: .22rem .7rem;
    font-size: .74rem;
    color: var(--primary);
    font-weight: 600;
    margin-right: .35rem;
    letter-spacing: .03em;
}

/* ── EMPTY STATE ── */
.empty-state {
    text-align: center;
    padding: 4.5rem 1.5rem;
    color: var(--text-muted);
}
.empty-state-icon {
    font-size: 4rem;
    margin-bottom: .75rem;
    filter: drop-shadow(0 4px 16px rgba(26,111,216,.2));
}
.empty-state p {
    font-size: .92rem;
    margin: 0;
    color: var(--text-light);
    line-height: 1.6;
}

/* ── GRADCAM SECTION LABEL ── */
.section-label {
    display: flex;
    align-items: center;
    gap: .6rem;
    font-weight: 700;
    font-size: .9rem;
    color: var(--text-mid);
    background: var(--primary-soft);
    border-radius: 8px;
    padding: .45rem .85rem;
    margin-bottom: .9rem;
    border: 1px solid var(--card-border);
}
</style>
""", unsafe_allow_html=True)


# ── LOAD RESOURCES ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_all_resources():
    model_path = "phase2_best.keras"
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path)
    else:
        st.error(f"Berkas '{model_path}' tidak ditemukan!")
        model = None
    threshold_val = load_optimal_threshold("threshold.txt")
    return model, threshold_val

model, threshold = load_all_resources()


# ── LOGO BASE64 ────────────────────────────────────────────────────────────────
def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""

img_base64 = get_base64_image("assets/logo.png")


# ── GAUGE CHART ────────────────────────────────────────────────────────────────
def plot_gauge(prob, threshold_val):
    pct = prob * 100
    if pct < (threshold_val * 100):
        bar_color = "#1A6FD8"
        number_color = "#1A6FD8"
    elif pct < 70:
        bar_color = "#D97706"
        number_color = "#D97706"
    else:
        bar_color = "#E03030"
        number_color = "#E03030"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={
            'font': {'size': 52, 'color': number_color, 'family': 'Sora'},
            'suffix': '%'
        },
        title={
            'text': "Probabilitas Pneumonia",
            'font': {'size': 13, 'color': '#5B7BAE', 'family': 'Sora'}
        },
        gauge={
            'axis': {
                'range': [0, 100],
                'tickwidth': 1,
                'tickcolor': '#C8DEFF',
                'tickfont': {'color': '#8BAAD4', 'size': 10}
            },
            'bar': {'color': bar_color, 'thickness': 0.3},
            'bgcolor': 'rgba(0,0,0,0)',
            'borderwidth': 0,
            'steps': [
                {'range': [0, threshold_val*100],    'color': 'rgba(26,111,216,.1)'},
                {'range': [threshold_val*100, 70],    'color': 'rgba(217,119,6,.07)'},
                {'range': [70, 100],                  'color': 'rgba(224,48,48,.08)'},
            ],
            'threshold': {
                'line': {'color': '#0D1F3C', 'width': 2.5},
                'thickness': 0.78,
                'value': threshold_val * 100
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=285,
        margin=dict(t=44, b=10, l=24, r=24)
    )
    return fig


# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    if img_base64:
        st.markdown(f"""
        <div style="text-align:center; padding:1.6rem 0 .8rem;">
            <img src="data:image/png;base64,{img_base64}" style="width:90px; margin-bottom:.9rem;">
            <h3 style="margin:0 0 .25rem; font-family:'Lora',serif; font-size:1.05rem;
                        font-weight:600; color:#E0ECFF; letter-spacing:.01em;">
                Muhammad Yogi Prasojo
            </h3>
            <p style="margin:.15rem 0; font-size:.79rem; color:#8BAAD4; letter-spacing:.03em;">NPM: 11122016</p>
            <p style="margin:.05rem 0; font-size:.79rem; color:#8BAAD4;">Sistem Informasi</p>
            <p style="margin:.05rem 0; font-size:.79rem; color:#8BAAD4;">Universitas Gunadarma</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center; padding:1.6rem 0 .8rem;">
            <div style="width:60px; height:60px; border-radius:50%;
                        background:rgba(255,255,255,.15); border:2px solid rgba(200,222,255,.3);
                        font-size:1.8rem; display:flex; align-items:center; justify-content:center;
                        margin:0 auto .9rem;">🎓</div>
            <h3 style="margin:0 0 .25rem; font-family:'Lora',serif; font-size:1.05rem;
                        font-weight:600; color:#E0ECFF;">Muhammad Yogi Prasojo</h3>
            <p style="margin:.15rem 0; font-size:.79rem; color:#8BAAD4;">NPM: 11122016</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("---")
    st.markdown("## Cara Penggunaan")
    st.info(
        "1. Upload foto Chest X-Ray (Rontgen Paru)\n"
        "2. Format: JPG / PNG / JPEG\n"
        "3. Tunggu proses analisis AI\n"
        "4. Lihat hasil probabilitas dan diagnosa"
    )
    st.warning("⚠️ Sistem ini hanya sebagai pendukung keputusan, bukan diagnosis medis final.")

    st.write("---")
    st.markdown("""
    <div style="padding:.5rem 0; font-size:.78rem; color:#8BAAD4; line-height:1.7;">
        <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.35rem;">
            <span style="width:8px;height:8px;border-radius:50%;background:#3DA8D8;flex-shrink:0;"></span>
            <span>Model: ResNet50 Fine-Tuned</span>
        </div>
        <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.35rem;">
            <span style="width:8px;height:8px;border-radius:50%;background:#00C9C9;flex-shrink:0;"></span>
            <span>Input: 224 × 224 px</span>
        </div>
        <div style="display:flex;align-items:center;gap:.5rem;">
            <span style="width:8px;height:8px;border-radius:50%;background:#1A6FD8;flex-shrink:0;"></span>
            <span>Threshold: Youden Index</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── DASHBOARD HEADER ──────────────────────────────────────────────────────────
st.markdown("""
<div class="dash-header">
    <div class="dash-header-icon">🔍</div>
    <div>
        <p class="dash-header-title">Early Detection of Pneumonia Dashboard</p>
        <p class="dash-header-sub">AI-based screening menggunakan ResNet50 · Threshold Optimization · Grad-CAM Interpretability</p>
    </div>
</div>
""", unsafe_allow_html=True)


# ── TWO-COLUMN LAYOUT ─────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

# ── COLUMN 1: UPLOAD & PREVIEW ────────────────────────────────────────────────
with col1:
    st.markdown('<p class="card-title">📤 Upload Chest X-Ray</p>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload gambar X-ray (jpg / png / jpeg)",
        type=["jpg", "png", "jpeg"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        img_pil = Image.open(uploaded_file)
        st.image(img_pil, caption="Citra Rontgen Masukan Pasien", use_container_width=True)

        # Image info chips
        w, h = img_pil.size
        st.markdown(f"""
        <div style="margin-top:.7rem; display:flex; flex-wrap:wrap; gap:.35rem;">
            <span class="meta-tag">📐 {w} × {h} px</span>
            <span class="meta-tag">🎨 {img_pil.mode}</span>
            <span class="meta-tag">📁 {uploaded_file.name}</span>
        </div>
        """, unsafe_allow_html=True)


# ── COLUMN 2: RESULTS ─────────────────────────────────────────────────────────
with col2:
    st.markdown('<p class="card-title">📊 Hasil Analisis Klinis AI</p>', unsafe_allow_html=True)

    if uploaded_file and model is not None:
        with st.spinner('Model sedang membaca fitur anatomi citra...'):

            # 1. Preprocessing
            img_preprocessed = preprocess_image(img_pil)

            # 2. Prediction
            hasil = predict_pneumonia(img_preprocessed, model, threshold)
            prob = hasil["probability"]

            # 3. Gauge chart
            st.plotly_chart(plot_gauge(prob, threshold), use_container_width=True)

            # 4. Metric row
            mcol1, mcol2 = st.columns(2)
            with mcol1:
                st.metric("Probability Score", f"{prob:.4f}")
            with mcol2:
                st.metric("Status", "⛔ Positif" if hasil["is_positive"] else "✅ Negatif")

            st.write("")

            # 5. Diagnosis badge & recommendations
            if hasil["is_positive"]:
                st.markdown(f"""
                <div class="diag-badge diag-pneumonia">
                    ⛔ PNEUMONIA TERDETEKSI &nbsp;·&nbsp; {prob:.2%}
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                <div class="reco-box reco-danger">
                    <h4>🩺 Rekomendasi Klinis</h4>
                    <div class="reco-item"><span class="dot"></span>Disarankan segera lakukan pemeriksaan lebih lanjut oleh Dokter Spesialis Radiologi/Paru.</div>
                    <div class="reco-item"><span class="dot"></span>Pertimbangkan pemeriksaan laboratorium darah lengkap atau kultur sputum.</div>
                    <div class="reco-item"><span class="dot"></span>Waspadai gejala klinis seperti sesak napas berat atau demam tinggi berkepanjangan.</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="diag-badge diag-normal">
                    ✅ PARU-PARU NORMAL &nbsp;·&nbsp; {prob:.2%}
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                <div class="reco-box reco-success">
                    <h4>🧠 Rekomendasi Klinis</h4>
                    <div class="reco-item"><span class="dot"></span>Struktur parenkim paru bersih, tidak ditemukan indikasi opasitas lokal di atas ambang batas bahaya.</div>
                    <div class="reco-item"><span class="dot"></span>Tetap pelihara kesehatan organ respirasi dan batasi paparan polusi radikal.</div>
                    <div class="reco-item"><span class="dot"></span>Apabila gejala sesak napas menetap, observasi etiologi non-pneumonia ke dokter umum.</div>
                </div>
                """, unsafe_allow_html=True)

            # 6. Grad-CAM
            st.write("---")
            st.markdown('<div class="section-label">🧠 Interpretabilitas Model — Grad-CAM Visualization</div>', unsafe_allow_html=True)

            heatmap = generate_gradcam_heatmap(img_preprocessed, model)

            open_cv_img = np.array(img_pil)
            open_cv_img = cv2.resize(open_cv_img, (224, 224))
            if len(open_cv_img.shape) == 2:
                open_cv_img = cv2.cvtColor(open_cv_img, cv2.COLOR_GRAY2RGB)
            elif open_cv_img.shape[2] == 4:
                open_cv_img = cv2.cvtColor(open_cv_img, cv2.COLOR_RGBA2RGB)

            heatmap_resize = cv2.resize(heatmap, (open_cv_img.shape[1], open_cv_img.shape[0]))
            heatmap_color  = np.uint8(255 * heatmap_resize)
            heatmap_color  = cv2.applyColorMap(heatmap_color, cv2.COLORMAP_JET)

            gradcam_output = heatmap_color * 0.4 + open_cv_img
            gradcam_output = np.clip(gradcam_output, 0, 255).astype(np.uint8)

            st.image(gradcam_output,
                     caption="Peta Aktivasi Grad-CAM — Area merah = Fokus Utama AI",
                     use_container_width=True)

            # 7. Metadata expander
            with st.expander("🔧 Metadata & Spesifikasi Sistem"):
                st.write(f"**Ambang Batas (Youden Index):** `{threshold:.4f}`")
                st.write("**Arsitektur Inti AI:** ResNet50 — Fine-Tuned Dual-Phase")
                st.write("**Resolusi Tensor Input:** 224 × 224 piksel")
                st.write("**Layer Target Grad-CAM:** `conv5_block3_out`")
                st.write("**Framework:** TensorFlow / Keras")

    else:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">🫁</div>
            <p>Silakan unggah citra rontgen pada panel sebelah kiri<br>
               untuk memulai analisis inferensi jaringan syaraf tiruan.</p>
        </div>
        """, unsafe_allow_html=True)


# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("""
<hr>
<div class="site-footer">
    © 2026 &nbsp;·&nbsp;
    <strong>Skripsi Sistem Informasi — Universitas Gunadarma</strong>
    &nbsp;·&nbsp; Muhammad Yogi Prasojo (11122016) &nbsp;·&nbsp;
    Powered by ResNet50 + TensorFlow
</div>
""", unsafe_allow_html=True)