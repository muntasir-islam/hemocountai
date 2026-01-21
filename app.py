import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="HEMOCOUNT AI",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- 2. CUSTOM CSS (CYBERPUNK / MEDICAL THEME) ---
st.markdown("""
<style>
    /* CORE VARIABLES */
    :root {
        --bg: #050505;
        --panel: rgba(20, 0, 5, 0.6);
        --neon-red: #ff0055;
        --neon-green: #00ff9d;
        --text: #ffffff;
        --border: rgba(255, 0, 85, 0.3);
    }

    /* GLOBAL RESET */
    .stApp {
        background-color: var(--bg);
        font-family: 'Courier New', monospace;
    }

    /* BACKGROUND GRID PATTERN */
    .stApp::before {
        content: "";
        position: fixed;
        top: 0; left: 0; width: 100%; height: 100%;
        background-image: 
            linear-gradient(var(--border) 1px, transparent 1px),
            linear-gradient(90deg, var(--border) 1px, transparent 1px);
        background-size: 50px 50px;
        opacity: 0.1;
        pointer-events: none;
    }

    /* HEADER STYLE */
    .header-container {
        padding: 20px;
        border-bottom: 1px solid var(--border);
        margin-bottom: 30px;
        background: rgba(5, 0, 0, 0.8);
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .brand-text {
        font-size: 2rem;
        font-weight: 900;
        letter-spacing: 4px;
        color: #fff;
        text-shadow: 0 0 15px var(--neon-red);
    }
    .status-badge {
        font-size: 0.8rem;
        color: #666;
        border: 1px solid #333;
        padding: 5px 10px;
        border-radius: 20px;
    }
    .status-active { color: var(--neon-red); font-weight: bold; }

    /* METRIC CARDS (Custom HTML) */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid var(--border);
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 15px;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateX(5px);
        border-color: var(--neon-red);
        box-shadow: 0 0 20px rgba(255, 0, 85, 0.1);
    }
    .metric-label {
        font-size: 0.8rem;
        color: #aaa;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #fff;
        margin-top: 5px;
    }
    .val-red { color: var(--neon-red); text-shadow: 0 0 10px var(--neon-red); }
    .val-white { color: #fff; text-shadow: 0 0 10px rgba(255,255,255,0.3); }
    .val-green { color: var(--neon-green); text-shadow: 0 0 10px var(--neon-green); }

    /* STREAMLIT WIDGETS OVERRIDE */
    .stFileUploader {
        border: 2px dashed var(--border);
        padding: 20px;
        border-radius: 10px;
    }
    .stFileUploader:hover {
        border-color: var(--neon-red);
        background: rgba(255, 0, 85, 0.05);
    }
    
    /* HIDE DEFAULT ELEMENTS */
    header {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
</style>
""", unsafe_allow_html=True)

# --- 3. HEADER SECTION ---
st.markdown("""
<div class="header-container">
    <div class="brand-text">HEMOCOUNT<span style="color:#ff0055">.AI</span></div>
    <div class="status-badge">SYSTEM STATUS: <span class="status-active">ONLINE</span></div>
</div>
""", unsafe_allow_html=True)

# --- 4. MODEL LOADING ---
@st.cache_resource
def load_model():
    return YOLO("model.pt")

try:
    model = load_model()
except Exception as e:
    st.error(f"⚠️ MODEL LOAD ERROR: {e}")
    st.stop()

# --- 5. MAIN LAYOUT ---
col_left, col_right = st.columns([2, 1.2])

with col_left:
    st.markdown("### // INPUT_SOURCE")
    uploaded_file = st.file_uploader("Upload Blood Smear Image", type=["jpg", "png", "jpeg", "tif"])

    if uploaded_file is not None:
        # Load and Inference
        image = Image.open(uploaded_file)
        results = model(image)
        res_plotted = results[0].plot() # This draws the boxes
        
        # Display Image
        st.image(res_plotted, caption="SEGMENTATION_OUTPUT", use_container_width=True)
    else:
        # Placeholder when empty
        st.markdown("""
        <div style="height: 400px; border: 1px solid #333; display: flex; align-items: center; justify-content: center; color: #555; border-radius: 10px;">
            WAITING FOR MICROSCOPIC DATA...
        </div>
        """, unsafe_allow_html=True)

with col_right:
    st.markdown("### // DIAGNOSTIC_METRICS")
    
    if uploaded_file is not None:
        # 1. Extract Counts
        boxes = results[0].boxes.cls.tolist()
        count_rbc = boxes.count(0) # Assumes Class 0 = RBC
        count_wbc = boxes.count(1) # Assumes Class 1 = WBC
        count_plt = boxes.count(2) # Assumes Class 2 = Platelets
        total_cells = count_rbc + count_wbc + count_plt

        # 2. Extract REAL Confidence
        conf_scores = results[0].boxes.conf.tolist()
        if len(conf_scores) > 0:
            avg_conf = sum(conf_scores) / len(conf_scores)
            avg_conf_str = f"{avg_conf * 100:.1f}%"
        else:
            avg_conf_str = "0.0%"

        # 3. Inject HTML with REAL Data
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Erythrocytes (RBC)</div>
            <div class="metric-value val-red">{count_rbc}</div>
        </div>
        
        <div class="metric-card">
            <div class="metric-label">Leukocytes (WBC)</div>
            <div class="metric-value val-white">{count_wbc}</div>
        </div>
        
        <div class="metric-card">
            <div class="metric-label">Thrombocytes (PLT)</div>
            <div class="metric-value val-green">{count_plt}</div>
        </div>

        <div style="margin-top: 20px; padding: 15px; background: rgba(0,0,0,0.5); border-left: 3px solid #ff0055;">
            <div style="font-size: 0.8rem; color: #888;">SYSTEM LOG</div>
            <div style="font-family: monospace; color: #ccc; font-size: 0.9rem;">
                > Analysis complete.<br>
                > Total Objects: {total_cells}<br>
                > Mean Confidence: {avg_conf_str}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    else:
        # Empty State for Right Column (Fixed HTML Rendering)
        st.markdown("""
        <div class="metric-card" style="opacity: 0.5;">
            <div class="metric-label">Erythrocytes (RBC)</div>
            <div class="metric-value">--</div>
        </div>
        <div class="metric-card" style="opacity: 0.5;">
            <div class="metric-label">Leukocytes (WBC)</div>
            <div class="metric-value">--</div>
        </div>
        """, unsafe_allow_html=True)

# --- 6. FOOTER ---
st.markdown("""
<div style="position: fixed; bottom: 20px; width: 100%; text-align: center; color: #444; font-size: 0.7rem;">
    MUNTASIR // HEMOCOUNT MODULE V1.0
</div>
""", unsafe_allow_html=True)
