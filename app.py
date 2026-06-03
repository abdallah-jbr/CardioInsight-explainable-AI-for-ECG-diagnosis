import base64
import io
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from api_bassam import run_full_pipeline, get_model
from xai_engine import run_xai, plot_ig_leads_final, plot_ig_metadata_final
from settings import ECG_DISPLAY_DURATION
from ecg_engine import (
    plot_ecg_signal
)


# ── Cached helpers ─────────────────────────────────────────────────────────────

@st.cache_data
def _logo_b64() -> str:
    """Read logo once per session; result is cached by Streamlit."""
    logo_path = Path(__file__).parent / "logo.png"
    return base64.b64encode(logo_path.read_bytes()).decode()


@st.cache_resource
def _cached_model():
    """Load the Keras model once per server process (not on every re-render)."""
    return get_model()


# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="CardioInsight",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Serif+Display&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.main .block-container {
    padding: 0 0 3rem 0;
    max-width: 100%;
}

/* ── Sticky header ── */
.ci-header {
    position: sticky;
    top: 0;
    z-index: 999;
    background: #fff;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1rem 2.5rem 0.8rem 2.5rem;
    border-bottom: 1px solid #dbeafe;
}
.ci-logo-row  { display: flex; align-items: center; gap: 0.6rem; }
.ci-logo-img  {
    width: 40px; height: 40px;
    object-fit: contain;
    border-radius: 8px;
    padding: 2px;
}
.ci-logo-text { font-family: 'DM Serif Display', serif; font-size: 1.75rem;
                color: #1e3a8a; letter-spacing: -0.5px; }
.ci-subtitle  { font-size: 0.78rem; color: #64748b; font-weight: 400; margin-top: -2px; }
.ci-hamburger { font-size: 1.4rem; color: #3b82f6; }

/* ── Disclaimer banner ── */
.ci-disclaimer {
    background: #fff7ed;
    border: 1px solid #fdba74;
    border-radius: 8px;
    padding: 0.5rem 1rem;
    font-size: 0.78rem;
    color: #92400e;
    text-align: center;
    margin: 0.6rem 2.5rem 0 2.5rem;
}

/* ── Section boxes ── */
.ci-ecg-box {
    border: 2px solid #fbbf24;
    border-radius: 12px;
    padding: 0.8rem 1rem;
    background: #fffdf0;
    margin-bottom: 1.2rem;
}
.ci-ecg-title { color: #1d4ed8; font-weight: 600; font-size: 1rem; margin-bottom: 0.6rem; }

.ci-report-box {
    border: 2px solid #38bdf8;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    background: #f0f9ff;
    margin-bottom: 1.2rem;
}
.ci-report-title { color: #1d4ed8; font-weight: 600; font-size: 1rem; margin-bottom: 0.8rem; }

.ci-meta-box {
    border: 2px solid #2563eb;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    background: #eff6ff;
    margin-bottom: 1.2rem;
}
.ci-meta-title { color: #1d4ed8; font-weight: 600; font-size: 1rem; margin-bottom: 0.8rem; }

/* ── Rhythm cards ── */
.ci-rhythm-row  { display: flex; gap: 0.8rem; margin-bottom: 0.8rem; }
.ci-rhythm-card {
    flex: 1;
    background: #fff;
    border: 1px solid #bfdbfe;
    border-radius: 10px;
    padding: 0.7rem 1rem;
}
.ci-rhythm-label { font-size: 0.72rem; color: #64748b; font-weight: 500; margin-bottom: 0.2rem; }
.ci-rhythm-value { font-size: 0.95rem; color: #1e40af; font-weight: 600; }

/* ── Welcome card ── */
.ci-welcome {
    background: #fff;
    border-radius: 14px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.07);
    padding: 3.5rem 2rem;
    text-align: center;
    margin-top: 2rem;
}
.ci-welcome-icon { font-size: 3.5rem; margin-bottom: 1rem; }
.ci-welcome h2   { font-family: 'DM Serif Display', serif; font-size: 1.7rem;
                   color: #1e3a8a; margin-bottom: 0.6rem; }
.ci-welcome p    { color: #64748b; font-size: 0.92rem; line-height: 1.6;
                   max-width: 420px; margin: 0 auto 1.6rem; }

/* ── Prediction badges ── */
.pred-badge    { display: inline-block; padding: 0.22rem 0.75rem; border-radius: 20px;
                 font-size: 0.8rem; font-weight: 600; margin: 0.2rem 0.25rem; }
.pred-positive { background: #fee2e2; color: #b91c1c; border: 1px solid #fca5a5; }
.pred-normal   { background: #dcfce7; color: #166534; border: 1px solid #86efac; }

/* ── About section ── */
.ci-about {
    background: #fff;
    border-radius: 14px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.07);
    padding: 1.2rem 1.6rem;
    margin-top: 1.2rem;
    margin-bottom: 1rem;
}
.ci-about-header { display: flex; align-items: center; gap: 0.5rem;
                   font-weight: 600; font-size: 0.95rem; color: #1e3a8a; margin-bottom: 0.8rem; }
.ci-about-icon   { background: #2563eb; color: #fff; border-radius: 6px;
                   padding: 2px 7px; font-size: 0.8rem; font-weight: 700; }

/* ── Blue primary button ── */
div[data-testid="stButton"] > button[kind="primary"] {
    background: #2563eb !important;
    border-color: #2563eb !important;
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
    background: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
}

/* ── Fixed left column ── */
[data-testid="stHorizontalBlock"] > div:first-child {
    position: sticky;
    top: 75px;
    max-height: calc(100vh - 90px);
    overflow-y: auto;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header                { visibility: hidden; }
div[data-testid="stToolbar"]             { display: none; }
div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stFileUploader"] label  { display: none !important; }
</style>
""", unsafe_allow_html=True)


# ── Sticky header ──────────────────────────────────────────────────────────────
logo_b64 = _logo_b64()
st.markdown(f"""
<div class="ci-header">
  <div>
    <div class="ci-logo-row">
      <img src="data:image/png;base64,{logo_b64}" class="ci-logo-img" />
      <span class="ci-logo-text">CardioInsight</span>
    </div>
    <div class="ci-subtitle">AI-Powered Cardiac Rhythm Classification</div>
  </div>
  <span class="ci-hamburger">☰</span>
</div>
<div class="ci-disclaimer">
  ⚠️ <strong>Research use only.</strong>
  CardioInsight is not a certified medical device and must not be used as a substitute for clinical diagnosis.
  Always consult a qualified physician for medical decisions.
</div>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────
for _k in ["predictions", "report", "signal", "signal_arr", "metadata_arr", "fs", "meta", "analysed"]:
    if _k not in st.session_state:
        st.session_state[_k] = None


# ── Shared About block (rendered once as a helper) ────────────────────────────
def _render_about():
    st.markdown("""
    <div class="ci-about">
      <div class="ci-about-header">
        <span class="ci-about-icon">i</span>
        About CardioInsight
      </div>
    """, unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["CardioInsight", "System function"])
    with tab1:
        st.markdown("""
CardioInsight is an ECG signal analysis application that detects potential heart rhythm abnormalities.

It uses a **hybrid CNN-SE-Transformer deep learning model** trained on the PTB-XL dataset to classify ECG recordings
into five diagnostic categories: **Normal**, **Myocardial Infarction**, **ST/T-Wave Change**,
**Conduction Disturbance**, and **Hypertrophy**.

Model predictions are then passed to a **fine-tuned GPT-4o-mini** to generate structured clinical interpretation reports.
        """)
    with tab2:
        st.markdown("""
**Pipeline overview:**

1. **Input** — Upload a WFDB-format ECG record (`.hea` + `.dat`) and enter patient metadata.
2. **Preprocessing** — Signal loaded via `wfdb`; normalised per-lead; heart rate and rhythm estimated from R-peaks.
3. **Model inference** — Hybrid CNN-SE-Transformer → multi-label probabilities for 5 classes.
4. **Threshold tuning** — Per-class F1-optimal thresholds determine positive labels.
5. **LLM Report** — Positive predictions → fine-tuned GPT-4o-mini → structured clinical report.
6. **Visualisation** — ECG waveform (all 12 leads), lead contribution, metadata chart, rhythm cards.

**Configuration:** Edit `.env` to set model path, API key, and thresholds.
        """)
    st.markdown("</div>", unsafe_allow_html=True)


# ── Layout: fixed left | scrollable right ─────────────────────────────────────
left_col, right_col = st.columns([1, 2.4], gap="large")


# ── LEFT COLUMN — All Inputs ──────────────────────────────────────────────────
with left_col:
    with st.container(border=True):
        st.markdown("**All Inputs**")
        st.markdown("---")

        st.markdown("**Patient Information**")
        age    = st.number_input("Age",         min_value=1,  max_value=99,  value=None, placeholder="Enter age")
        sex    = st.selectbox("Gender",         ["Male", "Female"])
        height = st.number_input("Height (cm)", min_value=50, max_value=250, value=None, placeholder="Enter height")
        weight = st.number_input("Weight (kg)", min_value=2,  max_value=250, value=None, placeholder="Enter weight")
        st.markdown("---")

        st.markdown("**Explainability Method**")
        viz_type = st.selectbox(
            "Visualization Type",
            ["None", "Grad-CAM", "Saliency Maps", "Integrated Grads (IG)"],
        )
        st.markdown("---")

        st.markdown("**ECG Signal Upload**")
        uploaded_hea = st.file_uploader("Upload .hea file", type=["hea"])
        uploaded_dat = st.file_uploader("Upload .dat file", type=["dat"])

        run_btn = st.button("🔍  Analyse ECG", use_container_width=True, type="primary")


# ── RIGHT COLUMN ───────────────────────────────────────────────────────────────
with right_col:

    # Welcome state
    if not run_btn and st.session_state["analysed"] is None:
        st.markdown("""
        <div class="ci-welcome">
          <div class="ci-welcome-icon">🩺</div>
          <h2>Welcome to ECG Analysis</h2>
          <p>Upload an ECG signal file to get started. The system will visualise
             the waveform and provide classification of potential cardiac conditions.</p>
        </div>
        """, unsafe_allow_html=True)
        _render_about()

    # Run pipeline
    if run_btn:
        errors = []
        if not uploaded_hea or not uploaded_dat:
            errors.append("Please upload both the .hea and .dat ECG files.")
        if not age:
            errors.append("Please enter patient age.")

        if errors:
            for e in errors:
                st.error(e)
        else:
            with st.spinner("Running analysis & AI Interpretation…"):
                try:
                    result = run_full_pipeline(
                        hea_bytes = uploaded_hea.read(),
                        hea_name  = uploaded_hea.name,
                        dat_bytes = uploaded_dat.read(),
                        dat_name  = uploaded_dat.name,
                        age       = age,
                        sex       = sex,
                        height    = height,
                        weight    = weight,
                    )

                    from xai_engine import compute_integrated_gradients, get_focus_class
                    
                    model = get_model() 
                    class_idx = get_focus_class(result["predictions"])
                    
                    ig_meta, ig_signal_quick = compute_integrated_gradients(
                        model, 
                        result["metadata_arr"], 
                        result["signal_arr"], 
                        class_idx,
                        n_steps=40 
                    )

                    st.session_state.update({
                        "predictions":  result["predictions"],
                        "report":       result["report"],
                        "signal":       result["signal"],
                        "signal_arr":   result["signal_arr"],
                        "metadata_arr": result["metadata_arr"],
                        "fs":           result["fs"],
                        "meta":         result["meta"],
                        "analysed":     True,
                        "ig_signal_raw": ig_signal_quick, 
                        "results": {
                            "meta": {
                                "meta_importance": ig_meta,
                                "lead_importance": ig_signal_quick 
                            }
                        }
                    })
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")
                    st.code(traceback.format_exc())

        # Results
        if st.session_state["analysed"]:
            preds  = st.session_state["predictions"]
            sig    = st.session_state["signal"]
            fs     = st.session_state["fs"]
            meta   = st.session_state["meta"]
            report = st.session_state["report"]


            # Prediction badges
            badges = "".join(
                f'<span class="pred-badge {"pred-positive" if is_pos else "pred-normal"}">'
                f'{name} — {prob:.0%}</span>'
                for name, prob, is_pos in preds
            )
            st.markdown(f"**Predictions:** {badges}", unsafe_allow_html=True)
            st.markdown("")

            # ECG Signal
            
            st.markdown(
                '<div class="ci-meta-box">'
                f'<div class="ci-meta-title">🔬 Interpretation & Visualization — {viz_type}</div>',
                unsafe_allow_html=True,
            )

            current_sig = st.session_state.get("signal")
            fs = st.session_state.get("fs", 500)

            if viz_type == "None":
                if current_sig is not None:
                    n_leads_actual = current_sig.shape[1]
                    fig_ecg = plot_ecg_signal(current_sig, fs=fs, duration_s=ECG_DISPLAY_DURATION)
                    
                    buf = io.BytesIO()
                    fig_ecg.savefig(buf, format="png", dpi=100, bbox_inches="tight")
                    buf.seek(0)
                    ecg_b64 = base64.b64encode(buf.read()).decode()
                    plt.close(fig_ecg) 
                    
                    st.markdown(
                        f'<div class="ci-ecg-box">'
                        f'<div class="ci-ecg-title">📈 ECG Signal (Raw Waveform)'
                        f'<span style="font-size:0.75rem;font-weight:400;color:#64748b;margin-left:0.5rem;">'
                        f'{n_leads_actual} leads · scroll to view all</span></div>'
                        f'<div style="height:420px;overflow-y:auto;border-radius:8px;">'
                        f'<img src="data:image/png;base64,{ecg_b64}" style="width:100%;display:block;">'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning("No signal data found to display.")

            else:
                xai_figs = {} 
                with st.spinner(f"Computing {viz_type}…"):
                    try:
                        plt.close('all') 
                        xai_figs = run_xai(
                            method       = viz_type,
                            model        = get_model(), 
                            signal_raw   = st.session_state["signal"],
                            signal_arr   = st.session_state["signal_arr"],
                            metadata_arr = st.session_state["metadata_arr"],
                            predictions  = st.session_state["predictions"]
                        )

                        if xai_figs:
                            fig_to_plot = list(xai_figs.values())[0]
                            
                            import io, base64
                            buf = io.BytesIO()
                            fig_to_plot.savefig(buf, format="png", dpi=100, bbox_inches="tight")
                            buf.seek(0)
                            xai_b64 = base64.b64encode(buf.read()).decode()
                            plt.close(fig_to_plot)

                            st.markdown(
                                f'<div class="ci-ecg-box">'
                                f'<div class="ci-ecg-title">🔬 Interpretation: {viz_type}</div>'
                                f'<div style="height:420px;overflow-y:auto;border-radius:8px; background: white;">'
                                f'<img src="data:image/png;base64,{xai_b64}" style="width:100%; display:block;">'
                                f'</div></div>',
                                unsafe_allow_html=True
                            )
                        else:
                            st.info("Generating visualization...")

                    except Exception as xai_exc:
                        st.error(f"XAI Error: {xai_exc}")
            # LLM Report
            st.markdown('<div class="ci-report-box"><div class="ci-report-title">📋 LLM Report</div>',
                        unsafe_allow_html=True)
            st.markdown(report)
            st.markdown("</div>", unsafe_allow_html=True)

            # Metadata Outputs
            st.markdown('<div class="ci-meta-box"><div class="ci-meta-title">📊 Metadata Outputs</div>',
                        unsafe_allow_html=True)

            # Rhythm info cards
            st.markdown(f"""
            <div class="ci-rhythm-row">
            <div class="ci-rhythm-card">
                <div class="ci-rhythm-label">Heart Rhythm</div>
                <div class="ci-rhythm-value">{meta.get("heart_rhythm", "—")}</div>
            </div>
            <div class="ci-rhythm-card">
                <div class="ci-rhythm-label">Rhythm Regularity</div>
                <div class="ci-rhythm-value">{meta.get("rhythm_regularity", "—")}</div>
            </div>
            </div>
            """, unsafe_allow_html=True)

            # Charts + table

            mc1, mc2 = st.columns(2)
            
            ig_results = st.session_state["results"]["meta"]

            with mc1:
                fig_leads = plot_ig_leads_final(st.session_state["ig_signal_raw"]) 
                st.pyplot(fig_leads, use_container_width=True)
                plt.close(fig_leads)

            with mc2:
                fig_meta = plot_ig_metadata_final(ig_results["meta_importance"])
                st.pyplot(fig_meta, use_container_width=True)
                plt.close(fig_meta)

                st.dataframe(
                    pd.DataFrame({
                        "Feature": ["Age", "Sex", "Heart Rate (bpm)"],
                        "Value":   [str(meta["age"]), meta["sex"], f"{meta['hr']} bpm"],
                    }),
                    hide_index=True,
                    use_container_width=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

            
            _render_about()