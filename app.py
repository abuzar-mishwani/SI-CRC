"""
Executive Web Application for Urdu & Roman Urdu Mental Health Screening
Candidate: Abu Zar Mishwani (M.Phil. CS Scholar, University of Chitral)

Aesthetic Direction:
High-contrast executive technology style inspired by Apple, Linear, and Stripe.
Strictly 3 Colors: #6634f1 (Electric Indigo), #000000 (Pure Black), #ffffff (Pure White).
Zero Unicode emojis. Fully responsive grid. Return button at bottom of results screen.
"""

import os
import streamlit as st
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Page Configuration
st.set_page_config(
    page_title="Urdu Mental Health Screening - Conformal Risk Control",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Robust HTML Renderer: Strips all leading whitespace from every line so Markdown NEVER parses HTML as code blocks
def render_html(html_str: str):
    cleaned = "\n".join(line.strip() for line in html_str.strip().splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)

# High-Contrast Executive CSS (Strictly #6634f1, #000000, #ffffff)
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Urbanist:ital,wght@0,300;0,400;0,500;0,600;0,700;0,800;0,900;1,400;1,700&display=swap');

/* Global Reset: Urbanist entirely */
html, body, [class*="css"], .stApp, * {
    font-family: 'Urbanist', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.stApp {
    background-color: #ffffff !important;
    color: #000000 !important;
}

/* Eliminate all blurry or translucent filters */
* {
    backdrop-filter: none !important;
    box-shadow: none !important;
    text-shadow: none !important;
}

/* Container Centering and Width */
.main .block-container {
    padding-top: 1.75rem !important;
    padding-bottom: 3rem !important;
    max-width: 1240px !important;
    margin: 0 auto !important;
}

/* Typography Hierarchy */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Urbanist', sans-serif !important;
    font-weight: 800 !important;
    color: #000000 !important;
    letter-spacing: -1.2px !important;
}

/* Selectbox */
div[data-baseweb="select"] {
    border: 2px solid #000000 !important;
    border-radius: 12px !important;
    background-color: #ffffff !important;
    min-height: 44px !important;
}

div[data-baseweb="select"] * {
    color: #000000 !important;
    font-family: 'Urbanist', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
}

/* Textarea Input */
.stTextArea textarea {
    font-family: 'Urbanist', sans-serif !important;
    font-size: 1.05rem !important;
    line-height: 1.5 !important;
    color: #000000 !important;
    background-color: #ffffff !important;
    border: 2px solid #000000 !important;
    border-radius: 14px !important;
    padding: 1.1rem 1.25rem !important;
    resize: vertical !important;
}

.stTextArea textarea:focus {
    border: 2px solid #6634f1 !important;
    outline: none !important;
}

/* Buttons Base */
.stButton > button {
    font-family: 'Urbanist', sans-serif !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    border: 2px solid #000000 !important;
    background-color: #ffffff !important;
    color: #000000 !important;
    padding: 0.65rem 1.1rem !important;
    transition: none !important;
    letter-spacing: -0.2px !important;
}

.stButton > button:hover {
    background-color: #000000 !important;
    color: #ffffff !important;
    border: 2px solid #000000 !important;
}

/* Action Primary Button */
.primary-btn > button {
    background-color: #6634f1 !important;
    border: 2px solid #6634f1 !important;
    color: #ffffff !important;
    font-family: 'Urbanist', sans-serif !important;
    font-size: 1.05rem !important;
    font-weight: 800 !important;
    padding: 0.85rem 1.75rem !important;
    border-radius: 14px !important;
    letter-spacing: 0.3px !important;
}

.primary-btn > button:hover {
    background-color: #000000 !important;
    border: 2px solid #000000 !important;
    color: #ffffff !important;
}

/* Full-width Return Button at bottom of results */
.return-btn > button {
    background-color: #000000 !important;
    border: 2px solid #000000 !important;
    color: #ffffff !important;
    font-family: 'Urbanist', sans-serif !important;
    font-size: 1.05rem !important;
    font-weight: 800 !important;
    padding: 0.95rem 1.75rem !important;
    border-radius: 14px !important;
    letter-spacing: 0.5px !important;
    text-transform: uppercase !important;
}

.return-btn > button:hover {
    background-color: #6634f1 !important;
    border: 2px solid #6634f1 !important;
    color: #ffffff !important;
}

/* Card Treatments (Strictly 12px–14px radius) */
.card-black {
    background-color: #000000;
    color: #ffffff;
    border: 2px solid #000000;
    border-radius: 14px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
}

.card-white {
    background-color: #ffffff;
    color: #000000;
    border: 2px solid #000000;
    border-radius: 14px;
    padding: 1.4rem 1.5rem;
    margin-bottom: 1.25rem;
}

.card-indigo {
    background-color: #6634f1;
    color: #ffffff;
    border: 2px solid #6634f1;
    border-radius: 14px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
}

/* Technical Accent Font (Urbanist) */
.mono-label {
    font-family: 'Urbanist', sans-serif !important;
    font-weight: 800 !important;
    font-size: 0.78rem !important;
    text-transform: uppercase !important;
    letter-spacing: 1.2px !important;
}

.mono-value {
    font-family: 'Urbanist', sans-serif !important;
    font-weight: 800 !important;
    font-size: 1.05rem !important;
}

/* Custom Probability Bars */
.prob-track {
    width: 100%;
    height: 12px;
    background-color: #ffffff;
    border: 2px solid #000000;
    border-radius: 6px;
    margin-top: 4px;
    margin-bottom: 12px;
    overflow: hidden;
}

.prob-fill {
    height: 100%;
    background-color: #6634f1;
}

/* Pill Badges */
.pill-black {
    display: inline-block;
    background-color: #000000;
    color: #ffffff;
    font-family: 'Urbanist', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 5px 12px;
    border-radius: 8px;
    text-transform: uppercase;
    white-space: nowrap;
}

.pill-indigo {
    display: inline-block;
    background-color: #6634f1;
    color: #ffffff;
    font-family: 'Urbanist', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 5px 12px;
    border-radius: 8px;
    text-transform: uppercase;
    white-space: nowrap;
}

.pill-white {
    display: inline-block;
    background-color: #ffffff;
    color: #000000;
    border: 2px solid #000000;
    font-family: 'Urbanist', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 5px 12px;
    border-radius: 8px;
    text-transform: uppercase;
    white-space: nowrap;
}

.solid-divider {
    height: 2px;
    background-color: #000000;
    margin: 1.5rem 0;
}

/* Responsive Grid Breakpoints */
@media (max-width: 860px) {
    div[data-testid="column"] {
        min-width: 100% !important;
        margin-bottom: 1.25rem !important;
    }
}
</style>
"""
render_html(CUSTOM_CSS)

MODEL_CONFIGS = {
    "mBERT (Trained on Roman Urdu)": {
        "path": "results/bert-base-multilingual-cased_roman",
        "hf_repo": "mishwani7/mBERT-Roman-Urdu-Mental-Health",
        "lambda_screen": 0.2437,
        "lambda_exact": 0.0720,
        "native_script": "Roman Urdu",
        "desc": "WordPiece tokenizer (119.5k vocab) calibrated on organic Roman Urdu social discourse."
    },
    "mBERT (Trained on Urdu Script)": {
        "path": "results/bert-base-multilingual-cased_urdu",
        "hf_repo": "mishwani7/mBERT-Urdu-Nastaliq-Mental-Health",
        "lambda_screen": 0.2797,
        "lambda_exact": 0.0905,
        "native_script": "Urdu Nastaliq",
        "desc": "WordPiece tokenizer calibrated on Perso-Arabic Nastaliq script."
    },
    "XLM-RoBERTa (Trained on Roman Urdu)": {
        "path": "results/xlm-roberta-base_roman",
        "hf_repo": "mishwani7/XLM-RoBERTa-Roman-Urdu-Mental-Health",
        "lambda_screen": 0.3081,
        "lambda_exact": 0.0895,
        "native_script": "Roman Urdu",
        "desc": "SentencePiece BPE (250k vocab) calibrated on Roman Urdu."
    },
    "XLM-RoBERTa (Trained on Urdu Script)": {
        "path": "results/xlm-roberta-base_urdu",
        "hf_repo": "mishwani7/XLM-RoBERTa-Urdu-Nastaliq-Mental-Health",
        "lambda_screen": 0.2974,
        "lambda_exact": 0.0745,
        "native_script": "Urdu Nastaliq",
        "desc": "SentencePiece BPE calibrated on Perso-Arabic Nastaliq script."
    },
}

LABELS = ["Non-Depression", "Mild Depression", "Moderate Depression", "Severe Depression"]

@st.cache_resource
def get_model(model_path: str, hf_repo: str = None):
    if os.path.exists(model_path):
        target = model_path
        local_only = True
    else:
        target = hf_repo if hf_repo else model_path
        local_only = False
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=local_only)
    model = AutoModelForSequenceClassification.from_pretrained(target, local_files_only=local_only)
    model.eval()
    return tokenizer, model

def detect_script(text: str) -> str:
    urdu_chars = [c for c in text if '\u0600' <= c <= '\u06FF']
    if len(urdu_chars) > len(text) * 0.2:
        return "Urdu Nastaliq"
    return "Roman Urdu"

# Session State Initialization
if "text_input" not in st.session_state:
    st.session_state["text_input"] = "Kai hafton se mera dil kisi kaam mein nahi lagta. Har waqt udaasi aur mayoosi rehti hai. Kisi se milne ka dil nahi karta aur mujhe lagta hai ke meri zindagi mein ab kuch bhi behtar nahi hoga."

if "view" not in st.session_state:
    st.session_state["view"] = "input"

if "selected_model_name" not in st.session_state:
    st.session_state["selected_model_name"] = list(MODEL_CONFIGS.keys())[0]

# ==============================================================================
# VIEW 1: INPUT & CONFIGURATION STUDIO
# ==============================================================================
if st.session_state["view"] == "input":

    # Header
    render_html("""
    <div style="margin-bottom: 1.25rem;">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 1rem;">
            <div>
                <div class="mono-label" style="color: #6634f1; margin-bottom: 0.25rem;">
                    M.Phil. CS Research / University of Chitral
                </div>
                <div style="font-size: 2.1rem; font-weight: 800; letter-spacing: -1.8px; color: #000000; line-height: 1.15;">
                    Reliable Mental Health Screening Platform
                </div>
                <div style="font-size: 0.95rem; color: #000000; font-weight: 500; margin-top: 0.25rem;">
                    Distribution-Free Conformal Risk Control for Urdu & Roman Urdu Text
                </div>
            </div>
            <div style="display: flex; gap: 0.5rem; flex-wrap: wrap; align-items: center; margin-top: 0.25rem;">
                <span class="pill-black">Target Risk: &alpha; &le; 0.05</span>
                <span class="pill-indigo">Finite-Sample Guaranteed</span>
            </div>
        </div>
    </div>
    <div class="solid-divider" style="margin-top: 0.75rem; margin-bottom: 1.5rem;"></div>
    """)

    input_col, meta_col = st.columns([7, 3], gap="large")

    with input_col:
        render_html('<div class="mono-label" style="color: #000000; margin-bottom: 0.5rem;">Select Preset or Enter Statement:</div>')
        
        # 4 Quick-Click Preset Chips
        chip_cols = st.columns(4)
        with chip_cols[0]:
            if st.button("Sample 1: Severe (Roman)", use_container_width=True):
                st.session_state["text_input"] = "Kai hafton se mera dil kisi kaam mein nahi lagta. Har waqt udaasi aur mayoosi rehti hai. Kisi se milne ka dil nahi karta aur mujhe lagta hai ke meri zindagi mein ab kuch bhi behtar nahi hoga."
                st.rerun()

        with chip_cols[1]:
            if st.button("Sample 2: Normal (Roman)", use_container_width=True):
                st.session_state["text_input"] = "aaj ka din bohot acha guzra doston k sath"
                st.rerun()

        with chip_cols[2]:
            if st.button("Sample 3: Severe (Nastaliq)", use_container_width=True):
                st.session_state["text_input"] = "کئی ہفتوں سے میرا دل کسی کام میں نہیں لگتا۔ ہر وقت اداسی اور مایوسی رہتی ہے۔ کسی سے ملنے کا دل نہیں کرتا اور مجھے لگتا ہے کہ زندگی میں کچھ بہتر نہیں ہوگا۔"
                st.rerun()

        with chip_cols[3]:
            if st.button("Sample 4: Normal (Nastaliq)", use_container_width=True):
                st.session_state["text_input"] = "آج کا دن بہت پرسکون رہا الحمدللہ"
                st.rerun()

        render_html('<div style="height: 6px;"></div>')

        # Main Textarea
        user_text = st.text_area(
            "Input Statement Content:",
            value=st.session_state["text_input"],
            height=130,
            placeholder="Type or paste any textual statement in Roman Urdu or Urdu Nastaliq...",
            label_visibility="collapsed"
        )
        st.session_state["text_input"] = user_text

        # Action Button to go to Results Screen
        st.markdown('<div class="primary-btn" style="margin-top: 0.75rem;">', unsafe_allow_html=True)
        if st.button("EVALUATE CONFORMAL SCREENING RISK", use_container_width=True):
            if st.session_state["text_input"].strip():
                st.session_state["view"] = "results"
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    with meta_col:
        render_html('<div class="mono-label" style="color: #000000; margin-bottom: 0.5rem;">Architecture Selection:</div>')
        selected_model_name = st.selectbox(
            "Select Active Checkpoint:",
            list(MODEL_CONFIGS.keys()),
            index=list(MODEL_CONFIGS.keys()).index(st.session_state["selected_model_name"]),
            label_visibility="collapsed"
        )
        st.session_state["selected_model_name"] = selected_model_name
        model_cfg = MODEL_CONFIGS[selected_model_name]

        # Live Script Detection on typed text
        current_script = detect_script(st.session_state["text_input"]) if st.session_state["text_input"].strip() else "Undetected"
        is_match = (current_script == model_cfg["native_script"])
        domain_badge = '<span class="pill-indigo" style="font-size: 0.7rem;">In-Domain</span>' if is_match else '<span class="pill-white" style="font-size: 0.7rem;">Cross-Script Shift</span>'

        render_html(f"""
        <div class="card-white" style="padding: 1.15rem; margin-top: 0.4rem; margin-bottom: 0;">
            <div class="mono-label" style="color: #6634f1; margin-bottom: 0.25rem;">Active Checkpoint Spec</div>
            <div style="font-size: 0.95rem; font-weight: 700; color: #000000; margin-bottom: 0.4rem;">{model_cfg['native_script']} Model</div>
            <div style="font-size: 0.8rem; font-weight: 500; color: #000000; line-height: 1.4; margin-bottom: 0.75rem;">
                {model_cfg['desc']}
            </div>
            <div style="border-top: 1px solid #000000; padding-top: 0.5rem; display: flex; justify-content: space-between; align-items: center;">
                <span class="mono-label" style="font-size: 0.7rem; color: #000000;">Input Script:</span>
                <span class="pill-black" style="font-size: 0.7rem;">{current_script}</span>
            </div>
            <div style="margin-top: 0.4rem; display: flex; justify-content: space-between; align-items: center;">
                <span class="mono-label" style="font-size: 0.7rem; color: #000000;">Domain Status:</span>
                {domain_badge}
            </div>
        </div>
        """)

# ==============================================================================
# VIEW 2: DEDICATED RESULTS SCREEN (FULLY RESPONSIVE)
# ==============================================================================
elif st.session_state["view"] == "results":
    user_text = st.session_state["text_input"].strip()
    selected_model_name = st.session_state["selected_model_name"]
    model_cfg = MODEL_CONFIGS[selected_model_name]

    # Clean Top Status Bar
    render_html(f"""
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.75rem; margin-bottom: 0.5rem;">
        <div>
            <span class="mono-label" style="color: #6634f1; font-size: 0.85rem;">Evaluation Results</span>
        </div>
        <div>
            <span class="mono-label" style="color: #000000; margin-right: 6px;">Active Engine:</span>
            <span class="pill-black">{selected_model_name}</span>
        </div>
    </div>
    <div class="solid-divider" style="margin-top: 0.5rem; margin-bottom: 1.25rem;"></div>
    """)

    # Inference Execution
    with st.spinner("Processing neural forward pass and conformal risk control..."):
        tokenizer, model = get_model(model_cfg["path"], model_cfg.get("hf_repo"))
        detected_script = detect_script(user_text)
        
        inputs = tokenizer(user_text, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).squeeze().numpy()
        
        pred_idx = int(np.argmax(probs))
        top_class = LABELS[pred_idx]
        top_prob = float(probs[pred_idx])
        
        # Conformal Cutoffs
        thresh_screen = float(model_cfg["lambda_screen"])
        thresh_exact = float(model_cfg["lambda_exact"])
        
        set_screen = [LABELS[i] for i, p in enumerate(probs) if p >= thresh_screen]
        set_exact = [LABELS[i] for i, p in enumerate(probs) if p >= thresh_exact]
        
        # Conformal Screening Set Evaluation
        positive_in_screen = [lbl for lbl in set_screen if lbl in ["Mild Depression", "Moderate Depression", "Severe Depression"]]
        has_severe_or_mod = any(lbl in ["Moderate Depression", "Severe Depression"] for lbl in set_screen)
        is_cross_script = (detected_script != model_cfg["native_script"])

        if has_severe_or_mod or top_class in ["Moderate Depression", "Severe Depression"]:
            assessment_badge = '<span class="pill-black" style="padding: 6px 14px; font-size: 0.78rem;">High-Severity Signal</span>'
            assessment_title = "HIGH-SEVERITY SCREENING SIGNAL DETECTED"
            assessment_desc = "The conformal screening set includes moderate or severe depressive categories. Under the calibrated screening loss formulation, this statement warrants clinical prioritization."
            assessment_card_class = "card-indigo"

        elif len(positive_in_screen) > 0:
            assessment_badge = '<span class="pill-white" style="padding: 6px 14px; font-size: 0.78rem;">Positive Screening Signal</span>'
            assessment_title = "POSITIVE SCREENING SIGNAL DETECTED"
            assessment_desc = "The conformal screening set includes positive depressive categories (e.g., Mild Depression). To maintain the target False Negative Rate bound below 5%, this statement is not cleared as non-depressive."
            assessment_card_class = "card-black"

        else:
            if is_cross_script:
                assessment_badge = '<span class="pill-black" style="padding: 6px 14px; font-size: 0.78rem;">Reliability Warning</span>'
                assessment_title = "CROSS-SCRIPT RELIABILITY WARNING"
                assessment_desc = "The prediction set contains only the Non-Depression class. However, this input differs from the model's training script. The in-domain conformal risk guarantee does not automatically hold under this distribution shift. Do not interpret this result as verified non-depressive evidence."
                assessment_card_class = "card-white"
            else:
                assessment_badge = '<span class="pill-indigo" style="padding: 6px 14px; font-size: 0.78rem;">In-Domain Cleared</span>'
                assessment_title = "NON-DEPRESSIVE SCREENING RESULT"
                assessment_desc = "The conformal prediction set exclusively contains Non-Depression. Under in-domain benchmark assumptions, the statement is cleared for routine monitoring within the target error bound."
                assessment_card_class = "card-white"

    # Evaluated Statement Context Box
    render_html(f"""
    <div class="card-white" style="padding: 1rem 1.25rem; margin-bottom: 1.25rem;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem;">
            <span class="mono-label" style="color: #6634f1;">Evaluated Statement</span>
            <span class="pill-black">{detected_script}</span>
        </div>
        <div style="font-size: 1.05rem; font-weight: 600; color: #000000; line-height: 1.45;">
            "{user_text}"
        </div>
    </div>
    """)

    # Primary Assessment Banner
    render_html(f"""
    <div class="{assessment_card_class}" style="padding: 1.6rem 2rem; margin-bottom: 1.5rem;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
            <span class="mono-label" style="letter-spacing: 1.5px;">Experimental Screening Assessment</span>
            {assessment_badge}
        </div>
        <div style="font-size: 1.75rem; font-weight: 800; letter-spacing: -1.2px; line-height: 1.15;">
            {assessment_title}
        </div>
        <div style="font-size: 0.95rem; font-weight: 500; margin-top: 0.5rem; line-height: 1.45;">
            {assessment_desc}
        </div>
    </div>
    """)

    # Balanced 3-Column Metrics Grid (Equal 1:1:1 weighting for clean responsive fit)
    col_sets, col_probs, col_audit = st.columns([1, 1, 1], gap="medium")

    # Column 1: Conformal Safety Sets
    with col_sets:
        if set_screen:
            screen_tags = "".join(f'<span class="pill-indigo" style="margin-right: 5px; margin-bottom: 6px; font-size: 0.72rem;">{s}</span>' for s in set_screen)
        else:
            screen_tags = '<span class="pill-white">Empty Set (Model Uncertainty)</span>'

        if set_exact:
            exact_tags = "".join(f'<span class="pill-black" style="margin-right: 5px; margin-bottom: 6px; font-size: 0.72rem;">{s}</span>' for s in set_exact)
        else:
            exact_tags = '<span class="pill-white">Empty Set</span>'

        render_html(f"""
        <div class="card-white" style="height: 100%; min-height: 400px; display: flex; flex-direction: column; justify-content: space-between;">
            <div>
                <div class="mono-label" style="color: #6634f1; margin-bottom: 0.85rem;">1. Conformal Prediction Sets</div>
                
                <div style="margin-bottom: 1.15rem;">
                    <div class="mono-label" style="font-size: 0.7rem; color: #000000; margin-bottom: 0.35rem;">Screening Set (C_screen):</div>
                    <div style="display: flex; flex-wrap: wrap; margin-bottom: 0.35rem;">
                        {screen_tags}
                    </div>
                    <div class="mono-label" style="font-size: 0.68rem; color: #000000;">
                        Cutoff: p &ge; {thresh_screen:.4f} &bull; Risk: &alpha; &le; 0.05
                    </div>
                </div>
                
                <div style="border-top: 2px solid #000000; padding-top: 0.85rem; margin-bottom: 1rem;">
                    <div class="mono-label" style="font-size: 0.7rem; color: #000000; margin-bottom: 0.35rem;">Exact Severity Set (C_exact):</div>
                    <div style="display: flex; flex-wrap: wrap; margin-bottom: 0.35rem;">
                        {exact_tags}
                    </div>
                    <div class="mono-label" style="font-size: 0.68rem; color: #6634f1;">
                        Cutoff: p &ge; {thresh_exact:.4f}
                    </div>
                </div>
            </div>

            <div style="border: 2px solid #000000; border-radius: 10px; padding: 0.75rem 0.9rem; background-color: #ffffff; margin-top: auto;">
                <div class="mono-label" style="font-size: 0.7rem; color: #000000; margin-bottom: 3px;">Conformal Guarantee</div>
                <div style="font-size: 0.78rem; font-weight: 600; color: #000000; line-height: 1.35;">
                    Outputs candidate severity categories with distribution-free finite-sample risk control.
                </div>
            </div>
        </div>
        """)

    # Column 2: Probability Distribution (Responsive & Zero Text-Wrapping)
    with col_probs:
        bars_html = []
        for lbl, prob in zip(LABELS, probs):
            pct = prob * 100
            is_winner = (lbl == LABELS[pred_idx])
            lbl_color = "#6634f1" if is_winner else "#000000"
            bars_html.append(f"""
            <div style="display: flex; justify-content: space-between; align-items: baseline;">
                <span style="font-weight: 700; font-size: 0.84rem; color: {lbl_color};">{lbl}</span>
                <span style="font-weight: 800; font-size: 0.88rem; color: {lbl_color};">{pct:.1f}%</span>
            </div>
            <div class="prob-track">
                <div class="prob-fill" style="width: {pct}%;"></div>
            </div>
            """)
        all_bars = "".join(bars_html)

        render_html(f"""
        <div class="card-white" style="height: 100%; min-height: 400px; display: flex; flex-direction: column; justify-content: space-between;">
            <div>
                <div class="mono-label" style="color: #6634f1; margin-bottom: 0.85rem;">2. Probability Distribution</div>
                {all_bars}
            </div>

            <div style="border-top: 2px solid #000000; padding-top: 0.85rem; margin-top: auto;">
                <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.45rem;">
                    <span class="mono-label" style="font-size: 0.7rem; color: #000000;">Top Point Guess</span>
                    <span style="font-weight: 800; font-size: 0.95rem; color: #6634f1;">{probs[pred_idx]*100:.1f}%</span>
                </div>
                <div style="background-color: #000000; color: #ffffff; border-radius: 8px; padding: 7px 12px; font-weight: 800; font-size: 0.82rem; text-align: center; text-transform: uppercase; letter-spacing: 0.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">
                    {LABELS[pred_idx]}
                </div>
            </div>
        </div>
        """)

    # Column 3: Statistical Audit
    with col_audit:
        if not is_cross_script:
            audit_title = "In-Domain Evaluation"
            audit_pill = '<span class="pill-indigo">Benchmark Valid</span>'
            audit_desc = "Distributional exchangeability is assumed under identical script conditions. Target screening risk is bounded at &alpha; &le; 0.05 on the benchmark partition."
            action_text = "Maintain standard single-model inference pipeline."
        else:
            audit_title = "Cross-Script Domain Shift"
            audit_pill = '<span class="pill-black">Shift Detected</span>'
            audit_desc = "Input script differs from the model's training distribution. In experimental trials, cross-script transfer caused empirical risk violations up to 81.71% due to subword token fragmentation."
            action_text = f"Route input to dedicated {detected_script} dual-head pipeline."

        render_html(f"""
        <div class="card-white" style="height: 100%; min-height: 400px; display: flex; flex-direction: column; justify-content: space-between;">
            <div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem;">
                    <span class="mono-label" style="color: #6634f1;">3. Statistical Audit</span>
                    {audit_pill}
                </div>
                
                <div style="font-size: 1.05rem; font-weight: 800; color: #000000; margin-bottom: 0.45rem; letter-spacing: -0.5px;">
                    {audit_title}
                </div>
                
                <div style="font-size: 0.82rem; font-weight: 500; color: #000000; line-height: 1.45; margin-bottom: 1rem;">
                    {audit_desc}
                </div>
            </div>

            <div style="border-top: 2px solid #000000; padding-top: 0.85rem; margin-top: auto;">
                <div class="mono-label" style="font-size: 0.7rem; color: #000000; margin-bottom: 0.45rem;">Recommended Architecture</div>
                <div style="background-color: #6634f1; color: #ffffff; border-radius: 8px; padding: 7px 12px; font-weight: 800; font-size: 0.82rem; text-align: center; letter-spacing: 0.2px;">
                    {action_text}
                </div>
            </div>
        </div>
        """)

    # Solid Divider before Return Action
    render_html('<div class="solid-divider" style="margin-top: 2.25rem; margin-bottom: 1.5rem;"></div>')

    # PROMINENT FULL-WIDTH RETURN BUTTON AT THE BOTTOM OF THE RESULT SCREEN
    st.markdown('<div class="return-btn">', unsafe_allow_html=True)
    if st.button("RETURN TO INPUT STUDIO", use_container_width=True):
        st.session_state["view"] = "input"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
