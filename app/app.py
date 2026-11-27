
import sys
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predict import predict_text, predict_file, MODEL_PATH


st.set_page_config(
    page_title="ShebaGo | Banking Support",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main application background */

.stApp {
    background: linear-gradient(135deg, #f1f7fb 0%, #eaf4f8 50%, #f7faff 100%);
}

/* Remove excessive top whitespace */

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

/* Hero section */

.hero {
    padding: 30px 35px;
    border-radius: 22px;
    background: linear-gradient(120deg, #073b4c, #087e8b, #118ab2);
    color: white;
    box-shadow: 0 8px 25px rgba(7, 59, 76, 0.18);
    margin-bottom: 25px;
    position: relative;
}

.hero h1 {
    color: white !important;
    font-size: 2.5rem;
    font-weight: 800;
    margin-bottom: 5px;
}

.hero p {
    color: #e0f7fa !important;
    font-size: 1rem;
    margin-bottom: 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.25);
    padding: 6px 13px;
    border-radius: 20px;
    font-size: 0.8rem;
    margin-top: 15px;
}

/* Section headings */

.section-title {
    color: #073b4c;
    font-size: 1.35rem;
    font-weight: 750;
    margin-bottom: 12px;
}

/* Information cards */

.info-card {
    background: white;
    padding: 18px;
    border-radius: 16px;
    border: 1px solid #dceaf0;
    box-shadow: 0 4px 14px rgba(7,59,76,0.05);
    margin-bottom: 12px;
}

.info-card h4 {
    color: #087e8b;
    margin-bottom: 7px;
}

.info-card p {
    color: #526777;
    font-size: 0.9rem;
}

/* Metrics */

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 15px;
    border: 1px solid #dceaf0;
    box-shadow: 0 4px 12px rgba(7,59,76,0.05);
}

/* Chat messages */

div[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #e0edf2;
    border-radius: 16px;
    padding: 12px;
    margin-bottom: 12px;
    box-shadow: 0 3px 10px rgba(7,59,76,0.04);
}

/* Buttons */

.stButton > button {
    border-radius: 12px;
    border: 1px solid #b7dce5;
    background: white;
    color: #07566a;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #087e8b;
    color: white;
    border-color: #087e8b;
}

/* Primary buttons */

.stButton > button[kind="primary"] {
    background: linear-gradient(120deg, #087e8b, #118ab2);
    color: white;
    border: none;
}

/* Chat input */

div[data-testid="stChatInput"] {
    border-radius: 15px;
}

/* File uploader */

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #83bdca;
    border-radius: 15px;
    padding: 12px;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #e7f3f7, #f4f9fc);
    border-right: 1px solid #d5e8ee;
}

/* Footer */

.footer {
    text-align: center;
    color: #647d89;
    font-size: 0.82rem;
    padding: 15px;
}

/* Small labels */

.muted {
    color: #708692;
    font-size: 0.85rem;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER / HERO
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>💬 ShebaGo</h1>
    <p>
        Your Smart Banking Support Assistant
    </p>
    <div class="hero-tag">
        🇧🇩 Bangla · English · Banglish
    </div>
    <div class="hero-tag">
        🛡️ Digital Fraud Awareness
    </div>
    <div class="hero-tag">
        🤖 NLP-Powered Intent Classification
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL CHECK
# --------------------------------------------------

if not MODEL_PATH.exists():
    st.error(
        "⚠️ The trained model is missing. "
        "Please download and train the model first. "
        "Check README.md for instructions."
    )
    st.stop()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []


def process_query(query):

    st.session_state.history.append({
        "role": "user",
        "content": query
    })

    try:
        result = predict_text(query)

        meta = (
            f"Intent: {result['intent']} | "
            f"Confidence: {result['confidence']:.1%} | "
            f"Human support recommended: "
            f"{'Yes' if result['escalate'] else 'No'}"
        )

        st.session_state.history.append({
            "role": "assistant",
            "content": result["answer"],
            "meta": meta,
            "intent": result["intent"],
            "confidence": result["confidence"],
            "escalate": result["escalate"]
        })

    except Exception as e:

        st.session_state.history.append({
            "role": "assistant",
            "content": f"Sorry, something went wrong: {str(e)}"
        })


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🏦 About ShebaGo")

    st.markdown("""
    <div class="info-card">
        <h4>Smart Banking Assistant</h4>
        <p>
        ShebaGo is an NLP-powered prototype designed
        to assist Bangladeshi users with common banking
        and digital financial service queries.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🌐 Supported Languages")

    st.markdown("""
    - 🇧🇩 Bangla
    - 🇬🇧 English
    - 💬 Banglish
    """)

    st.divider()

    st.markdown("### 🛡️ Security Reminder")

    st.warning("""
    Never share your:

    - PIN
    - OTP
    - Password
    - Full card number
    - Private account information
    """)

    st.divider()

    st.markdown("### 🤖 Model Status")

    st.success("Trained model loaded")

    st.caption(
        "TF-IDF word + character n-grams "
        "with Logistic Regression."
    )

    st.divider()

    st.markdown("### ℹ️ Project Information")

    st.caption(
        "Independent student project. "
        "Not affiliated with any bank or MFS provider."
    )

    st.caption("ShebaGo | Bangladesh 🇧🇩")


# --------------------------------------------------
# MAIN TABS
# --------------------------------------------------

tab1, tab2 = st.tabs([
    "💬 Chat Assistant",
    "📊 Batch Query Testing"
])


# ==================================================
# TAB 1: CHAT ASSISTANT
# ==================================================

with tab1:

    st.markdown(
        '<div class="section-title">How can I help you today?</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="muted">Ask your banking questions in Bangla, English or Banglish.</p>',
        unsafe_allow_html=True
    )

    # Quick question suggestions

    st.markdown("#### ✨ Quick Questions")

    suggestions = [
        "How can I block my debit card?",
        "আমি কীভাবে আমার অ্যাকাউন্ট ব্যালেন্স জানব?",
        "What should I do if I receive a suspicious OTP?",
        "Amar account theke taka kete geche, ki korbo?"
    ]

    col1, col2 = st.columns(2)

    for i, question in enumerate(suggestions):

        with col1 if i % 2 == 0 else col2:

            if st.button(
                f"💡 {question}",
                key=f"suggestion_{i}",
                use_container_width=True
            ):

                process_query(question)
                st.rerun()

    st.divider()

    # Conversation heading

    col1, col2 = st.columns([4, 1])

    with col1:
        st.markdown("### 💬 Conversation")

    with col2:

        if st.button(
            "🗑️ Clear Chat",
            use_container_width=True
        ):

            st.session_state.history = []
            st.rerun()

    # Welcome message

    if not st.session_state.history:

        st.markdown("""
        <div class="info-card">
            <h4>👋 Welcome to ShebaGo!</h4>
            <p>
                I'm your digital banking support assistant.
                Ask me about banking services, transactions,
                account-related issues or digital fraud awareness.
            </p>
            <p>
                You can type in Bangla, English or Banglish.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Display chat history

    for item in st.session_state.history:

        with st.chat_message(item["role"]):

            st.write(item["content"])

            if item.get("meta"):

                st.caption(item["meta"])

                col1, col2 = st.columns(2)

                with col1:
                    st.caption(
                        f"🎯 Intent: {item['intent']}"
                    )

                with col2:
                    st.caption(
                        f"📈 Confidence: {item['confidence']:.1%}"
                    )

                if item.get("escalate"):

                    st.warning(
                        "Human support is recommended "
                        "for this query."
                    )

    # Chat input

    query = st.chat_input(
        "আপনার প্রশ্ন লিখুন... / Type your banking question"
    )

    if query:

        process_query(query)
        st.rerun()


# ==================================================
# TAB 2: BATCH QUERY TESTING
# ==================================================

with tab2:

    st.markdown(
        '<div class="section-title">📊 Batch Prediction Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    Upload multiple banking queries and let ShebaGo
    classify their intents automatically.
    """)

    st.markdown("""
    <div class="info-card">
        <h4>📁 Supported File Formats</h4>
        <p>
            CSV: Must contain a column named <b>text</b>.
            <br>
            TXT: One customer query per line.
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload customer queries",
        type=["csv", "txt"],
        help="Upload a CSV or TXT file containing banking questions."
    )

    if uploaded:

        st.success(
            f"File uploaded successfully: {uploaded.name}"
        )

        if st.button(
            "🚀 Run Batch Predictions",
            type="primary",
            use_container_width=True
        ):

            tmp_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    suffix=Path(uploaded.name).suffix.lower(),
                    dir=ROOT / "data",
                    delete=False
                ) as tmp:

                    tmp.write(uploaded.getvalue())
                    tmp_path = Path(tmp.name)

                with st.spinner(
                    "ShebaGo is analyzing your queries..."
                ):

                    out = predict_file(tmp_path)

                st.session_state.batch_results = out

                st.success(
                    "Batch prediction completed successfully!"
                )

            except Exception as e:

                st.error(f"Prediction failed: {str(e)}")

            finally:

                if tmp_path and tmp_path.exists():
                    tmp_path.unlink()

    # Display batch results

    if "batch_results" in st.session_state:

        out = st.session_state.batch_results

        st.divider()

        st.markdown("### 📈 Prediction Summary")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Queries Processed",
                len(out)
            )

        with col2:

            if "intent" in out.columns:

                st.metric(
                    "Unique Predicted Intents",
                    out["intent"].nunique()
                )

        if "intent" in out.columns:

            st.markdown("### 🎯 Intent Distribution")

            intent_counts = out["intent"].value_counts()

            st.bar_chart(intent_counts)

        st.markdown("### 📋 Detailed Predictions")

        st.dataframe(
            out,
            use_container_width=True,
            hide_index=True
        )

        csv_data = out.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="⬇️ Download Predictions CSV",
            data=csv_data,
            file_name="shebago_predictions.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div class="footer">
    💬 <b>ShebaGo</b> | NLP-Powered Banking Support
    <br><br>
    🇧🇩 Built for Bangladeshi users
    <br>
    Safety Note: ShebaGo provides general guidance only.
    Always verify fees, limits, contact details and account
    actions through official provider channels.
</div>
""", unsafe_allow_html=True)
