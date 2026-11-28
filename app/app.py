
import sys
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import predict_text, predict_file, MODEL_PATH


st.set_page_config(
    page_title="ShebaGo | Smart Banking Assistant",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #f4f7fb;
}

/* Remove unnecessary top spacing */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #073b4c, #087e8b, #118ab2);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 5px 18px rgba(7, 59, 76, 0.15);
}

.hero h1 {
    color: white !important;
    font-size: 38px;
    margin-bottom: 5px;
}

.hero p {
    color: #e6f7fa;
    font-size: 16px;
    margin-bottom: 0;
}

/* Section headings */
.section-title {
    color: #073b4c;
    font-size: 22px;
    font-weight: 700;
    margin-bottom: 12px;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: white;
    padding: 17px;
    border-radius: 14px;
    border: 1px solid #e4ebf2;
    box-shadow: 0 2px 7px rgba(0,0,0,0.03);
}

/* Chat messages */
div[data-testid="stChatMessage"] {
    border-radius: 14px;
    border: 1px solid #e8edf3;
    background: white;
    padding: 12px;
    margin-bottom: 10px;
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 42px;
}

/* Upload area */
div[data-testid="stFileUploader"] {
    background: white;
    padding: 15px;
    border-radius: 14px;
    border: 1px dashed #9eb8c7;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #edf4f8;
}

/* Info cards */
.info-card {
    background: white;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #e4ebf2;
    margin-bottom: 12px;
}

.info-card h4 {
    color: #073b4c;
    margin-bottom: 8px;
}

.info-card p {
    color: #526575;
    font-size: 14px;
    margin-bottom: 0;
}

/* Footer */
.footer {
    text-align: center;
    color: #738391;
    font-size: 12px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>💬 ShebaGo</h1>
    <p>
        Your Smart Banking Support Assistant
        <br>
        NLP-Powered Banking Support & Digital Fraud Awareness
        <br>
        <b>Bangla | English | Banglish</b>
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 4. MODEL VALIDATION
# --------------------------------------------------

if not MODEL_PATH.exists():
    st.error(
        "⚠️ The trained ShebaGo model was not found. "
        "Please train the model before launching the application."
    )

    st.info(
        "Run your training script first: "
        "`python -m src.train --config configs/config.yaml`"
    )

    st.stop()


# --------------------------------------------------
# 5. SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0

if "escalated_queries" not in st.session_state:
    st.session_state.escalated_queries = 0

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


# --------------------------------------------------
# 6. HELPER FUNCTIONS
# --------------------------------------------------

def process_query(query):

    query = query.strip()

    if not query:
        return

    st.session_state.history.append({
        "role": "user",
        "content": query
    })

    try:

        result = predict_text(query)

        answer = result.get(
            "answer",
            "Sorry, I could not generate an answer."
        )

        intent = result.get("intent", "Unknown")

        confidence = float(
            result.get("confidence", 0)
        )

        escalate = bool(
            result.get("escalate", False)
        )

        confidence = max(0.0, min(1.0, confidence))

        st.session_state.total_queries += 1

        if escalate:
            st.session_state.escalated_queries += 1

        st.session_state.history.append({
            "role": "assistant",
            "content": str(answer),
            "intent": str(intent),
            "confidence": confidence,
            "escalate": escalate
        })

    except Exception as e:

        st.session_state.history.append({
            "role": "assistant",
            "content": (
                "An unexpected error occurred while processing "
                "your question. Please try again."
            ),
            "error": str(e)
        })


def display_prediction_details(item):

    confidence = item.get("confidence", 0)

    intent = item.get("intent", "Unknown")

    escalate = item.get("escalate", False)

    with st.expander("🔎 View prediction details"):

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted Intent",
                intent
            )

        with col2:
            st.metric(
                "Confidence Score",
                f"{confidence:.1%}"
            )

        st.write("**Model confidence**")

        st.progress(confidence)

        if escalate:
            st.warning(
                "Human support is recommended for this query."
            )
        else:
            st.success(
                "No additional human-support escalation was flagged."
            )

        st.caption(
            "Confidence indicates the model's prediction score, "
            "not the factual correctness of the response."
        )


# --------------------------------------------------
# 7. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🏦 ShebaGo")

    st.caption("Smart Banking Assistant")

    st.divider()

    st.markdown("### About the Project")

    st.write(
        """
        ShebaGo is an educational NLP chatbot designed to
        understand common banking and digital financial
        service questions in Bangladesh.
        """
    )

    st.markdown("### Supported Languages")

    st.markdown("""
    - 🇧🇩 Bangla
    - 🇬🇧 English
    - 💬 Banglish
    - 🔄 Code-mixed queries
    """)

    st.divider()

    st.markdown("### 🛡️ Security Guidelines")

    st.warning(
        """
        Never enter your:

        - PIN
        - OTP
        - Password
        - Full debit/credit card number
        - Private account information
        """
    )

    st.divider()

    st.markdown("### Project Information")

    st.caption("Project: ShebaGo")

    st.caption("Category: Natural Language Processing")

    st.caption("Application: Banking Customer Support")

    st.caption("Technology: Python + Streamlit + Scikit-learn")

    st.divider()

    if st.button(
        "🗑️ Clear Chat History",
        use_container_width=True
    ):

        st.session_state.history = []
        st.rerun()

    st.caption(
        "Independent student project. "
        "Not affiliated with any bank or MFS provider."
    )


# --------------------------------------------------
# 8. DASHBOARD METRICS
# --------------------------------------------------

st.markdown(
    '<div class="section-title">📊 Chatbot Overview</div>',
    unsafe_allow_html=True
)

m1, m2, m3 = st.columns(3)

with m1:
    st.metric(
        "Total Queries",
        st.session_state.total_queries
    )

with m2:
    st.metric(
        "Escalated Queries",
        st.session_state.escalated_queries
    )

with m3:
    st.metric(
        "Supported Languages",
        "3+"
    )

st.divider()


# --------------------------------------------------
# 9. MAIN APPLICATION TABS
# --------------------------------------------------

chat_tab, batch_tab, about_tab = st.tabs([
    "💬 Chat Assistant",
    "📄 Batch Query Testing",
    "ℹ️ About ShebaGo"
])


# ==================================================
# TAB 1: CHAT ASSISTANT
# ==================================================

with chat_tab:

    st.markdown(
        '<div class="section-title">💬 Chat with ShebaGo</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Ask questions about banking services, "
        "account support, cards, transfers and digital safety."
    )

    # Suggested questions

    st.markdown("#### ✨ Try asking")

    suggestions = [
        "How can I check my account balance?",
        "আমার কার্ড হারিয়ে গেছে, কী করব?",
        "How do I report a failed transfer?",
        "bKash e taka pathale taka jay nai",
        "How can I get a mini statement?",
        "What should I do if someone asks for my OTP?"
    ]

    suggestion_cols = st.columns(2)

    for i, suggestion in enumerate(suggestions):

        with suggestion_cols[i % 2]:

            if st.button(
                suggestion,
                key=f"suggestion_{i}",
                use_container_width=True
            ):

                process_query(suggestion)
                st.rerun()

    st.divider()

    # Display chat history

    for item in st.session_state.history:

        with st.chat_message(item["role"]):

            st.write(item["content"])

            if item["role"] == "assistant":

                if item.get("error"):
                    st.error(item["error"])

                elif "confidence" in item:

                    if item.get("escalate"):
                        st.warning(
                            "⚠️ Human support is recommended."
                        )

                    display_prediction_details(item)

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

with batch_tab:

    st.markdown(
        '<div class="section-title">📄 Batch Query Testing</div>',
        unsafe_allow_html=True
    )

    st.write(
        """
        Upload multiple customer queries to evaluate
        ShebaGo's predictions in one operation.
        """
    )

    st.info(
        """
        CSV files must contain a column named `text`.
        TXT files should contain one query per line.
        """
    )

    uploaded_file = st.file_uploader(
        "Upload your customer query file",
        type=["csv", "txt"],
        key="batch_upload"
    )

    if uploaded_file is not None:

        st.success(
            f"Uploaded: {uploaded_file.name}"
        )

        st.caption(
            f"File size: {uploaded_file.size / 1024:.2f} KB"
        )

        if st.button(
            "🚀 Analyze Queries",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "ShebaGo is analyzing your queries..."
                ):

                    suffix = Path(
                        uploaded_file.name
                    ).suffix.lower()

                    with tempfile.NamedTemporaryFile(
                        suffix=suffix,
                        delete=False
                    ) as temp_file:

                        temp_file.write(
                            uploaded_file.getvalue()
                        )

                        temp_path = Path(temp_file.name)

                    try:
                        output = predict_file(temp_path)

                    finally:
                        temp_path.unlink(missing_ok=True)

                if not isinstance(output, pd.DataFrame):
                    output = pd.DataFrame(output)

                st.session_state.batch_output = output

                st.success(
                    "Query analysis completed successfully!"
                )

            except Exception as e:

                st.error(
                    f"Unable to process the uploaded file: {e}"
                )

    # Display batch results

    if "batch_output" in st.session_state:

        output = st.session_state.batch_output

        st.divider()

        st.markdown("### 📊 Analysis Results")

        st.metric(
            "Total Processed Queries",
            len(output)
        )

        st.dataframe(
            output,
            use_container_width=True,
            hide_index=True
        )

        csv_data = output.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="⬇️ Download Prediction Results",
            data=csv_data,
            file_name="shebago_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )


# ==================================================
# TAB 3: ABOUT SHEBAGO
# ==================================================

with about_tab:

    st.markdown(
        '<div class="section-title">ℹ️ About ShebaGo</div>',
        unsafe_allow_html=True
    )

    st.write(
        """
        ShebaGo is an NLP-powered bilingual and code-mixed
        banking support chatbot developed for the Bangladesh
        financial services context.
        """
    )

    st.markdown("### 🎯 Main Objectives")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="info-card">
            <h4>💬 Banking Support</h4>
            <p>
            Understand common banking questions and
            classify customer queries into relevant intents.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h4>🌐 Multilingual Interaction</h4>
            <p>
            Support Bangla, English, Banglish and
            code-mixed customer queries.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <h4>🛡️ Digital Fraud Awareness</h4>
            <p>
            Provide general guidance about suspicious
            requests, OTP safety and digital financial risks.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h4>👨‍💻 Human Support Escalation</h4>
            <p>
            Flag queries that require additional support
            or cannot safely be handled automatically.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Technology Stack")

    tech1, tech2, tech3, tech4 = st.columns(4)

    tech1.info("🐍 Python")
    tech2.info("🧠 Scikit-learn")
    tech3.info("📊 Pandas")
    tech4.info("🌐 Streamlit")

    st.markdown("### ⚠️ Important Limitations")

    st.warning(
        """
        ShebaGo is an educational prototype. It does not
        access real bank accounts, perform transactions,
        verify account balances or connect to bank/MFS APIs.

        Its responses are based on a predefined knowledge
        base and model predictions. Always verify important
        financial information through official provider channels.
        """
    )


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div class="footer">
    <b>ShebaGo</b> · NLP-Powered Banking Support & Digital Fraud Awareness
    <br>
    Built with Python, Scikit-learn and Streamlit
    <br>
    © 2026 | Educational Prototype | Bangladesh
</div>
""", unsafe_allow_html=True)
