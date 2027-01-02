import os
import re
import pickle
from datetime import datetime

import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Fraudulent Job Detection | AI Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# CUSTOM STYLING
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #f4f7fb;
        color: #172033;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101c3a 0%, #172b55 100%);
    }
    [data-testid="stSidebar"] * {
        color: #f4f7ff !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        padding: 7px 9px;
        border-radius: 8px;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }

    .hero {
        padding: 30px 32px;
        border-radius: 18px;
        color: white;
        background: linear-gradient(115deg, #102b63 0%, #1559a8 55%, #287fe0 100%);
        box-shadow: 0 10px 28px rgba(24, 77, 145, .16);
        margin-bottom: 22px;
    }
    .hero h1 {
        color: white;
        font-size: 2rem;
        font-weight: 800;
        margin: 0 0 8px 0;
    }
    .hero p {
        color: #e1edff;
        font-size: 1rem;
        margin: 0;
    }
    .eyebrow {
        color: #c7ddff;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .section-title {
        color: #14264a;
        font-size: 1.2rem;
        font-weight: 750;
        margin: 12px 0 8px 0;
    }
    .muted {
        color: #65748b;
        font-size: .9rem;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2e9f3;
        border-radius: 14px;
        padding: 17px 18px;
        box-shadow: 0 4px 14px rgba(26, 50, 91, .045);
    }
    div[data-testid="stMetricLabel"] {
        color: #61718a;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: #14264a;
        font-weight: 800;
    }

    div[data-testid="stForm"] {
        background: white;
        padding: 20px;
        border: 1px solid #e2e9f3;
        border-radius: 15px;
    }
    div.stButton > button,
    div.stFormSubmitButton > button,
    div.stDownloadButton > button {
        border: 0;
        border-radius: 9px;
        min-height: 42px;
        font-weight: 700;
        color: white;
        background: linear-gradient(90deg, #1765c1, #2584e8);
    }
    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover,
    div.stDownloadButton > button:hover {
        color: white;
        border: 0;
        background: #124f9d;
    }

    .result-safe {
        background: #e9f8f0;
        border: 1px solid #a9e4c2;
        border-left: 6px solid #159653;
        color: #125c37;
        padding: 18px;
        border-radius: 12px;
    }
    .result-risk {
        background: #fff0ef;
        border: 1px solid #ffc5c0;
        border-left: 6px solid #d93d36;
        color: #8e2420;
        padding: 18px;
        border-radius: 12px;
    }
    .info-card {
        background: white;
        border: 1px solid #e2e9f3;
        border-radius: 14px;
        padding: 18px;
        height: 100%;
    }
    .info-card h3 {
        color: #17335f;
        font-size: 1rem;
        margin: 0 0 7px 0;
    }
    .info-card p {
        color: #66758c;
        font-size: .88rem;
        margin: 0;
    }
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# LOAD TRAINED MODEL AND TF-IDF VECTORIZER
# ---------------------------------------------------------
@st.cache_resource
def load_files():
    with open("best_model.pkl", "rb") as model_file:
        trained_model = pickle.load(model_file)

    with open("tfidf_vectorizer.pkl", "rb") as vectorizer_file:
        trained_vectorizer = pickle.load(vectorizer_file)

    return trained_model, trained_vectorizer


try:
    model, tfidf = load_files()
    model_loaded = True
except Exception as error:
    model_loaded = False
    model = None
    tfidf = None


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------
def clean_text(value):
    """Clean advertisement text in the same basic way as training preprocessing."""
    value = str(value or "").lower()
    value = re.sub(r"[^a-zA-Z\s]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def get_prediction_label(prediction):
    """Keep the label convention used by the existing app: 1 = fraudulent."""
    return "Potentially Fraudulent" if int(prediction) == 1 else "Likely Genuine"


def get_confidence(features, prediction):
    """Return a confidence value only when the trained model supports it."""
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        return float(max(probabilities)) * 100
    if hasattr(model, "decision_function"):
        # A decision score is not a calibrated probability; do not label it confidence.
        return None
    return None


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ JobShield AI")
    st.caption("Fraudulent Job Advertisement Detection")
    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Analyze a Job",
            "Model Performance",
            "Prediction History",
            "About the Project",
        ],
        label_visibility="visible",
    )

    st.divider()
    if model_loaded:
        st.success("ML model connected")
    else:
        st.error("ML model files not found")

    st.caption("Academic Machine Learning Project")


# ---------------------------------------------------------
# OVERVIEW / DASHBOARD
# ---------------------------------------------------------
if page == "Overview":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">AI-powered job safety workspace</div>
            <h1>Detect Fraudulent Job Advertisements</h1>
            <p>Analyze job-posting text with your trained machine learning model and
            identify advertisements that may require extra verification.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total = len(st.session_state.history)
    fraud_count = sum(
        item["Prediction"] == "Potentially Fraudulent"
        for item in st.session_state.history
    )
    genuine_count = total - fraud_count

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detection system", "Active" if model_loaded else "Unavailable")
    c2.metric("Predictions this session", total)
    c3.metric("Potentially fraudulent", fraud_count)
    c4.metric("Likely genuine", genuine_count)

    st.markdown('<div class="section-title">Start analyzing</div>', unsafe_allow_html=True)
    left, right = st.columns([1.35, 1])

    with left:
        st.markdown(
            """
            <div class="info-card">
                <h3>🔎 Job advertisement analysis</h3>
                <p>Submit the job title, company profile, description, requirements
                and benefits. The application combines the text, applies the
                saved TF-IDF vectorizer and sends the features to the trained model.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Go to job analysis", use_container_width=True):
            st.session_state.navigate_to_analysis = True
            st.rerun()

    with right:
        st.markdown(
            """
            <div class="info-card">
                <h3>🧠 How the system works</h3>
                <p>Job details → Text cleaning → TF-IDF feature extraction →
                Machine learning classification → Prediction result.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state.history:
        st.markdown('<div class="section-title">Recent predictions</div>', unsafe_allow_html=True)
        recent_df = pd.DataFrame(st.session_state.history).tail(5).iloc[::-1]
        st.dataframe(recent_df, use_container_width=True, hide_index=True)
    else:
        st.info("No predictions have been made in this session. Select “Analyze a Job” to begin.")

    if not model_loaded:
        st.warning(
            "The interface is available, but predictions cannot run until "
            "`best_model.pkl` and `tfidf_vectorizer.pkl` are present beside `app.py`."
        )


# ---------------------------------------------------------
# JOB ANALYSIS
# ---------------------------------------------------------
elif page == "Analyze a Job":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">Advertisement screening</div>
            <h1>Analyze a Job Advertisement</h1>
            <p>Enter the available details below. More complete information can help
            the model assess the advertisement text.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("job_analysis_form"):
        col1, col2 = st.columns(2)
        with col1:
            title = st.text_input("Job title", placeholder="e.g. Data Analyst")
            company = st.text_area("Company profile", height=130, placeholder="Enter company information...")
            requirements = st.text_area("Job requirements", height=130, placeholder="Enter required skills and qualifications...")
        with col2:
            description = st.text_area("Job description", height=190, placeholder="Paste the job responsibilities and description...")
            benefits = st.text_area("Benefits", height=130, placeholder="Enter salary, benefits or other details...")

        submitted = st.form_submit_button("🔍 Analyze advertisement", use_container_width=True)

    if submitted:
        combined_text = " ".join([title, company, description, requirements, benefits])
        if not combined_text.strip():
            st.warning("Please enter at least one job advertisement detail.")
        elif not model_loaded:
            st.error("The trained model or TF-IDF vectorizer could not be loaded. Check the required files in your repository.")
        else:
            cleaned_text = clean_text(combined_text)
            if not cleaned_text:
                st.warning("The entered text does not contain usable letters. Please add more job details.")
            else:
                features = tfidf.transform([cleaned_text])
                prediction = model.predict(features)[0]
                result = get_prediction_label(prediction)
                confidence = get_confidence(features, prediction)

                record = {
                    "Date": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                    "Job Title": title.strip() or "Not Provided",
                    "Prediction": result,
                }
                st.session_state.history.append(record)
                st.session_state.last_result = {
                    "result": result,
                    "confidence": confidence,
                    "title": title.strip() or "Not Provided",
                }

    if st.session_state.last_result:
        result_data = st.session_state.last_result
        st.divider()
        st.subheader("Analysis result")

        if result_data["result"] == "Potentially Fraudulent":
            st.markdown(
                """
                <div class="result-risk">
                    <strong>⚠️ Potentially Fraudulent Job Advertisement</strong><br>
                    The trained model classified this advertisement as potentially fraudulent.
                    Verify the employer, contact details and job offer independently.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="result-safe">
                    <strong>✓ Likely Genuine Job Advertisement</strong><br>
                    The trained model classified this advertisement as likely genuine.
                    This result is not a guarantee that the job offer is authentic.
                </div>
                """,
                unsafe_allow_html=True,
            )

        if result_data["confidence"] is not None:
            st.metric("Model prediction confidence", f"{result_data['confidence']:.2f}%")
            st.caption("Confidence is shown only when the saved model provides predict_proba().")
        else:
            st.caption("This model does not expose probability estimates, so no confidence percentage is displayed.")

        st.caption("This is an automated model prediction, not a guarantee of job authenticity.")


# ---------------------------------------------------------
# MODEL PERFORMANCE
# ---------------------------------------------------------
elif page == "Model Performance":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">Evaluation and insights</div>
            <h1>Model Performance</h1>
            <p>Review evaluation metrics and compare the models recorded in your project files.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if os.path.exists("evaluation_results.csv"):
        results = pd.read_csv("evaluation_results.csv")
        if {"Metric", "Score"}.issubset(results.columns):
            metric_values = {
                str(row["Metric"]): float(row["Score"])
                for _, row in results.iterrows()
            }

            metric_cols = st.columns(4)
            for index, metric_name in enumerate(["Accuracy", "Precision", "Recall", "F1 Score"]):
                if metric_name in metric_values:
                    metric_cols[index].metric(metric_name, f"{metric_values[metric_name] * 100:.2f}%")

            st.subheader("Evaluation metrics")
            chart_data = pd.DataFrame(
                {
                    "Metric": list(metric_values.keys()),
                    "Score (%)": [value * 100 for value in metric_values.values()],
                }
            )
            st.bar_chart(chart_data.set_index("Metric"))
            st.dataframe(chart_data, use_container_width=True, hide_index=True)
        else:
            st.warning("evaluation_results.csv must contain columns named Metric and Score.")
    else:
        st.info("Evaluation metrics file not found. Add `evaluation_results.csv` after running your model evaluation script.")

    st.divider()
    st.subheader("Machine learning model comparison")

    if os.path.exists("model_results.csv"):
        model_results = pd.read_csv("model_results.csv")
        if {"Model", "Accuracy"}.issubset(model_results.columns):
            display_results = model_results.copy()
            display_results["Accuracy (%)"] = display_results["Accuracy"] * 100
            st.dataframe(display_results, use_container_width=True, hide_index=True)
            st.bar_chart(display_results.set_index("Model")["Accuracy (%)"])
        else:
            st.warning("model_results.csv must contain columns named Model and Accuracy.")
    else:
        st.info("Model comparison file not found. Add `model_results.csv` if you have saved model comparison results.")


# ---------------------------------------------------------
# PREDICTION HISTORY
# ---------------------------------------------------------
elif page == "Prediction History":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">Session records</div>
            <h1>Prediction History</h1>
            <p>Review and download the advertisements analyzed during this app session.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        total = len(history_df)
        fraud_total = (history_df["Prediction"] == "Potentially Fraudulent").sum()
        genuine_total = total - fraud_total

        c1, c2, c3 = st.columns(3)
        c1.metric("Total analyzed", total)
        c2.metric("Potentially fraudulent", int(fraud_total))
        c3.metric("Likely genuine", int(genuine_total))

        st.dataframe(history_df.iloc[::-1], use_container_width=True, hide_index=True)
        csv_data = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download history as CSV",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv",
        )

        if st.button("Clear session history"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()
    else:
        st.info("No predictions have been recorded in this session yet.")


# ---------------------------------------------------------
# ABOUT THE PROJECT
# ---------------------------------------------------------
elif page == "About the Project":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">Project information</div>
            <h1>About the Project</h1>
            <p>Fraudulent Job Advertisement Detection Using Machine Learning</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write(
        "The objective of this project is to analyze job advertisement text and "
        "classify it as likely genuine or potentially fraudulent using Natural "
        "Language Processing and a trained machine learning model."
    )

    st.subheader("Project workflow")
    st.info(
        "Dataset → Data preprocessing → Text cleaning → TF-IDF feature extraction "
        "→ Model training → Model evaluation → Web application → Prediction"
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Technologies")
        st.markdown(
            "- Python\n"
            "- Pandas\n"
            "- Scikit-learn\n"
            "- Natural Language Processing\n"
            "- TF-IDF Vectorization\n"
            "- Streamlit"
        )
    with col2:
        st.markdown("#### Main objectives")
        st.markdown(
            "1. Analyze job advertisement information.\n"
            "2. Clean and preprocess text data.\n"
            "3. Extract text features using TF-IDF.\n"
            "4. Train and evaluate classification models.\n"
            "5. Predict whether an advertisement may be fraudulent."
        )

    st.warning(
        "The result is a machine learning screening aid for educational and research purposes. "
        "Always verify employers and job offers independently."
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.divider()
st.caption(
    "Fraudulent Job Advertisement Detection | Machine Learning Academic Project"
)
