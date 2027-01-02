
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
    page_title="JobShield AI | Fraudulent Job Detection",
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

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }

    .hero {
        padding: 30px 32px;
        border-radius: 18px;
        color: white;
        background: linear-gradient(
            115deg, #102b63 0%, #1559a8 55%, #287fe0 100%
        );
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

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2e9f3;
        border-radius: 14px;
        padding: 17px 18px;
        box-shadow: 0 4px 14px rgba(26, 50, 91, .045);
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

    footer {
        visibility: hidden;
    }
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
    st.error(f"Model loading error: {error}")


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------
def clean_text(value):

    value = str(value or "").lower()
    value = re.sub(r"[^a-zA-Z\s]", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def get_prediction_label(prediction):

    return (
        "Potentially Fraudulent"
        if int(prediction) == 1
        else "Likely Genuine"
    )


def get_confidence(features):

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        return float(max(probabilities)) * 100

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
    )

    st.divider()

    if model_loaded:
        st.success("ML model connected")
    else:
        st.error("ML model files not found")

    st.caption("Academic Machine Learning Project")


# ---------------------------------------------------------
# OVERVIEW PAGE
# ---------------------------------------------------------
if page == "Overview":

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">AI-powered job safety workspace</div>
            <h1>Detect Fraudulent Job Advertisements</h1>
            <p>Analyze job advertisements using Machine Learning
            and identify potentially fraudulent postings.</p>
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

    c1.metric(
        "Detection System",
        "Active" if model_loaded else "Unavailable"
    )

    c2.metric("Total Predictions", total)

    c3.metric("Potentially Fraudulent", fraud_count)

    c4.metric("Likely Genuine", genuine_count)

    st.subheader("Start Analyzing")

    left, right = st.columns(2)

    with left:

        st.markdown(
            """
            <div class="info-card">
                <h3>🔎 Job Advertisement Analysis</h3>
                <p>Enter job details and analyze them using
                the trained machine learning model.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:

        st.markdown(
            """
            <div class="info-card">
                <h3>🧠 Machine Learning Workflow</h3>
                <p>Text Cleaning → TF-IDF → Machine Learning
                → Fraud Prediction.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state.history:

        st.subheader("Recent Predictions")

        recent_df = pd.DataFrame(
            st.session_state.history
        ).tail(5).iloc[::-1]

        st.dataframe(
            recent_df,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No predictions yet. Open Analyze a Job to begin."
        )


# ---------------------------------------------------------
# ANALYZE A JOB
# ---------------------------------------------------------
elif page == "Analyze a Job":

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">Advertisement screening</div>
            <h1>Analyze a Job Advertisement</h1>
            <p>Enter job advertisement information below.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("job_analysis_form"):

        col1, col2 = st.columns(2)

        with col1:

            title = st.text_input("Job Title")

            company = st.text_area(
                "Company Profile",
                height=130,
            )

            requirements = st.text_area(
                "Job Requirements",
                height=130,
            )

        with col2:

            description = st.text_area(
                "Job Description",
                height=190,
            )

            benefits = st.text_area(
                "Benefits",
                height=130,
            )

        submitted = st.form_submit_button(
            "🔍 Analyze Advertisement",
            use_container_width=True,
        )

    if submitted:

        combined_text = " ".join(
            [
                title,
                company,
                description,
                requirements,
                benefits,
            ]
        )

        if not combined_text.strip():

            st.warning("Please enter job advertisement details.")

        elif not model_loaded:

            st.error("Machine learning model is unavailable.")

        else:

            cleaned_text = clean_text(combined_text)

            if cleaned_text:

                features = tfidf.transform([cleaned_text])

                prediction = model.predict(features)[0]

                result = get_prediction_label(prediction)

                confidence = get_confidence(features)

                record = {
                    "Date": datetime.now().strftime(
                        "%d-%m-%Y %H:%M:%S"
                    ),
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

        st.subheader("Analysis Result")

        if result_data["result"] == "Potentially Fraudulent":

            st.markdown(
                """
                <div class="result-risk">
                    <strong>⚠️ Potentially Fraudulent Job Advertisement</strong><br>
                    The trained model classified this advertisement
                    as potentially fraudulent. Verify the employer
                    independently.
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:

            st.markdown(
                """
                <div class="result-safe">
                    <strong>✓ Likely Genuine Job Advertisement</strong><br>
                    The trained model classified this advertisement
                    as likely genuine. This does not guarantee authenticity.
                </div>
                """,
                unsafe_allow_html=True,
            )

        if result_data["confidence"] is not None:

            st.metric(
                "Model Prediction Confidence",
                f"{result_data['confidence']:.2f}%"
            )

        st.caption(
            "Automated screening result. Always verify job offers independently."
        )


# ---------------------------------------------------------
# MODEL PERFORMANCE
# ---------------------------------------------------------
elif page == "Model Performance":

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">Evaluation and insights</div>
            <h1>Model Performance</h1>
            <p>Review machine learning evaluation results.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # EVALUATION METRICS
    if os.path.exists("evaluation_results.csv"):

        results = pd.read_csv("evaluation_results.csv")

        if {"Metric", "Score"}.issubset(results.columns):

            metric_values = {
                str(row["Metric"]): float(row["Score"])
                for _, row in results.iterrows()
            }

            metric_cols = st.columns(4)

            for index, metric_name in enumerate(
                ["Accuracy", "Precision", "Recall", "F1 Score"]
            ):

                if metric_name in metric_values:

                    metric_cols[index].metric(
                        metric_name,
                        f"{metric_values[metric_name] * 100:.2f}%"
                    )

            st.subheader("Evaluation Metrics")

            chart_data = pd.DataFrame(
                {
                    "Metric": list(metric_values.keys()),
                    "Score (%)": [
                        value * 100
                        for value in metric_values.values()
                    ],
                }
            )

            st.bar_chart(
                chart_data.set_index("Metric")
            )

            st.dataframe(
                chart_data,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.warning(
                "Check Metric and Score column names in evaluation_results.csv."
            )

    else:

        st.warning("Evaluation results file not found.")

    # MODEL COMPARISON
    st.divider()

    st.subheader("Machine Learning Model Comparison")

    if os.path.exists("model_results.csv"):

        model_results = pd.read_csv("model_results.csv")

        if {"Model", "Accuracy"}.issubset(model_results.columns):

            display_results = model_results.copy()

            display_results["Accuracy (%)"] = (
                display_results["Accuracy"] * 100
            )

            st.dataframe(
                display_results,
                use_container_width=True,
                hide_index=True,
            )

            st.bar_chart(
                display_results.set_index("Model")["Accuracy (%)"]
            )

            best_row = display_results.loc[
                display_results["Accuracy"].idxmax()
            ]

            st.success(
                f"Best accuracy in comparison: "
                f"{best_row['Model']} "
                f"({best_row['Accuracy (%)']:.2f}%)"
            )

        else:

            st.warning(
                "model_results.csv must contain Model and Accuracy columns."
            )

    else:

        st.warning("Model comparison file not found.")

    # CONFUSION MATRIX
    st.divider()

    st.subheader("Confusion Matrix")

    st.write(
        "The confusion matrix displays the correct and incorrect "
        "classifications made by the machine learning model."
    )

    if os.path.exists("confusion_matrix.png"):

        st.image(
            "confusion_matrix.png",
            caption="Fraudulent Job Detection - Confusion Matrix",
            use_container_width=True,
        )

        st.markdown(
            """
            **Understanding the confusion matrix:**

            - **True Positive:** Fraudulent jobs correctly identified.
            - **True Negative:** Genuine jobs correctly identified.
            - **False Positive:** Genuine jobs incorrectly classified as fraudulent.
            - **False Negative:** Fraudulent jobs incorrectly classified as genuine.
            """
        )

    else:

        st.warning(
            "confusion_matrix.png was not found in the repository."
        )


# ---------------------------------------------------------
# PREDICTION HISTORY
# ---------------------------------------------------------
elif page == "Prediction History":

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">Session records</div>
            <h1>Prediction History</h1>
            <p>Review and download analyzed job advertisements.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        total = len(history_df)

        fraud_total = (
            history_df["Prediction"] == "Potentially Fraudulent"
        ).sum()

        genuine_total = total - fraud_total

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Analyzed", total)

        c2.metric("Potentially Fraudulent", int(fraud_total))

        c3.metric("Likely Genuine", int(genuine_total))

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download History as CSV",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv",
        )

        if st.button("Clear Session History"):

            st.session_state.history = []

            st.session_state.last_result = None

            st.rerun()

    else:

        st.info("No predictions recorded in this session yet.")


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
        "The objective of this project is to analyze job advertisement "
        "text and classify it as likely genuine or potentially fraudulent "
        "using Natural Language Processing and a trained machine learning model."
    )

    # PROJECT WORKFLOW
    st.subheader("Project Workflow")

    st.info(
        "Dataset → Data Preprocessing → Text Cleaning → "
        "TF-IDF Feature Extraction → Model Training → "
        "Model Evaluation → Web Application → Prediction"
    )

    # PROJECT ARCHITECTURE
    st.subheader("Project Architecture")

    architecture = """
    digraph JobShield {

        rankdir=TB;

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#DCEBFA",
            color="#2463A6",
            fontname="Arial",
            fontsize=11
        ];

        A [label="Fake Job Postings Dataset"];
        B [label="Data Preprocessing"];
        C [label="Text Cleaning"];
        D [label="TF-IDF Feature Extraction"];
        E [label="Machine Learning Model Training"];
        F [label="Model Evaluation"];
        G [label="Save Trained Model and Vectorizer"];
        H [label="Streamlit Web Application"];
        I [label="Job Advertisement Input"];
        J [label="TF-IDF Transformation"];
        K [label="Machine Learning Prediction"];
        L [label="Likely Genuine / Potentially Fraudulent"];

        A -> B -> C -> D -> E -> F -> G;
        G -> H -> I -> J -> K -> L;
    }
    """

    st.graphviz_chart(
        architecture,
        use_container_width=True,
    )

    st.caption(
        "Architecture of the Fraudulent Job Advertisement "
        "Detection System."
    )

    # TECHNOLOGIES AND OBJECTIVES
    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Technologies Used")

        st.markdown(
            """
            - Python
            - Pandas
            - Scikit-learn
            - Natural Language Processing
            - TF-IDF Vectorization
            - Streamlit
            - GitHub
            - Streamlit Community Cloud
            """
        )

    with col2:

        st.markdown("#### Main Objectives")

        st.markdown(
            """
            1. Analyze job advertisement information.
            2. Clean and preprocess textual data.
            3. Extract features using TF-IDF.
            4. Train and evaluate ML algorithms.
            5. Predict potentially fraudulent advertisements.
            """
        )

    st.subheader("Project Benefits")

    st.markdown(
        """
        - Helps identify suspicious job advertisements.
        - Provides quick automated text classification.
        - Demonstrates practical NLP and ML applications.
        - Supports safer job-search decisions.
        """
    )

    st.warning(
        "This application is an educational screening aid. "
        "Its predictions do not prove whether an employer or job "
        "advertisement is authentic. Always verify independently."
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.divider()

st.caption(
    "JobShield AI | Fraudulent Job Advertisement Detection "
    "| Machine Learning Academic Project"
)
