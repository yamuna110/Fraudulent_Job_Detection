
import streamlit as st
import pandas as pd
import pickle
import re
import os
from datetime import datetime

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Fraudulent Job Detector",
    page_icon="🔍",
    layout="wide"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.block-container {
    padding-top: 2rem;
}
.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #58a6ff;
}
.subtitle {
    color: #b0b8c4;
    font-size: 16px;
}
div[data-testid="stMetric"] {
    background-color: #1c2533;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #34445a;
}
div.stButton > button {
    background-color: #1677ff;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# LOAD MODEL AND VECTORIZER
# -------------------------------

@st.cache_resource
def load_files():

    with open("best_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("tfidf_vectorizer.pkl", "rb") as file:
        tfidf = pickle.load(file)

    return model, tfidf


try:
    model, tfidf = load_files()

except Exception as e:
    st.error("Unable to load the trained model or TF-IDF vectorizer.")
    st.error(str(e))
    st.stop()


# -------------------------------
# TEXT CLEANING
# -------------------------------

def clean_text(text):

    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# -------------------------------
# SESSION HISTORY
# -------------------------------

if "history" not in st.session_state:
    st.session_state.history = []


# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.title("🔍 Job Fraud Detector")

st.sidebar.write("Machine Learning Based Detection System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Job Detection",
        "Model Performance",
        "Prediction History",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.success("Machine Learning Model Loaded")

st.sidebar.caption("Final Year B.Tech Project")


# -------------------------------
# DASHBOARD
# -------------------------------

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Fraudulent Job Advertisement Detector</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Intelligent Machine Learning System for Detecting Fake Job Advertisements</div>',
        unsafe_allow_html=True
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Detection System", "Active")

    col2.metric(
        "ML Algorithm",
        type(model).__name__
    )

    col3.metric(
        "Predictions Made",
        len(st.session_state.history)
    )

    st.divider()

    st.subheader("Welcome to the Detection System")

    st.write("""
    This application uses Natural Language Processing
    and Machine Learning to classify job advertisements.

    Users can enter job advertisement information
    and receive a prediction about whether the advertisement
    is likely genuine or potentially fraudulent.
    """)

    st.info("Select Job Detection from the sidebar to analyze an advertisement.")

    st.subheader("Project Technologies")

    c1, c2, c3, c4 = st.columns(4)

    c1.markdown("### 🐍")
    c1.write("Python")

    c2.markdown("### 🤖")
    c2.write("Machine Learning")

    c3.markdown("### 📊")
    c3.write("TF-IDF")

    c4.markdown("### 🌐")
    c4.write("Streamlit")


# -------------------------------
# JOB DETECTION
# -------------------------------

elif page == "Job Detection":

    st.title("🔎 Job Advertisement Analysis")

    st.write(
        "Enter the job advertisement details below."
    )

    with st.form("job_form"):

        title = st.text_input("Job Title")

        company = st.text_area("Company Profile")

        description = st.text_area("Job Description")

        requirements = st.text_area("Job Requirements")

        benefits = st.text_area("Job Benefits")

        submitted = st.form_submit_button(
            "Analyze Job Advertisement"
        )

    if submitted:

        if not any([
            title.strip(),
            company.strip(),
            description.strip(),
            requirements.strip(),
            benefits.strip()
        ]):

            st.warning("Please enter job advertisement details.")

        else:

            combined_text = (
                title + " " +
                company + " " +
                description + " " +
                requirements + " " +
                benefits
            )

            cleaned_text = clean_text(combined_text)

            features = tfidf.transform([cleaned_text])

            prediction = model.predict(features)[0]

            st.divider()

            if prediction == 1:

                st.error("⚠️ Potentially Fraudulent Job Advertisement")

                st.write(
                    "The model classified this advertisement "
                    "as potentially fraudulent."
                )

                result = "Potentially Fraudulent"

            else:

                st.success("✅ Likely Genuine Job Advertisement")

                st.write(
                    "The model classified this advertisement "
                    "as likely genuine."
                )

                result = "Likely Genuine"

            # Save prediction in session history

            st.session_state.history.append({
                "Date": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                "Job Title": title if title else "Not Provided",
                "Prediction": result
            })

            st.caption(
                "This is an automated model prediction, "
                "not a guarantee of job authenticity."
            )


# -------------------------------
# MODEL PERFORMANCE
# -------------------------------

elif page == "Model Performance":

    st.title("📊 Model Performance Analysis")

    if os.path.exists("evaluation_results.csv"):

        results = pd.read_csv("evaluation_results.csv")

        metric_values = {}

        for _, row in results.iterrows():
            metric_values[row["Metric"]] = float(row["Score"])

        c1, c2, c3, c4 = st.columns(4)

        metrics = [
            ("Accuracy", c1),
            ("Precision", c2),
            ("Recall", c3),
            ("F1 Score", c4)
        ]

        for name, col in metrics:

            if name in metric_values:

                col.metric(
                    name,
                    f"{metric_values[name] * 100:.2f}%"
                )

        st.subheader("Evaluation Metrics")

        chart_data = pd.DataFrame({
            "Metric": list(metric_values.keys()),
            "Score (%)": [
                value * 100
                for value in metric_values.values()
            ]
        })

        st.bar_chart(
            chart_data.set_index("Metric")
        )

    else:

        st.warning(
            "evaluation_results.csv not found. "
            "Run model_evaluation.py first."
        )

    st.divider()

    st.subheader("Machine Learning Model Comparison")

    if os.path.exists("model_results.csv"):

        model_results = pd.read_csv("model_results.csv")

        model_results["Accuracy (%)"] = (
            model_results["Accuracy"] * 100
        )

        st.dataframe(
            model_results,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            model_results.set_index("Model")["Accuracy (%)"]
        )

    else:

        st.warning("model_results.csv not found.")


# -------------------------------
# PREDICTION HISTORY
# -------------------------------

elif page == "Prediction History":

    st.title("📋 Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction History",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info("No predictions have been made in this session yet.")


# -------------------------------
# ABOUT PROJECT
# -------------------------------

elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.subheader(
        "Fraudulent Job Advertisement Detection Using Machine Learning"
    )

    st.write("""
    The main objective of this project is to identify
    potentially fraudulent job advertisements using
    Natural Language Processing and Machine Learning.
    """)

    st.subheader("Project Objectives")

    st.write("""
    1. Analyze job advertisement information.
    2. Clean and preprocess textual data.
    3. Extract important features using TF-IDF.
    4. Train machine learning classification models.
    5. Predict whether a job advertisement is likely genuine
       or potentially fraudulent.
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Pandas
    - Scikit-learn
    - Natural Language Processing
    - TF-IDF Vectorization
    - Logistic Regression
    - Naive Bayes
    - Random Forest
    - Support Vector Machine
    - Streamlit
    """)

    st.subheader("System Workflow")

    st.write("""
    Dataset → Data Preprocessing → TF-IDF Feature Extraction
    → Model Training → Model Evaluation → Web Application
    """)

    st.info(
        "The application provides automated predictions "
        "for educational and research purposes. "
        "Users should independently verify job offers."
    )


# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.caption(
    "Fraudulent Job Advertisement Detection | "
    "Machine Learning Based Final Year Project"
)
