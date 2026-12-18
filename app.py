
import streamlit as st
import pandas as pd
import json
from pathlib import Path
from config import MODEL_FILE, METRICS_FILE
from src.models import predict_email

st.set_page_config(
    page_title="CyberSecure Analytics",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {background:#edf2f8; color:#172b45;}
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#10243e,#1d3b5c);
}
[data-testid="stSidebar"] * {color:white !important;}
.block-container {padding-top:2rem;}
h1 {color:#142d4e; font-weight:750;}
h2,h3 {color:#1d4269;}
p,li {color:#42566f;}
div[data-testid="stMetric"] {
    background:white;
    border:1px solid #dce5ef;
    padding:18px;
    border-radius:12px;
    box-shadow:0 3px 12px rgba(20,45,78,0.06);
}
div[data-testid="stMetricValue"] {color:#173c65;}
.stButton>button {
    background:#1769aa;
    color:white;
    border-radius:8px;
    border:none;
}
.stButton>button:hover {background:#105487;color:white;}
.stTextInput input,.stTextArea textarea {
    background:white;
    border-radius:8px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    import joblib
    if Path(MODEL_FILE).exists():
        return joblib.load(MODEL_FILE)
    return None
model = load_model()
metrics = None

if Path(METRICS_FILE).exists():
    with open(METRICS_FILE, encoding="utf-8") as file:
        metrics = json.load(file)

def analyse_email(subject, body):
    result = predict_email(subject, body, model=model)
    return result["category"], result["confidence"]

def suspicious_email(category):
    return any(
        word in category.lower()
        for word in ["phishing", "fraud", "spam"]
    )

def metric_cards(data):
    columns = st.columns(len(data))
    for column, (name, value) in zip(columns, data.items()):
        column.metric(name, value)

def show_status():
    if model:
        st.success("Trained model loaded successfully.")
    else:
        st.warning("No trained model found. Run python run_pipeline.py first.")


st.sidebar.title("🛡️ CyberSecure")
st.sidebar.caption("EMAIL SECURITY RESEARCH")
st.sidebar.divider()

page = st.sidebar.radio("MAIN MENU", [
    "Dashboard", "Email Detection", "Email Simulation",
    "Model Performance", "About"
])

st.sidebar.divider()
st.sidebar.markdown("**SYSTEM STATUS**")
show_status()
st.sidebar.caption("CyberSecure Analytics Ltd.")
st.sidebar.caption("Research Prototype")


if page == "Dashboard":

    st.title("Email Security Dashboard")
    st.markdown("### Machine Learning-Based Email Phishing Detection")
    st.write("Monitor model performance and explore the email security research prototype.")
    st.divider()

    if metrics:
        metric_cards({
            "MODEL ACCURACY": f"{metrics['accuracy'] * 100:.2f}%",
            "TRAINING EMAILS": f"{metrics.get('training_samples', 0):,}",
            "TEST EMAILS": f"{metrics.get('test_samples', 0):,}"
        })
    else:
        st.warning("Model metrics are not available.")

    st.write("")
    left, right = st.columns([1.5, 1])

    with left:
        st.subheader("Research Overview")
        st.markdown("""
        <div style="background:white;padding:22px;border-radius:12px;
        border-left:5px solid #1769aa;">
        <h4 style="color:#173c65;">Project Purpose</h4>
        <p>This project investigates machine learning techniques for
        identifying potentially suspicious email messages. It analyses
        email text, extracts relevant features and classifies messages
        using a trained model.</p>
        <p>It also explores privacy-aware training through a
        federated learning simulation.</p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.subheader("System Status")
        show_status()
        st.info("Use Email Detection to classify an email.")

    st.write("")
    st.subheader("System Components")

    components = [
        ("01", "Data Processing", "Cleaning, preprocessing, tokenisation and TF-IDF."),
        ("02", "Classification", "Logistic Regression, Random Forest and email prediction."),
        ("03", "Privacy Research", "Federated learning simulation and model aggregation.")
    ]

    columns = st.columns(3)
    for column, item in zip(columns, components):
        number, title, description = item
        with column:
            st.markdown(f"""
            <div style="background:white;padding:18px;border-radius:12px;
            min-height:160px;">
            <h3>{number}</h3>
            <h4 style="color:#1769aa;">{title}</h4>
            <p>{description}</p>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.subheader("Research Objectives")
    st.markdown("""
    1. Develop a machine learning-based phishing detection system.
    2. Explore privacy-aware machine learning techniques.
    3. Create an interactive email classification dashboard.
    4. Evaluate model performance and system limitations.
    """)


elif page == "Email Detection":

    st.title("Email Detection")
    st.write("Submit an email subject and message content for classification.")
    st.divider()

    subject = st.text_input("Email Subject")
    body = st.text_area("Email Body", height=200)

    if st.button("Analyse Email", type="primary"):
        if model and (subject.strip() or body.strip()):
            try:
                category, confidence = analyse_email(subject, body)

                st.subheader("Classification Result")
                metric_cards({
                    "PREDICTED CATEGORY": category,
                    "MODEL CONFIDENCE": f"{confidence * 100:.2f}%"
                })
                st.progress(max(0.0, min(float(confidence), 1.0)))

                if suspicious_email(category):
                    st.error("This email has been classified as potentially suspicious.")
                else:
                    st.success("This email was not classified as suspicious.")

                st.caption("Experimental prediction only. It cannot guarantee that an email is safe or malicious.")

            except Exception as error:
                st.error(f"Prediction error: {error}")
        else:
            st.warning("Check that the model is loaded and email content is entered.")


elif page == "Email Simulation":

    st.title("Email Simulation")
    st.write("Test fictional example emails using the trained classification model.")
    st.info("This simulation does not send emails or connect to real email accounts.")

    examples = {
        "Meeting Reminder": (
            "Weekly Team Meeting",
            "Hello team, our weekly meeting is scheduled for Thursday at 10 AM. "
            "Please review the agenda before the meeting. Regards, Alex."
        ),
        "Account Security Notice": (
            "Important Account Security Notice",
            "We noticed an unusual sign-in attempt on your account. "
            "Please check your account security using your organisation's usual official website."
        ),
        "Prize Notification": (
            "Congratulations on Your Prize",
            "You have been selected for a special prize. "
            "The message requests personal information before the prize can be claimed."
        )
    }

    selected = st.selectbox("Choose an example email", list(examples))
    subject = st.text_input("Email Subject", value=examples[selected][0], key="sim_subject")
    body = st.text_area("Email Content", value=examples[selected][1],
                        height=160, key="sim_body")

    if "simulation_results" not in st.session_state:
        st.session_state.simulation_results = []

    if st.button("Run Simulation", type="primary"):
        if model and (subject.strip() or body.strip()):
            try:
                category, confidence = analyse_email(subject, body)
                suspicious = suspicious_email(category)

                if suspicious:
                    st.error("Potentially Suspicious Email")
                else:
                    st.success("Email Not Flagged as Suspicious")

                metric_cards({
                    "PREDICTED CATEGORY": category,
                    "CONFIDENCE": f"{confidence * 100:.2f}%"
                })

                st.session_state.simulation_results.append({
                    "Email Subject": subject,
                    "Predicted Category": category,
                    "Result": "Suspicious" if suspicious else "Not Flagged",
                    "Confidence": f"{confidence * 100:.2f}%"
                })

            except Exception as error:
                st.error(f"Simulation error: {error}")
        else:
            st.warning("Check that the model is loaded and email content is entered.")

    st.divider()
    st.subheader("Simulation History")
    results = st.session_state.simulation_results

    if results:
        st.dataframe(pd.DataFrame(results), use_container_width=True)
        total = len(results)
        flagged = sum(item["Result"] == "Suspicious" for item in results)

        metric_cards({
            "EMAILS TESTED": total,
            "SUSPICIOUS RESULTS": flagged,
            "NOT FLAGGED": total - flagged
        })

        if st.button("Clear Simulation History"):
            st.session_state.simulation_results = []
            st.rerun()
    else:
        st.caption("No simulation results yet.")


elif page == "Model Performance":

    st.title("Model Performance")
    st.write("Review the evaluation results generated by the research pipeline.")
    st.divider()

    if metrics:
        metric_cards({
            "ACCURACY": f"{metrics['accuracy'] * 100:.2f}%",
            "TRAINING SAMPLES": f"{metrics.get('training_samples', 0):,}",
            "TESTING SAMPLES": f"{metrics.get('test_samples', 0):,}"
        })

        st.subheader("Classification Categories")
        for category in metrics.get("categories", []):
            st.write(f"• {category}")

        matrix = metrics.get("confusion_matrix")
        if matrix:
            st.subheader("Confusion Matrix")
            categories = metrics.get("categories", [])
            st.dataframe(
                pd.DataFrame(matrix, index=categories, columns=categories),
                use_container_width=True
            )
    else:
        st.warning("Model metrics not found. Run python run_pipeline.py first.")

    st.divider()
    st.subheader("Additional Model Evaluation")

    model_files = {
        "Federated Learning": "artifacts/federated_metrics.json",
        "LSTM": "artifacts/lstm_metrics.json",
        "CNN": "artifacts/cnn_metrics.json",
        "DistilBERT": "artifacts/distilbert_metrics.json"
    }

    for name, path in model_files.items():
        with st.expander(name):
            if Path(path).exists():
                with open(path, encoding="utf-8") as file:
                    st.json(json.load(file))
            else:
                st.caption("Evaluation results not available.")


elif page == "About":

    st.title("About the Research Project")

    sections = {
        "Project Background": """
        CyberSecure Analytics Ltd. is a fictional organisation used as
        the context for this academic cybersecurity project.

        The project investigates machine learning for identifying
        potentially suspicious emails and privacy-aware model training.
        """,
        "Dataset": """
        The primary dataset is CEAS 2008. It contains email examples
        labelled as phishing or legitimate.
        """,
        "Technologies Used": """
        - Python, Pandas and NumPy
        - Scikit-learn and Streamlit
        - Natural Language Processing and TF-IDF
        - Logistic Regression and Random Forest
        - Deep learning models
        """,
        "Privacy Approach": """
        A federated learning simulation explores local model training
        and aggregation of model updates. It does not provide a formal
        differential privacy guarantee.
        """,
        "Research Limitations": """
        - Performance depends on dataset quality.
        - Further testing is needed to assess generalisation.
        - Federated learning was simulated locally.
        - This research prototype should not replace professional
          email security software.
        """
    }

    for heading, description in sections.items():
        st.subheader(heading)
        st.write(description)

    st.divider()
    st.info("CyberSecure Analytics — Email Security Research Project.")
