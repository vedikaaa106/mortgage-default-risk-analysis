
import streamlit as st
import requests
import os

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Mortgage Risk Analyzer",
    page_icon="🏦",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }
    .block-container {
        padding-top: 2rem;
    }
    .hero {
        background: linear-gradient(120deg, #142d4e, #246b8e);
        padding: 28px;
        border-radius: 14px;
        color: white;
        margin-bottom: 25px;
    }
    .hero h1 {
        color: white;
        margin-bottom: 5px;
    }
    .hero p {
        color: #e0edf5;
        margin-bottom: 0;
    }
    .result-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e5eaf0;
    }
    .small-muted {
        color: #64748b;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>Mortgage Default Risk Analyzer</h1>
    <p>AI-powered borrower risk assessment and default probability prediction</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# API CONNECTION
# --------------------------------------------------

try:
    health_response = requests.get(
        f"{API_URL}/health", timeout=5
    )
    health_response.raise_for_status()
    api_status = health_response.json()

    if api_status.get("model_loaded"):
        st.success("Prediction engine connected successfully")
    else:
        st.error("API is running, but the model is not loaded.")

except requests.RequestException:
    st.error(
        "Cannot connect to the prediction API. "
        "Check that the FastAPI server is running."
    )
    st.stop()

# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

try:
    model_info = requests.get(
        f"{API_URL}/model-info", timeout=5
    ).json()

    metrics = requests.get(
        f"{API_URL}/metrics", timeout=5
    ).json()

except requests.RequestException as error:
    st.error(f"Could not retrieve model information: {error}")
    st.stop()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("About the Project")
st.sidebar.write(
    "This application estimates mortgage default risk "
    "using a trained Random Forest classification model."
)

st.sidebar.markdown("---")
st.sidebar.write("**Model:** Random Forest")
st.sidebar.write(
    f"**Decision threshold:** {model_info['selected_threshold']:.2f}"
)
st.sidebar.write("**Dataset:** HMEQ")

# --------------------------------------------------
# BORROWER INPUT FORM
# --------------------------------------------------

st.subheader("Borrower Information")
st.caption(
    "Enter the available borrower details. "
    "Leave unknown numerical values blank."
)

with st.form("borrower_form"):

    st.markdown("#### Loan and Property Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        loan = st.text_input("Loan Amount", placeholder="e.g. 15000")

    with col2:
        mortdue = st.text_input(
            "Mortgage Due", placeholder="e.g. 65000"
        )

    with col3:
        value = st.text_input(
            "Property Value", placeholder="e.g. 100000"
        )

    st.markdown("#### Borrower Profile")

    col1, col2 = st.columns(2)

    with col1:
        reason = st.selectbox(
            "Loan Reason",
            ["Not provided", "HomeImp", "DebtCon"]
        )

    with col2:
        job = st.selectbox(
            "Job Category",
            [
                "Not provided",
                "Other",
                "Office",
                "Mgr",
                "ProfExe",
                "Sales",
                "Self"
            ]
        )

    st.markdown("#### Credit and Financial Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        yoj = st.text_input(
            "Years at Present Job", placeholder="e.g. 5"
        )
        derog = st.text_input(
            "Major Derogatory Reports", placeholder="e.g. 0"
        )
        delinq = st.text_input(
            "Delinquencies", placeholder="e.g. 1"
        )

    with col2:
        clage = st.text_input(
            "Credit Line Age (months)", placeholder="e.g. 120"
        )
        ninq = st.text_input(
            "Recent Credit Inquiries", placeholder="e.g. 2"
        )

    with col3:
        clno = st.text_input(
            "Number of Credit Lines", placeholder="e.g. 10"
        )
        debtinc = st.text_input(
            "Debt-to-Income Ratio", placeholder="e.g. 35"
        )

    submitted = st.form_submit_button(
        "Analyze Default Risk",
        type="primary",
        use_container_width=True
    )

# --------------------------------------------------
# INPUT CONVERSION
# --------------------------------------------------

def parse_number(value, field_name):
    if value.strip() == "":
        return None

    try:
        return float(value)
    except ValueError:
        raise ValueError(
            f"{field_name} must be a valid number."
        )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    try:
        borrower_data = {
            "LOAN": parse_number(loan, "Loan Amount"),
            "MORTDUE": parse_number(mortdue, "Mortgage Due"),
            "VALUE": parse_number(value, "Property Value"),
            "REASON": None if reason == "Not provided" else reason,
            "JOB": None if job == "Not provided" else job,
            "YOJ": parse_number(yoj, "Years at Present Job"),
            "DEROG": parse_number(derog, "Major Derogatory Reports"),
            "DELINQ": parse_number(delinq, "Delinquencies"),
            "CLAGE": parse_number(clage, "Credit Line Age"),
            "NINQ": parse_number(ninq, "Credit Inquiries"),
            "CLNO": parse_number(clno, "Credit Lines"),
            "DEBTINC": parse_number(debtinc, "Debt-to-Income Ratio")
        }

        if not any(v is not None for v in borrower_data.values()):
            st.error("Please enter at least one borrower detail.")
            st.stop()

        with st.spinner("Analyzing borrower profile..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=borrower_data,
                timeout=30
            )

        if response.status_code != 200:
            st.error(f"Prediction failed: {response.text}")
            st.stop()

        result = response.json()

        # -------------------------------
        # RESULTS
        # -------------------------------

        st.markdown("---")
        st.subheader("Risk Assessment Results")

        probability = result["default_probability"]
        prediction = result["prediction_label"]

        if probability < 0.20:
            risk_category = "Low"
        elif probability < 0.50:
            risk_category = "Moderate"
        else:
            risk_category = "High"

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Default Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Non-Default Probability",
                f"{result['non_default_probability'] * 100:.2f}%"
            )

        with col3:
            st.metric(
                "Predicted Outcome",
                prediction
            )

        st.markdown("### Risk Probability")

        st.progress(probability)
        st.caption(
            f"Estimated default probability: {probability * 100:.2f}%"
        )

        st.markdown("### Risk Category")

        if risk_category == "Low":
            st.success("LOW RISK")
        elif risk_category == "Moderate":
            st.warning("MODERATE RISK")
        else:
            st.error("HIGH RISK")

        st.info(
            f"Classification threshold: "
            f"{result['threshold']:.2f}"
        )

        st.caption(
            "Risk categories are descriptive probability bands. "
            "The model's actual classification is determined by "
            "the selected threshold."
        )

        st.markdown("---")
        st.caption(result["disclaimer"])

    except ValueError as error:
        st.error(str(error))

    except requests.RequestException as error:
        st.error(f"Could not contact prediction API: {error}")

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.markdown("---")
st.subheader("Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{metrics['Accuracy'] * 100:.2f}%")
col2.metric("Precision", f"{metrics['Precision'] * 100:.2f}%")
col3.metric("Recall", f"{metrics['Recall'] * 100:.2f}%")
col4.metric("ROC-AUC", f"{metrics['AUC']:.3f}")

st.caption(
    "Performance metrics are based on the model's held-out test dataset."
)

st.markdown("---")
st.caption(
    "Mortgage Default Risk Analysis | "
    "Machine Learning Project | Random Forest"
)
