import streamlit as st
import pandas as pd
import numpy as np
import textwrap
import plotly.express as px
import joblib
import os

st.set_page_config(
    page_title="MaintenAI 360",
    page_icon="⚙️",
    layout="wide"
)

# Load trained model
MODEL_PATH = "models/failure_model.pkl"
DIAGNOSIS_PATH = "models/diagnosis_models.pkl"

@st.cache_resource
def load_diagnosis_models():
    return joblib.load(DIAGNOSIS_PATH)

diagnosis_models = None

if os.path.exists(DIAGNOSIS_PATH):
    diagnosis_models = load_diagnosis_models()
THRESHOLD_PATH = "models/best_threshold.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = None
if os.path.exists(MODEL_PATH):
    model = load_model()

threshold = 0.7
if os.path.exists(THRESHOLD_PATH):
    threshold = float(joblib.load(THRESHOLD_PATH))

# Styling
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

/* Main headings */
h1 {
    color: #38BDF8 !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #E2E8F0 !important;
    font-weight: 700 !important;
}

/* Normal text */
p, label, .stMarkdown, li {
    color: #E2E8F0 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111827;
}

section[data-testid="stSidebar"] * {
    color: #F1F5F9 !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #334155;
}

div[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

div[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
}

/* Select boxes and number inputs */
.stSelectbox label, .stNumberInput label {
    color: #F8FAFC !important;
}

/* Buttons */
.stButton > button {
    background-color: #0284C7;
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

/* Captions */
.stCaption, small {
    color: #94A3B8 !important;
}


/* White notification boxes with black text */
div[data-testid="stAlert"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
}

/* Force all notification text to black */
div[data-testid="stAlert"] * {
    color: #111827 !important;
    opacity: 1 !important;
}

/* File uploader text */
div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] span,
div[data-testid="stFileUploader"] small,
div[data-testid="stFileUploader"] section,
div[data-testid="stFileUploader"] button {
    color: #111827 !important;
}

/* File uploader background */
div[data-testid="stFileUploader"] section {
    background-color: #FFFFFF !important;
    border: 1px dashed #94A3B8 !important;
    border-radius: 10px !important;
}

/* Download button */
div[data-testid="stDownloadButton"] button {
    background-color: #FFFFFF !important;
    color: #111827 !important;
    border: 1px solid #CBD5E1 !important;
    font-weight: 700 !important;
}

/* Download button text */
div[data-testid="stDownloadButton"] button p,
div[data-testid="stDownloadButton"] button span {
    color: #111827 !important;
}
/* Upload box background */
div[data-testid="stFileUploader"] section {
    background-color: #FFFFFF !important;
    border: 1px dashed #94A3B8 !important;
    border-radius: 10px !important;
}

/* Upload label and drag-and-drop text */
div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] *,
div[data-testid="stFileUploader"] section *,
div[data-testid="stFileUploader"] small,
div[data-testid="stFileUploader"] span,
div[data-testid="stFileUploader"] button {
    color: #111827 !important;
}

/* Upload button */
div[data-testid="stFileUploader"] button {
    background-color: #E2E8F0 !important;
    border: 1px solid #CBD5E1 !important;
}
/* Force What-If Simulator button text to black */
div[data-testid="stButton"] button {
    color: #111827 !important;
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    font-weight: 700 !important;
}

div[data-testid="stButton"] button p,
div[data-testid="stButton"] button span,
div[data-testid="stButton"] button div {
    color: #111827 !important;
}
/* Force all Streamlit button text to black */
.stButton button,
.stButton button *,
div[data-testid="stButton"] button,
div[data-testid="stButton"] button * {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* Keep button background white */
.stButton button,
div[data-testid="stButton"] button {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
}
/* Make Risk Difference metric delta black */
div[data-testid="stMetricDelta"] {
    color: #000000 !important;
}

div[data-testid="stMetricDelta"] * {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* Premium sidebar navigation */
section[data-testid="stSidebar"] {
    background-color: #0B1120 !important;
}

/* Sidebar radio labels */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background-color: transparent !important;
    border-radius: 9px !important;
    padding: 9px 12px !important;
    margin-bottom: 5px !important;
    transition: background-color 0.2s ease;
}

/* Navigation text */
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #CBD5E1 !important;
    font-size: 14px !important;
    font-weight: 500 !important;
}

/* Hover effect */
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background-color: #17263A !important;
}

/* Hide radio circles */
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

/* ===== DARK TOP HEADER ===== */

header[data-testid="stHeader"] {
    background: #0B1120 !important;
}

/* Main toolbar */
div[data-testid="stToolbar"] {
    background: #0B1120 !important;
}

/* Main application background */
.stApp {
    background: #0B1120 !important;
}

/* Hide unnecessary menu and footer */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/*Premium sidebar navigation */
section[data-testid="stSidebar"] {
    background-color: #0B1120 !important;
}

/* Sidebar radio labels */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background-color: transparent !important;
    border-radius: 9px !important;
    padding: 9px 12px !important;
    margin-bottom: 5px !important;
    transition: background-color 0.2s ease;
}

/* Navigation text */
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #CBD5E1 !important;
    font-size: 14px !important;
    font-weight: 500 !important;
}

/* Hover effect */
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background-color: #17263A !important;
}

/* Hide radio circles */
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

/* ===== PREMIUM SIDEBAR NAVIGATION ===== */

section[data-testid="stSidebar"] {
    background: #0B1120 !important;
}

/* Hide radio circles */
section[data-testid="stSidebar"] input[type="radio"],
section[data-testid="stSidebar"] div[role="radio"] {
    display: none !important;
    visibility: hidden !important;
}

/* Navigation row */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent !important;
    border-radius: 10px !important;
    padding: 10px 13px !important;
    margin: 5px 0 !important;
    border: 1px solid transparent !important;
    transition: all 0.2s ease !important;
}

/* Navigation text */
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #CBD5E1 !important;
    font-size: 14px !important;
    font-weight: 500 !important;
}

/* Hover effect */
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #17263A !important;
}

/* Active navigation pill */
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #15344A !important;
    border: 1px solid #24516D !important;
    border-left: 3px solid #38BDF8 !important;
}

/* Active text */
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #38BDF8 !important;
    font-weight: 700 !important;
}

/* ===== FINAL SIDEBAR NAVIGATION FIX ===== */

/* Sidebar background */
section[data-testid="stSidebar"] {
    background: #0B1120 !important;
}

/* Hide the radio circle visually */
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

/* Navigation layout */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    padding: 12px 14px !important;
    margin: 5px 0 !important;
    border-radius: 10px !important;
    border: 1px solid transparent !important;
    background: transparent !important;
}

/* Navigation text */
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #CBD5E1 !important;
    font-size: 14px !important;
    font-weight: 500 !important;
}

/* Hover */
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #17263A !important;
}

/* Active navigation */
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #15344A !important;
    border: 1px solid #24516D !important;
    border-left: 3px solid #38BDF8 !important;
}

/* Active text */
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #38BDF8 !important;
    font-weight: 700 !important;
}
/* ===== FINAL SIDEBAR DESIGN OVERRIDES ===== */

section[data-testid="stSidebar"] {
    background: #0B1120 !important;
}

/* Compact sidebar spacing */
section[data-testid="stSidebar"] .block-container {
    padding-top: 1rem !important;
    padding-bottom: 1rem !important;
}

/* Hide radio indicators across Streamlit versions */
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
    display: none !important;
}

/* Hide native radio controls */
section[data-testid="stSidebar"] input[type="radio"],
section[data-testid="stSidebar"] [role="radio"] {
    display: none !important;
    visibility: hidden !important;
}

/* Navigation pills */
section[data-testid="stSidebar"] [role="radiogroup"] label {
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    box-sizing: border-box !important;
    padding: 8px 12px !important;
    margin: 3px 0 !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    background: transparent !important;
    transition: all 0.2s ease !important;
}

/* Navigation text */
section[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: #CBD5E1 !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}

/* Hover state */
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #17263A !important;
}

/* Active navigation pill */
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #15344A !important;
    border: 1px solid #24516D !important;
    border-left: 3px solid #38BDF8 !important;
}

/* Active navigation text */
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: #38BDF8 !important;
    font-weight: 700 !important;
}
</style>
""", unsafe_allow_html=True)
# ===== PREMIUM SIDEBAR HEADER =====

st.sidebar.html("""
<div style="
    padding: 8px 4px 18px 4px;
    text-align: center;
">
    <div style="
        display: inline-block;
        background: linear-gradient(135deg, #15344A, #0E7490);
        border: 1px solid #38BDF8;
        border-radius: 14px;
        padding: 10px 16px;
        font-size: 25px;
        margin-bottom: 9px;
    ">⚙️</div>

    <div style="
        color: #F8FAFC;
        font-size: 20px;
        font-weight: 800;
        letter-spacing: 0.5px;
    ">MaintenAI 360</div>

    <div style="
        color: #38BDF8;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 2px;
        margin-top: 5px;
    ">INTELLIGENCE SYSTEM</div>
</div>
""" )

st.sidebar.markdown("""
<div style="
    color: #64748B;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    padding: 5px 12px 8px 12px;
">
    WORKSPACE
</div>
""", unsafe_allow_html=True)

page_icons = {
    "Dashboard": "▦",
    "Failure Prediction": "◈",
    "Failure Diagnosis": "⌕",
    "Explainable AI": "✧",
    "What-If Simulator": "⟳",
    "Batch CSV Prediction": "▤",
    "About Project": "ⓘ"
}

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Failure Prediction",
        "Failure Diagnosis",
        "Explainable AI",
        "What-If Simulator",
        "Batch CSV Prediction",
        "About Project"
    ],
    format_func=lambda p: f"{page_icons[p]}    {p}",
    label_visibility="collapsed"
)

# Dashboard
if page == "Dashboard":

    st.title("⚙️ MaintenAI 360")
    st.subheader("AI-Powered Predictive Maintenance")

    st.write(
        "Monitor machine failure patterns and understand "
        "maintenance risks using machine learning."
    )

    # Load processed dataset
    try:
        train_data = pd.read_csv("data/processed/train.csv")
        test_data = pd.read_csv("data/processed/test.csv")
        df = pd.concat([train_data, test_data], ignore_index=True)

        # Main statistics
        total_machines = len(df)
        failure_cases = int(df["Machine failure"].sum())
        normal_cases = total_machines - failure_cases
        failure_rate = (failure_cases / total_machines) * 100

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Machines", f"{total_machines:,}")
        col2.metric("Failure Cases", f"{failure_cases:,}")
        col3.metric("Normal Machines", f"{normal_cases:,}")
        col4.metric("Failure Rate", f"{failure_rate:.2f}%")

        st.divider()

        # Failure distribution
        st.subheader("📊 Machine Failure Analysis")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.write("**Normal vs Failed Machines**")

            failure_data = pd.DataFrame({
                "Machine Status": ["Normal", "Failed"],
                "Count": [normal_cases, failure_cases]
            })

            st.bar_chart(
                failure_data.set_index("Machine Status")
            )

        with chart_col2:
            st.write("**Failure Type Distribution**")

            failure_modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]

            available_modes = [
                mode for mode in failure_modes if mode in df.columns
            ]

            if available_modes:
                mode_counts = df[available_modes].sum().astype(int)
                st.bar_chart(mode_counts)

        st.divider()

        # Sensor analysis
        st.subheader("🌡️ Sensor Data Overview")

        sensor_options = [
            "Air temperature",
            "Process temperature",
            "Rotational speed",
            "Torque",
            "Tool wear"
        ]

        available_sensors = [
            col for col in sensor_options if col in df.columns
        ]

        if available_sensors:
            selected_sensor = st.selectbox(
                "Select a sensor",
                available_sensors
            )

            st.write(f"Distribution of {selected_sensor}")

            st.line_chart(
                df[selected_sensor].reset_index(drop=True)
            )
        else:
            st.warning("Sensor columns were not found in the dataset.")

        st.divider()

        
        # Model performance
        st.subheader("🤖 Model Performance")

        if os.path.exists("models/model_comparison.csv"):
            results = pd.read_csv("models/model_comparison.csv")

            st.dataframe(results, use_container_width=True)

            # Select the best model based on F1 Score
            best_model = results.loc[results["F1 Score"].idxmax()]

            st.markdown("### 🏆 Best Performing Model")

            st.write(f"**Model:** {best_model['Model']}")

            metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)

            metric_col1.metric(
                "Accuracy",
                f"{best_model['Accuracy'] * 100:.2f}%"
            )

            metric_col2.metric(
                "Precision",
                f"{best_model['Precision'] * 100:.2f}%"
            )

            metric_col3.metric(
                "Recall",
                f"{best_model['Recall'] * 100:.2f}%"
            )

            metric_col4.metric(
                "F1 Score",
                f"{best_model['F1 Score'] * 100:.2f}%"
            )

            metric_col5.metric(
                "ROC-AUC",
                f"{best_model['ROC-AUC']:.3f}"
            )

        else:
            st.info("Model comparison results are not available yet.")


    except Exception as e:
        st.error(f"Dashboard data loading error: {e}")

    if model is None:
        st.error("Trained model not found. Train the model first.")


# Prediction
elif page == "Failure Prediction":

    st.title("Machine Failure Prediction")

    st.write("Enter the machine's sensor readings below.")

    if model is None:
        st.error("Model file not found. Please train your model first.")

    else:
        col1, col2 = st.columns(2)

        with col1:
            machine_type = st.selectbox(
                "Machine Type",
                ["L", "M", "H"]
            )

            air_temp = st.number_input(
                "Air Temperature (K)",
                min_value=290.0,
                max_value=310.0,
                value=300.0
            )

            process_temp = st.number_input(
                "Process Temperature (K)",
                min_value=300.0,
                max_value=320.0,
                value=310.0
            )

        with col2:
            speed = st.number_input(
                "Rotational Speed (rpm)",
                min_value=1000,
                max_value=3000,
                value=1500
            )

            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=100.0,
                value=40.0
            )

            tool_wear = st.number_input(
                "Tool Wear (minutes)",
                min_value=0,
                max_value=300,
                value=100
            )

        
        if st.button("Predict Machine Failure", type="primary"):

            input_data = pd.DataFrame([{
                "Type": machine_type,
                "Air temperature": air_temp,
                "Process temperature": process_temp,
                "Rotational speed": speed,
                "Torque": torque,
                "Tool wear": tool_wear
            }])

            probability = model.predict_proba(input_data)[0][1]
            prediction = int(probability >= threshold)

            # Risk classification for display
            if probability >= threshold:
                risk_level = "HIGH"
                recommendation = "Arrange a machine inspection and check sensor readings."
            elif probability >= 0.30:
                risk_level = "MODERATE"
                recommendation = "Monitor machine conditions and schedule preventive maintenance."
            else:
                risk_level = "LOW"
                recommendation = "Continue routine monitoring."

            st.divider()
            st.subheader("📊 Prediction Results")

            # Probability metric
            st.metric(
                "Estimated Failure Probability",
                f"{probability * 100:.2f}%"
            )

            # Visual probability gauge
            st.write("**Machine Failure Risk Gauge**")
            st.progress(float(probability))

            st.caption("0% = Lowest estimated risk | 100% = Highest estimated risk")

            # Risk status
            if risk_level == "HIGH":
                st.error(f"🔴 HIGH RISK — {probability * 100:.2f}%")
            elif risk_level == "MODERATE":
                st.warning(f"🟠 MODERATE RISK — {probability * 100:.2f}%")
            else:
                st.success(f"🟢 LOW RISK — {probability * 100:.2f}%")

            st.subheader("🛠️ Maintenance Recommendation")
            st.info(recommendation)

            st.caption(
                f"Model decision threshold: {threshold:.2f}. "
                "Risk categories are display labels; the HIGH category uses "
                "the model decision threshold. This is an estimate, not a "
                "guarantee of actual machine condition."
            )


# Failure Diagnosis
elif page == "Failure Diagnosis":

    st.title("🔍 Machine Failure Diagnosis")

    st.write(
        "Estimate the likelihood of different machine failure types "
        "using the trained diagnosis models."
    )

    if diagnosis_models is None:
        st.error("Diagnosis models not found. Train diagnosis models first.")

    else:
        st.subheader("Enter Machine Sensor Readings")

        col1, col2 = st.columns(2)

        with col1:
            machine_type = st.selectbox(
                "Machine Type",
                ["L", "M", "H"],
                key="diagnosis_type"
            )

            air_temp = st.number_input(
                "Air Temperature (K)",
                min_value=290.0,
                max_value=310.0,
                value=300.0,
                key="diagnosis_air"
            )

            process_temp = st.number_input(
                "Process Temperature (K)",
                min_value=300.0,
                max_value=320.0,
                value=310.0,
                key="diagnosis_process"
            )

        with col2:
            speed = st.number_input(
                "Rotational Speed (rpm)",
                min_value=1000,
                max_value=3000,
                value=1500,
                key="diagnosis_speed"
            )

            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=100.0,
                value=40.0,
                key="diagnosis_torque"
            )

            tool_wear = st.number_input(
                "Tool Wear (minutes)",
                min_value=0,
                max_value=300,
                value=100,
                key="diagnosis_wear"
            )

    
        if st.button("Analyze Failure Types", type="primary"):

            input_data = pd.DataFrame([{
                "Type": machine_type,
                "Air temperature": air_temp,
                "Process temperature": process_temp,
                "Rotational speed": speed,
                "Torque": torque,
                "Tool wear": tool_wear
            }])

            st.divider()
            st.subheader("📊 Failure Diagnosis Results")

            failure_descriptions = {
                "TWF": "Tool Wear Failure",
                "HDF": "Heat Dissipation Failure",
                "PWF": "Power Failure",
                "OSF": "Overstrain Failure",
                "RNF": "Random Failure"
            }

            recommendations = {
                "TWF": "Inspect tool condition and consider tool replacement.",
                "HDF": "Inspect the cooling system and temperature readings.",
                "PWF": "Check power supply, torque and electrical connections.",
                "OSF": "Inspect mechanical load and operating conditions.",
                "RNF": "Perform a general inspection and verify sensor readings."
            }

            diagnosis_results = []

            for failure_type, diagnosis_model in diagnosis_models.items():

                probability = diagnosis_model.predict_proba(
                    input_data
                )[0][1]

                if probability >= 0.5:
                    risk = "HIGH"
                elif probability >= 0.2:
                    risk = "MODERATE"
                else:
                    risk = "LOW"

                diagnosis_results.append({
                    "Code": failure_type,
                    "Failure Type": failure_descriptions.get(
                        failure_type, failure_type
                    ),
                    "Probability": probability,
                    "Risk": risk
                })

            # Display individual failure results
            for result in diagnosis_results:

                code = result["Code"]
                probability = result["Probability"]
                risk = result["Risk"]

                st.markdown(
                    f"### {code} — {result['Failure Type']}"
                )

                st.progress(float(probability))

                st.write(
                    f"Estimated probability: **{probability * 100:.2f}%**"
                )

                if risk == "HIGH":
                    st.error("🔴 HIGH INDICATION — Possible failure pattern detected.")
                elif risk == "MODERATE":
                    st.warning("🟠 MODERATE INDICATION — Monitor this failure pattern.")
                else:
                    st.success("🟢 LOW INDICATION — No strong failure pattern detected.")

                st.info(
                    "Suggested action: " + recommendations.get(code, "Inspect the machine.")
                )

                st.divider()

            # Highest estimated failure indication
            highest_result = max(
                diagnosis_results,
                key=lambda item: item["Probability"]
            )

            st.subheader("🏆 Highest Estimated Failure Indication")

            st.write(
                f"**{highest_result['Code']} — "
                f"{highest_result['Failure Type']}**"
            )

            st.metric(
                "Estimated Probability",
                f"{highest_result['Probability'] * 100:.2f}%"
            )

            st.caption(
                "These are independent model estimates, not confirmed "
                "fault diagnoses. Multiple failure types may be indicated. "
                "The highest probability does not establish the actual cause."
            )
  

# Explainable AI
elif page == "Explainable AI":

    st.title("🧠 Explainable AI")
    st.subheader("Understanding Machine Failure Predictions")

    st.write(
        "Explore how different sensor measurements influence "
        "the machine failure model's predictions."
    )

    importance_path = "models/feature_importance.csv"

    if os.path.exists(importance_path):

        importance_df = pd.read_csv(importance_path)

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).reset_index(drop=True)

        # Feature descriptions
        feature_descriptions = {
            "Torque": "Measures the rotational force applied to the machine.",
            "Air temperature": "Measures the surrounding air temperature.",
            "Process temperature": "Measures the machine's operating process temperature.",
            "Rotational speed": "Measures how fast the machine rotates.",
            "Tool wear": "Measures the accumulated operating wear of the tool.",
            "Type": "Represents the machine quality category: L, M or H."
        }

        st.divider()

        # Top three features
        st.subheader("🏆 Top 3 Influential Features")

        top_three = importance_df.head(3)

        col1, col2, col3 = st.columns(3)
        columns = [col1, col2, col3]

        for i, (_, row) in enumerate(top_three.iterrows()):

            with columns[i]:
                st.metric(
                    label=f"#{i+1} {row['Feature']}",
                    value=f"{row['Importance'] * 100:.2f}%"
                )

        st.divider()

        # Feature importance chart
        st.subheader("📊 Global Feature Importance")

        chart_data = importance_df.sort_values(
            by="Importance",
            ascending=True
        )

        fig = px.bar(
            chart_data,
            x="Importance",
            y="Feature",
            orientation="h",
            text=chart_data["Importance"].apply(
                lambda x: f"{x * 100:.2f}%"
            )
        )

        fig.update_layout(
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                color="#E2E8F0",
                size=13
            ),
            xaxis=dict(
                title="Importance",
                color="#E2E8F0",
                showgrid=True,
                gridcolor="#263449",
                zeroline=False
            ),
            yaxis=dict(
                title="",
                color="#E2E8F0",
                showgrid=False
            ),
            margin=dict(l=10, r=25, t=15, b=45),
            showlegend=False
        )

        fig.update_traces(
            marker_color="#38BDF8",
            marker_line_width=0,
            textposition="outside",
            textfont=dict(color="#E2E8F0")
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        st.caption(
            "Higher importance indicates greater relative influence "
            "on the model across the evaluated dataset."
        )

        st.divider()

        # Detailed feature explanations
        st.subheader("🔎 Feature Importance Breakdown")

        for i, row in importance_df.iterrows():

            feature = row["Feature"]
            importance = float(row["Importance"])

            st.markdown(
                f"**{i+1}. {feature} — {importance * 100:.2f}%**"
            )

            st.progress(min(max(importance, 0.0), 1.0))

            st.write(
                feature_descriptions.get(
                    feature,
                    "Sensor measurement used by the prediction model."
                )
            )

        st.divider()

        # Model insights
        st.subheader("💡 Important Model Insights")

        top_feature = importance_df.iloc[0]

        st.success(
            f"**{top_feature['Feature']}** has the highest global "
            f"feature importance at "
            f"{top_feature['Importance'] * 100:.2f}%."
        )

        st.write(
            "This indicates that the trained model relies relatively "
            "more on this feature when making predictions across "
            "the evaluated data."
        )

        st.info(
            "Feature importance describes overall model behaviour. "
            "It does not show whether a feature increases or decreases "
            "failure risk, establish causation, or explain an individual "
            "machine prediction."
        )

    else:
        st.error(
            "Feature importance file not found. "
            "Please train the model first."
        )

# What-If Simulator
elif page == "What-If Simulator":

    st.title("🔬 What-If Simulator")

    if model is None:
        st.error("Model file not found. Please train the model first.")

    else:
        st.write(
            "Explore how changes in machine sensor readings "
            "can affect the predicted failure risk."
        )

        st.info(
            "Compare a reference machine condition with modified "
            "sensor readings. Results are model estimates, not "
            "guaranteed real-world outcomes."
        )

        # Reference machine condition
        reference_data = pd.DataFrame([{
            "Type": "L",
            "Air temperature": 300.0,
            "Process temperature": 310.0,
            "Rotational speed": 1500,
            "Torque": 40.0,
            "Tool wear": 100
        }])

        reference_probability = model.predict_proba(
            reference_data
        )[0][1]

        st.subheader("⚙️ Adjust Machine Sensor Readings")

        col1, col2 = st.columns(2)

        with col1:
            machine_type = st.selectbox(
                "Machine Type",
                ["L", "M", "H"],
                key="sim_type"
            )

            air_temp = st.slider(
                "Air Temperature (K)", 295.0, 305.0, 300.0,
                key="sim_air"
            )

            process_temp = st.slider(
                "Process Temperature (K)", 305.0, 314.0, 310.0,
                key="sim_process"
            )

        with col2:
            rotational_speed = st.slider(
                "Rotational Speed (rpm)", 1168, 2886, 1500,
                key="sim_speed"
            )

            torque = st.slider(
                "Torque (Nm)", 3.8, 76.6, 40.0,
                key="sim_torque"
            )

            tool_wear = st.slider(
                "Tool Wear (min)", 0, 253, 100,
                key="sim_wear"
            )

        if st.button("Simulate Failure Risk", type="primary"):

            input_data = pd.DataFrame([{
                "Type": machine_type,
                "Air temperature": air_temp,
                "Process temperature": process_temp,
                "Rotational speed": rotational_speed,
                "Torque": torque,
                "Tool wear": tool_wear
            }])

            simulated_probability = model.predict_proba(
                input_data
            )[0][1]

            risk_difference = (
                simulated_probability - reference_probability
            ) * 100

            st.divider()
            st.subheader("📊 Before vs After Comparison")

            result_col1, result_col2, result_col3 = st.columns(3)

            result_col1.metric(
                "Reference Risk",
                f"{reference_probability * 100:.2f}%"
            )

            result_col2.metric(
                "Simulated Risk",
                f"{simulated_probability * 100:.2f}%"
            )

            result_col3.metric(
                "Risk Difference",
                f"{risk_difference:+.2f} percentage points",
                delta=f"{risk_difference:+.2f} pp",
                delta_color="inverse"
            )

            # Comparison chart
            st.subheader("📈 Failure Risk Comparison")

            comparison_data = pd.DataFrame({
                "Machine Condition": [
                    "Reference",
                    "Simulated"
                ],
                "Failure Probability (%)": [
                    reference_probability * 100,
                    simulated_probability * 100
                ]
            })

            st.bar_chart(
                comparison_data.set_index("Machine Condition"),
                y="Failure Probability (%)"
            )

            st.divider()
            st.subheader("🛠️ Simulation Insights")

            if simulated_probability >= threshold:
                st.error(
                    "HIGH PREDICTED RISK — The simulated condition "
                    "crosses the model's decision threshold."
                )
                st.write(
                    "Suggested action: Arrange a machine inspection "
                    "and review its operating conditions."
                )

            elif simulated_probability >= 0.30:
                st.warning(
                    "MODERATE PREDICTED RISK — Monitor the "
                    "simulated machine condition."
                )
                st.write(
                    "Suggested action: Review sensor readings "
                    "and consider preventive maintenance."
                )

            else:
                st.success(
                    "LOW PREDICTED RISK — The simulated condition "
                    "is below the model's decision threshold."
                )
                st.write(
                    "Suggested action: Continue routine monitoring."
                )

            if risk_difference > 0:
                st.write(
                    f"The simulated condition has a "
                    f"{abs(risk_difference):.2f} percentage-point "
                    "higher predicted failure probability than "
                    "the reference condition."
                )

            elif risk_difference < 0:
                st.write(
                    f"The simulated condition has a "
                    f"{abs(risk_difference):.2f} percentage-point "
                    "lower predicted failure probability than "
                    "the reference condition."
                )

            else:
                st.write(
                    "The simulated and reference conditions "
                    "have the same predicted failure probability."
                )

            st.caption(
                f"Decision threshold: {threshold:.2f}. "
                "The reference condition is a fixed illustrative "
                "baseline, not a verified healthy machine. "
                "Changes in predictions do not establish causation."
            )

# Batch CSV Prediction
elif page == "Batch CSV Prediction":

    st.title("📁 Batch CSV Prediction")

    st.write(
        "Upload machine sensor records to predict failure risk "
        "for multiple machines at once."
    )

    st.info(
        "Upload a CSV containing the six required sensor features. "
        "The system will calculate a failure probability for each machine."
    )

    if model is None:
        st.error("Model file not found. Please train your model first.")

    else:
        uploaded_file = st.file_uploader(
            "Upload Machine Data (CSV)",
            type=["csv"]
        )

        if uploaded_file is not None:

            try:
                batch_df = pd.read_csv(uploaded_file)

                st.subheader("Uploaded Data Preview")
                st.dataframe(
                    batch_df.head(),
                    use_container_width=True
                )

                required_features = [
                    "Type",
                    "Air temperature",
                    "Process temperature",
                    "Rotational speed",
                    "Torque",
                    "Tool wear"
                ]

                missing_features = [
                    col for col in required_features
                    if col not in batch_df.columns
                ]

                if missing_features:
                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing_features)
                    )

                elif batch_df.empty:
                    st.error("The uploaded CSV file is empty.")

                else:
                    prediction_df = batch_df[required_features].copy()

                    numeric_features = [
                        "Air temperature",
                        "Process temperature",
                        "Rotational speed",
                        "Torque",
                        "Tool wear"
                    ]

                    for col in numeric_features:
                        prediction_df[col] = pd.to_numeric(
                            prediction_df[col],
                            errors="coerce"
                        )

                    prediction_df = prediction_df.replace(
                        [np.inf, -np.inf],
                        np.nan
                    )

                    invalid_rows = prediction_df.isnull().any(axis=1)

                    valid_data = prediction_df.loc[
                        ~invalid_rows
                    ].copy()

                    valid_types = ["L", "M", "H"]

                    invalid_types = ~valid_data["Type"].isin(valid_types)

                    invalid_rows.loc[valid_data.index[invalid_types]] = True

                    valid_data = valid_data.loc[
                        ~invalid_types
                    ].copy()

                    if valid_data.empty:
                        st.error(
                            "No valid machine records found. "
                            "Check your sensor values and machine types."
                        )

                    else:
                        probabilities = model.predict_proba(
                            valid_data
                        )[:, 1]

                        results_df = batch_df.loc[
                            valid_data.index
                        ].copy()

                        results_df["Failure Probability (%)"] = (
                            probabilities * 100
                        ).round(2)

                        results_df["Predicted Status"] = [
                            "High Risk" if p >= threshold
                            else "Low Risk"
                            for p in probabilities
                        ]

                        results_df = results_df.sort_values(
                            by="Failure Probability (%)",
                            ascending=False
                        )

                        high_risk_count = int(
                            (results_df["Predicted Status"] == "High Risk").sum()
                        )

                        st.divider()
                        st.subheader("📊 Batch Prediction Summary")

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Valid Machines",
                            len(results_df)
                        )

                        col2.metric(
                            "High Risk Machines",
                            high_risk_count
                        )

                        col3.metric(
                            "Low Risk Machines",
                            len(results_df) - high_risk_count
                        )

                        st.subheader("Machine Risk Results")

                        st.dataframe(
                            results_df,
                            use_container_width=True,
                            hide_index=True
                        )

                        if high_risk_count > 0:
                            st.warning(
                                f"{high_risk_count} machine(s) "
                                "crossed the selected failure-risk threshold."
                            )
                        else:
                            st.success(
                                "No uploaded machines crossed the selected threshold."
                            )

                        csv_data = results_df.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            label="Download Prediction Results",
                            data=csv_data,
                            file_name="MaintenAI_Batch_Results.csv",
                            mime="text/csv"
                        )

                    if invalid_rows.any():
                        st.warning(
                            f"{int(invalid_rows.sum())} invalid record(s) "
                            "were skipped because of missing, non-numeric, "
                            "or unsupported values."
                        )

            except Exception as e:
                st.error(f"Unable to process CSV file: {e}")

# About
elif page == "About Project":

    st.title("About MaintenAI 360")

    st.write("""
    **Project:** Explainable AI-Based Predictive Maintenance
    and Failure Diagnosis System

    **Technologies:**
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Streamlit
    - Explainable AI

    **Dataset:** AI4I 2020 Predictive Maintenance Dataset

    The system estimates machine failure risk from sensor readings
    to support preventive maintenance decisions.
    """)
