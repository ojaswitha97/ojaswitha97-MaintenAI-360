# 🏭 MaintenAI 360 – AI-Powered Predictive Maintenance System

**Predict machine failures before they happen!**

MaintenAI 360 is an AI/ML-based predictive maintenance application designed to predict potential machine failures, identify failure types, and provide insights into machine health using machine learning algorithms.

The project aims to reduce unexpected machine downtime, improve operational efficiency, and support data-driven maintenance decisions.

---

## 🚀 Project Overview

Traditional maintenance approaches often rely on fixed schedules or repairs after machine failures occur. MaintenAI 360 uses machine learning to analyze machine operating conditions and predict potential failures in advance.

The application also identifies possible failure categories and provides explainable AI insights to help users understand the factors influencing predictions.

## ✨ Key Features

- **Machine Failure Prediction:** Predicts whether a machine is likely to experience failure.
- **Failure Diagnosis:** Identifies different machine failure categories.
- **Explainable AI:** Displays feature importance to understand prediction results.
- **Interactive Dashboard:** Provides visual insights into machine health and failure patterns.
- **Model Comparison:** Compares machine learning algorithms.
- **Custom Prediction Threshold:** Uses an optimized classification threshold for failure detection.

## 🧠 Machine Learning Models

The project explores and compares machine learning algorithms, including:

- Logistic Regression
- Gaussian Naive Bayes

The selected failure prediction model is Logistic Regression.

The system also includes separate diagnosis models for identifying failure categories.

## 📊 Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

- Number of records: 10,000
- Number of original attributes: 14
- Target variable: Machine failure

The dataset contains machine operating information such as:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine type

### Failure Categories

- TWF – Tool Wear Failure
- HDF – Heat Dissipation Failure
- PWF – Power Failure
- OSF – Overstrain Failure
- RNF – Random Failure

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Web Application | Streamlit |
| Model Storage | Pickle |
| Development Environment | VS Code |
| Version Control | Git & GitHub |

## 📁 Project Structure

```text
MaintenAI-360/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── ai4i2020.csv
│   └── processed/
│       ├── train.csv
│       └── test.csv
│
├── models/
│   ├── failure_model.pkl
│   ├── best_threshold.pkl
│   ├── diagnosis_models.pkl
│   ├── model_comparison.csv
│   ├── diagnosis_comparison.csv
│   └── feature_importance.csv
│
├── outputs/
│   ├── failure_distribution.png
│   └── failure_modes.png
│
└── src/
    ├── download_data.py
    ├── explore_data.py
    ├── prepare_data.py
    ├── train_model.py
    ├── train_diagnosis.py
    └── explain_model.py
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/ojaswitha97/ojaswitha97-MaintenAI-360.git
```

### 2. Navigate to the project directory

```bash
cd ojaswitha97-MaintenAI-360
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 📈 Model Insights

The selected Logistic Regression model uses a classification threshold of 0.7.

Observed test-set performance:

| Metric | Result |
|---|---:|
| Accuracy | Approximately 92% |
| Precision | 25.63% |
| Recall | 75% |
| F1-Score | 38.20% |

**Note:** These results are based on the project's test evaluation. Predictions are intended as decision-support information, not as a replacement for professional machine inspection.

## 🔍 Feature Importance

The major features influencing machine failure predictions include:

1. Torque – 30.72%
2. Air Temperature – 22.02%
3. Process Temperature – 18.05%
4. Rotational Speed – 17.19%
5. Tool Wear – 8.68%
6. Machine Type – 1.81%

## 🎯 Application Modules

1. **Dashboard:** Displays machine failure statistics and visualizations.
2. **Failure Prediction:** Predicts potential machine failures.
3. **Failure Diagnosis:** Identifies possible machine failure categories.
4. **Explainable AI:** Provides feature importance insights.
5. **About Project:** Explains the system and its objectives.

## 🔮 Future Enhancements

- Real-time IoT sensor integration.
- Live machine health monitoring.
- Advanced deep learning models.
- Predictive maintenance alerts and notifications.
- Cloud deployment and remote monitoring.

## 👩‍💻 Author

**Ojaswitha**

B.Tech – Computer Science and Engineering (AI & ML)

GitHub: [@ojaswitha97](https://github.com/ojaswitha97)

---

⭐ If you find this project interesting, consider giving this repository a star!

**MaintenAI 360 – Making Machine Maintenance Smarter with AI.**