

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

print("Loading training and testing data...")

# Load prepared datasets
train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

target = "Machine failure"

# Separate input features and target
target_columns = [
    "Machine failure", "TWF", "HDF",
    "PWF", "OSF", "RNF"
]

X_train = train.drop(columns=target_columns, errors="ignore")
y_train = train[target]

X_test = test.drop(columns=target_columns, errors="ignore")
y_test = test[target]

# Identify numerical and categorical features
numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), categorical_features)
    ]
)

# Define available models
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Gaussian Naive Bayes": GaussianNB(
        priors=[0.5, 0.5]
    )
}

results = []
trained_models = {}

print("\nStarting model training...\n")

for name, model in models.items():

    print("Training:", name)

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    threshold = 0.5

    predictions = (probabilities >= threshold).astype(int)
    

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    trained_models[name] = pipeline

    print("\nModel:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("-" * 40)

# Compare models
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Select best model using F1 score
best_model_name = results_df.loc[
    results_df["F1 Score"].idxmax(), "Model"
]

best_model = trained_models[best_model_name]

# Get probabilities from the selected best model
best_probabilities = best_model.predict_proba(X_test)[:, 1]

# Compare different classification thresholds
print("\n========== THRESHOLD COMPARISON ==========")

threshold_results = []

for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:

    threshold_predictions = (
        best_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_test, threshold_predictions, zero_division=0
    )

    recall = recall_score(
        y_test, threshold_predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, threshold_predictions, zero_division=0
    )

    threshold_results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

threshold_df = pd.DataFrame(threshold_results)

print(threshold_df.to_string(index=False))

best_threshold = threshold_df.loc[
    threshold_df["F1 Score"].idxmax(), "Threshold"
]

print("\nBest Threshold:", best_threshold)

# Save trained model and results
Path("models").mkdir(exist_ok=True)

joblib.dump(best_model, "models/failure_model.pkl")
joblib.dump(best_threshold, "models/best_threshold.pkl")
results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\nBest Model:", best_model_name)
print("Best model saved successfully!")

print("\nClassification Report:")

print(classification_report(
    y_test,
    (best_probabilities >= best_threshold).astype(int),
    zero_division=0
))

print("\nMODEL TRAINING COMPLETED!")
