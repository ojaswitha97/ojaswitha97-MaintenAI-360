
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

print("Loading dataset...")

df = pd.read_csv("data/ai4i2020.csv")
df.columns = df.columns.str.strip()

df = df.drop(
    columns=["UDI", "UID", "Product ID"],
    errors="ignore"
)

failure_types = ["TWF", "HDF", "PWF", "OSF", "RNF"]

target_columns = ["Machine failure"] + failure_types

X = df.drop(columns=target_columns, errors="ignore")

numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), categorical_features)
    ]
)

Path("models").mkdir(exist_ok=True)

diagnosis_models = {}
results = []

print("\nStarting diagnosis model training...\n")

for failure in failure_types:

    print("\nTraining:", failure)

    y = df[failure]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append({
        "Failure Type": failure,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    diagnosis_models[failure] = model

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

results_df = pd.DataFrame(results)

print("\n========== DIAGNOSIS MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

joblib.dump(
    diagnosis_models,
    "models/diagnosis_models.pkl"
)

results_df.to_csv(
    "models/diagnosis_comparison.csv",
    index=False
)

print("\nDiagnosis models saved successfully!")
print("DIAGNOSIS TRAINING COMPLETED!")
