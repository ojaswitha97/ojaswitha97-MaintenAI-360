
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import f1_score

print("Loading trained failure prediction model...")

model = joblib.load("models/failure_model.pkl")

test = pd.read_csv("data/processed/test.csv")

target_columns = [
    "Machine failure", "TWF", "HDF",
    "PWF", "OSF", "RNF"
]

X_test = test.drop(
    columns=target_columns,
    errors="ignore"
)

y_test = test["Machine failure"]

# Calculate baseline performance
baseline_predictions = (
    model.predict_proba(X_test)[:, 1] >= 0.7
).astype(int)

baseline_f1 = f1_score(
    y_test,
    baseline_predictions,
    zero_division=0
)

print("Baseline F1 Score:", round(baseline_f1, 4))

print("\nCalculating feature importance...")

importance_results = []

for feature in X_test.columns:

    scores = []

    for seed in range(5):

        shuffled_data = X_test.copy()

        shuffled_data[feature] = (
            X_test[feature]
            .sample(frac=1, random_state=seed)
            .to_numpy()
        )

        predictions = (
            model.predict_proba(shuffled_data)[:, 1] >= 0.7
        ).astype(int)

        score = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        scores.append(baseline_f1 - score)

    importance_results.append({
        "Feature": feature,
        "Importance": np.mean(scores)
    })

importance_df = pd.DataFrame(importance_results)

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance_df.to_string(index=False))

importance_df.to_csv(
    "models/feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully!")
