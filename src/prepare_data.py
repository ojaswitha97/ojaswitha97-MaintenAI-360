
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

print("Starting data preprocessing...")

# Load the original dataset
df = pd.read_csv("data/ai4i2020.csv")

print("\nOriginal Dataset Shape:", df.shape)

# Clean column names by removing extra spaces
df.columns = df.columns.str.strip()

# Remove identifier columns if they exist
df = df.drop(columns=["UDI", "UID", "Product ID"], errors="ignore")

print("\nAvailable Columns:")
print(df.columns.tolist())

# Separate input features and target columns
target_columns = [
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

X = df.drop(columns=target_columns)
y = df[target_columns]

print("\nInput Features:")
print(X.columns.tolist())

print("\nTarget Columns:")
print(y.columns.tolist())

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y["Machine failure"]
)

# Combine features and targets for saving
train_data = pd.concat(
    [X_train.reset_index(drop=True),
     y_train.reset_index(drop=True)],
    axis=1
)

test_data = pd.concat(
    [X_test.reset_index(drop=True),
     y_test.reset_index(drop=True)],
    axis=1
)

# Save prepared datasets
Path("data/processed").mkdir(parents=True, exist_ok=True)

train_data.to_csv(
    "data/processed/train.csv", index=False
)

test_data.to_csv(
    "data/processed/test.csv", index=False
)

print("\n========== PREPROCESSING RESULTS ==========")

print("Training Dataset Shape:", X_train.shape)
print("Testing Dataset Shape:", X_test.shape)

print("\nTraining Failure Distribution:")
print(y_train["Machine failure"].value_counts())

print("\nTesting Failure Distribution:")
print(y_test["Machine failure"].value_counts())

print("\nPreprocessing completed successfully!")
print("Training and testing datasets saved.")
