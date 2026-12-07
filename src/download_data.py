
from pathlib import Path
from ucimlrepo import fetch_ucirepo

print("Downloading MaintenAI dataset...")

# Fetch the official UCI dataset
dataset = fetch_ucirepo(id=601)

# Get the complete original dataset
df = dataset.data.original

# Create the data folder if necessary
Path("data").mkdir(exist_ok=True)

# Save dataset as CSV
df.to_csv("data/ai4i2020.csv", index=False)

print("\nDataset downloaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 records:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())
