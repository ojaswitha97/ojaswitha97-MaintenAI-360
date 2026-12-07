
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load the dataset
df = pd.read_csv("data/ai4i2020.csv")

print("\n========== DATASET OVERVIEW ==========")

# Dataset dimensions
print("\nDataset Shape:", df.shape)

# First five records
print("\nFirst 5 Records:")
print(df.head())

# Column information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Machine failure distribution
print("\nMachine Failure Distribution:")
print(df["Machine failure"].value_counts())

# Failure mode distribution
failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

print("\nFailure Mode Counts:")
print(df[failure_columns].sum())

# Create output folder
Path("outputs").mkdir(exist_ok=True)

# Plot 1: Machine failure distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Machine failure")
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Machines")
plt.savefig("outputs/failure_distribution.png")
plt.show()

# Plot 2: Failure modes
plt.figure(figsize=(8, 5))
df[failure_columns].sum().plot(kind="bar")
plt.title("Distribution of Different Failure Types")
plt.xlabel("Failure Type")
plt.ylabel("Number of Failures")
plt.savefig("outputs/failure_modes.png")
plt.show()

print("\nEDA completed successfully!")
print("Charts saved in the outputs folder.")