
from pathlib import Path
import pandas as pd

# Load data
ROOT = Path.cwd().parent
data_path = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"

df = pd.read_csv(data_path)


# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Drop rows with missing TotalCharges
df = df.dropna(subset=["TotalCharges"]).copy()

# Drop customerID because it is only an identifier
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])

# Convert target column to numeric
df["Churn"] = df["Churn"].replace({"Yes": 1, "No": 0}).astype(int)

# Create CLV feature
df["CLV"] = df["MonthlyCharges"] * df["tenure"]


# Separate features and target

X = df.drop(columns=["Churn"])
y = df["Churn"]


# check

print("Dataset shape:", df.shape)
print("\nTarget distribution:")
print(y.value_counts())

print("\nFeature data types:")
print(X.dtypes)

print("\nFirst 5 rows:")
display(df.head())