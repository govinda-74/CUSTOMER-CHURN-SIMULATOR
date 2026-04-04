# =========================
# preprocessing.py
# =========================

from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# -------------------------
# 1. Paths
# -------------------------
ROOT = Path(__file__).resolve().parents[1]

data_path = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
processed_dir = ROOT / "data" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)

# -------------------------
# 2. Load data
# -------------------------
df = pd.read_csv(data_path)

# -------------------------
# 3. Cleaning
# -------------------------
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"]).copy()

if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])

df["Churn"] = df["Churn"].replace({"Yes": 1, "No": 0}).astype(int)

# Feature engineering
df["CLV"] = df["MonthlyCharges"] * df["tenure"]

# -------------------------
# 4. Split features/target
# -------------------------
X = df.drop(columns=["Churn"])
y = df["Churn"]

# -------------------------
# 5. Column types
# -------------------------
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

# -------------------------
# 6. Train/Test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------
# 7. Preprocessing pipeline
# -------------------------
numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ]
)

# -------------------------
# 8. SAVE everything
# -------------------------

# Save raw splits
X_train.to_csv(processed_dir / "X_train.csv", index=False)
X_test.to_csv(processed_dir / "X_test.csv", index=False)
y_train.to_csv(processed_dir / "y_train.csv", index=False)
y_test.to_csv(processed_dir / "y_test.csv", index=False)

# Save preprocessing pipeline
joblib.dump(preprocessor, processed_dir / "preprocessor.pkl")

print("✅ Data and pipeline saved successfully!")
print(f"Saved in: {processed_dir}")