# =========================
# business_impact.py
# =========================

from pathlib import Path
import pandas as pd
import joblib

# -------------------------
# 1. Paths
# -------------------------
ROOT = Path(__file__).resolve().parents[1]

processed_dir = ROOT / "data" / "processed"
models_dir = ROOT / "models"
dashboard_dir = ROOT / "dashboard"
dashboard_dir.mkdir(parents=True, exist_ok=True)

# -------------------------
# 2. Load test data
# -------------------------
X_test = pd.read_csv(processed_dir / "X_test.csv")
y_test = pd.read_csv(processed_dir / "y_test.csv")

# -------------------------
# 3. Load best model
# -------------------------
model = joblib.load(models_dir / "logistic_model.pkl")

# -------------------------
# 4. Predict probabilities
# -------------------------
X_test["Churn_Probability"] = model.predict_proba(X_test)[:, 1]

# -------------------------
# 5. Recreate CLV
# -------------------------
X_test["CLV"] = X_test["MonthlyCharges"] * X_test["tenure"]

# -------------------------
# 6. Expected Loss
# -------------------------
X_test["Expected_Loss"] = X_test["Churn_Probability"] * X_test["CLV"]

# -------------------------
# 7. Sort customers by risk
# -------------------------
top_customers = X_test.sort_values(
    by="Expected_Loss",
    ascending=False
)

# -------------------------
# 8. Save results
# -------------------------
top_customers.to_csv(dashboard_dir / "top_customers_to_save.csv", index=False)

print("✅ Top customers saved!")
print("\nTop 10 customers to target:\n")

print(top_customers[[
    "tenure",
    "MonthlyCharges",
    "CLV",
    "Churn_Probability",
    "Expected_Loss"
]].head(10))