# =========================
# model_training.py
# Train 3 models:
# 1. Logistic Regression
# 2. Random Forest
# 3. XGBoost
# =========================

from pathlib import Path
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# -------------------------
# 1. Paths
# -------------------------
ROOT = Path(__file__).resolve().parents[1]

processed_dir = ROOT / "data" / "processed"
models_dir = ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)

# -------------------------
# 2. Load training data
# -------------------------
X_train = pd.read_csv(processed_dir / "X_train.csv")
y_train = pd.read_csv(processed_dir / "y_train.csv").values.ravel()

# Load preprocessor
preprocessor = joblib.load(processed_dir / "preprocessor.pkl")

# -------------------------
# 3. Logistic Regression
# -------------------------
log_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

log_model.fit(X_train, y_train)
joblib.dump(log_model, models_dir / "logistic_model.pkl")
print("✅ Logistic Regression trained and saved")

# -------------------------
# 4. Random Forest
# -------------------------
rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)
joblib.dump(rf_model, models_dir / "random_forest_model.pkl")
print("✅ Random Forest trained and saved")

# -------------------------
# 5. XGBoost
# -------------------------
xgb_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    ))
])

xgb_model.fit(X_train, y_train)
joblib.dump(xgb_model, models_dir / "xgboost_model.pkl")
print("✅ XGBoost trained and saved")

print(f"\nAll models saved in: {models_dir}")