# =========================
# model_evaluation.py
# Evaluate 3 models with:
# 1. Default threshold = 0.5
# 2. Custom threshold = 0.4
# =========================

from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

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
y_test = pd.read_csv(processed_dir / "y_test.csv").values.ravel()

# -------------------------
# 3. Load models
# -------------------------
models = {
    "Logistic Regression": joblib.load(models_dir / "logistic_model.pkl"),
    "Random Forest": joblib.load(models_dir / "random_forest_model.pkl"),
    "XGBoost": joblib.load(models_dir / "xgboost_model.pkl")
}

# -------------------------
# 4. Evaluate models
# -------------------------
results = []

for name, model in models.items():
    print(f"\n{'='*40}")
    print(f"MODEL: {name}")
    print(f"{'='*40}")

    # ---------------------
    # Default threshold = 0.5
    # ---------------------
    y_pred_default = model.predict(X_test)

    acc_default = accuracy_score(y_test, y_pred_default)
    prec_default = precision_score(y_test, y_pred_default)
    rec_default = recall_score(y_test, y_pred_default)
    f1_default = f1_score(y_test, y_pred_default)

    print("\n--- Default Threshold (0.5) ---")
    print("Accuracy :", round(acc_default, 4))
    print("Precision:", round(prec_default, 4))
    print("Recall   :", round(rec_default, 4))
    print("F1 Score :", round(f1_default, 4))

    print("\nClassification Report (Default):")
    print(classification_report(y_test, y_pred_default))

    print("Confusion Matrix (Default):")
    print(confusion_matrix(y_test, y_pred_default))

    results.append({
        "Model": name,
        "Threshold": 0.5,
        "Accuracy": acc_default,
        "Precision": prec_default,
        "Recall": rec_default,
        "F1 Score": f1_default
    })

    # ---------------------
    # Custom threshold = 0.4
    # ---------------------
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred_custom = (y_prob > 0.4).astype(int)

    acc_custom = accuracy_score(y_test, y_pred_custom)
    prec_custom = precision_score(y_test, y_pred_custom)
    rec_custom = recall_score(y_test, y_pred_custom)
    f1_custom = f1_score(y_test, y_pred_custom)

    print("\n--- Custom Threshold (0.4) ---")
    print("Accuracy :", round(acc_custom, 4))
    print("Precision:", round(prec_custom, 4))
    print("Recall   :", round(rec_custom, 4))
    print("F1 Score :", round(f1_custom, 4))

    print("\nClassification Report (Custom 0.4):")
    print(classification_report(y_test, y_pred_custom))

    print("Confusion Matrix (Custom 0.4):")
    print(confusion_matrix(y_test, y_pred_custom))

    results.append({
        "Model": name,
        "Threshold": 0.4,
        "Accuracy": acc_custom,
        "Precision": prec_custom,
        "Recall": rec_custom,
        "F1 Score": f1_custom
    })

# -------------------------
# 5. Results summary table
# -------------------------
results_df = pd.DataFrame(results)

print("\n===== MODEL COMPARISON =====")
print(results_df.sort_values(by=["Recall", "F1 Score"], ascending=False))

# Save full comparison
results_df.to_csv(dashboard_dir / "model_comparison_with_thresholds.csv", index=False)

print(f"\n✅ Saved results to: {dashboard_dir / 'model_comparison_with_thresholds.csv'}")