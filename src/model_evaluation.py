# =========================
# model_evaluation.py
# =========================

from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# -------------------------
# 1. Paths
# -------------------------
ROOT = Path(__file__).resolve().parents[1]

processed_dir = ROOT / "data" / "processed"
models_dir = ROOT / "models"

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
    print(f"\n===== {name} =====")

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("Accuracy :", round(acc, 4))
    print("Precision:", round(prec, 4))
    print("Recall   :", round(rec, 4))
    print("F1 Score :", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save results
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1
    })

# -------------------------
# 5. Summary table
# -------------------------
results_df = pd.DataFrame(results)

print("\n===== MODEL COMPARISON =====")
print(results_df.sort_values(by="F1 Score", ascending=False))

# Save results
results_df.to_csv(ROOT / "dashboard" / "model_comparison.csv", index=False)

print("\n✅ Model comparison saved!")