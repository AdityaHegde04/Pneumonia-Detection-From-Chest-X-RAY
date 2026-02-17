# fit_meta_calibrator.py
import json, numpy as np, joblib, os
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# === Load meta outputs ===
data = json.load(open("meta_outputs.json"))
X = np.array([[d["meta_prob"]] for d in data])   # (n,1)
y = np.array([d["label"] for d in data])

print("Shapes:", X.shape, y.shape)
print("Label counts:", np.bincount(y))

# === Fit logistic calibration ===
cal = LogisticRegression(max_iter=2000)
cal.fit(X, y)
print("✅ Trained calibrator successfully.")
print("Coefficients:", cal.coef_, "Intercept:", cal.intercept_)

# === Quick check ===
y_pred = cal.predict_proba(X)[:, 1]
print("AUC (train):", roc_auc_score(y, y_pred))
print("Prob range after calibration:", y_pred.min(), y_pred.max())

# === Save ===
os.makedirs("models", exist_ok=True)
joblib.dump(cal, "models/meta_calibrator.joblib")
print("💾 Saved to models/meta_calibrator.joblib")
