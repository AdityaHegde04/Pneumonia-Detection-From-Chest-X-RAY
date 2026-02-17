# fit_iso.py
import json, numpy as np, joblib, os
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

data = json.load(open("meta_outputs.json"))
X = np.array([d["meta_prob"] for d in data])
y = np.array([d["label"] for d in data])

iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(X, y)

y_pred = iso.predict(X)
print("✅ Trained Isotonic calibrator successfully")
print("AUC (train):", roc_auc_score(y, y_pred))
print("Calibrated range:", y_pred.min(), "→", y_pred.max())

os.makedirs("models", exist_ok=True)
joblib.dump(iso, "models/meta_calibrator.joblib")
print("💾 Saved isotonic calibrator to models/meta_calibrator.joblib")
