# fit_logistic.py
import json, numpy as np, joblib, os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

# === Load calibration data ===
data = json.load(open("meta_outputs.json"))
X = np.array([d["meta_prob"] for d in data]).reshape(-1, 1)
y = np.array([d["label"] for d in data])

# === Train logistic (Platt) calibrator ===
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
clf = LogisticRegression(solver="liblinear")

y_prob_cv = cross_val_predict(clf, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
print("CV AUC:", roc_auc_score(y, y_prob_cv))

clf.fit(X, y)
os.makedirs("models", exist_ok=True)
joblib.dump(clf, "models/meta_calibrator.joblib")
print("💾 Saved Logistic calibrator → models/meta_calibrator.joblib")

# optional copy to root for predictor
joblib.dump(clf, "meta_calibrator.joblib")
print("💾 Saved Logistic calibrator → meta_calibrator.joblib")
