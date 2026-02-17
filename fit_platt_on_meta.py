# File: D:\Pneumonia\fit_platt_on_meta.py
import os, joblib, json, numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from pathlib import Path

MODULE_DIR = r"D:\Pneumonia"
META_MODEL_PATH = os.path.join(MODULE_DIR, "meta_model_stacked.h5")
VAL_DIR = os.path.join(MODULE_DIR, "archive", "chest_xray", "val")
OUT_JOBLIB = os.path.join(MODULE_DIR, "platt_calibrators.joblib")

# 1) load meta model
meta = load_model(META_MODEL_PATH, compile=False)
print("Loaded meta model:", META_MODEL_PATH)

# 2) prepare validation dataset by building stacked vectors using your existing script logic.
# For simplicity we'll reuse the predict pipeline per-sample: load base models on-demand via your v2 module if available.
# This script expects predict_pneumonia_fixed_v2.predict_image to be importable and to accept debug=True to return meta_raw.
try:
    from predict_pneumonia_fixed import predict_image
except Exception:
    raise SystemExit("Please place predict_pneumonia_fixed_v2.py in the same folder so this script can import predict_image.")

# collect meta_raw and labels from val set
xs = []
ys = []
val_normal = Path(VAL_DIR) / "NORMAL"
val_pne = Path(VAL_DIR) / "PNEUMONIA"
for p in sorted(val_normal.glob("*")):
    xs.append(str(p)); ys.append(0)
for p in sorted(val_pne.glob("*")):
    xs.append(str(p)); ys.append(1)

if len(xs) == 0:
    raise SystemExit("No validation images found in " + VAL_DIR)

meta_raws = []
print("Computing meta raw outputs on", len(xs), "val samples (this may take a while)...")
for i, fp in enumerate(xs):
    r = predict_image(fp, verbose=False, debug=False)
    meta_raws.append(r["meta_prob_raw"])
    if i % 20 == 0:
        print(" processed", i)

X = np.array(meta_raws).reshape(-1,1)
y = np.array(ys)

# 3) fit Platt (LogisticRegression)
clf = LogisticRegression(solver="lbfgs", max_iter=1000)
clf.fit(X, y)
p_cal = clf.predict_proba(X)[:,1]
print("Train acc (raw meta):", accuracy_score(y, (X[:,0] >= 0.5).astype(int)))
print("Train acc (platt):    ", accuracy_score(y, (p_cal >= 0.5).astype(int)))

# 4) save calibrator
joblib.dump({"meta_model_stacked.h5": {"type":"platt", "model": clf}}, OUT_JOBLIB)
print("Saved Platt calibrator to", OUT_JOBLIB)
