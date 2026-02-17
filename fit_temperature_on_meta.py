# D:\Pneumonia\fit_temperature_on_meta.py
import os, json, math, numpy as np
from pathlib import Path
from scipy.optimize import minimize
from sklearn.metrics import log_loss
from predict_pneumonia_fixed import predict_image

MODULE_DIR = r"D:\Pneumonia"
VAL_DIR = Path(MODULE_DIR) / "archive" / "chest_xray" / "val"
OUT_JSON = Path(MODULE_DIR) / "calibration.json"
META_KEY = Path(MODULE_DIR).joinpath("meta_model_stacked.h5").name

def compute_ece(probs, labels, n_bins=15):
    bins = np.linspace(0,1,n_bins+1)
    ece = 0.0
    for i in range(n_bins):
        lo,hi = bins[i],bins[i+1]
        mask = (probs>lo)&(probs<=hi)
        if mask.sum()==0: continue
        acc = labels[mask].mean()
        conf = probs[mask].mean()
        ece += (mask.sum()/probs.shape[0]) * abs(acc-conf)
    return ece

xs, ys = [], []
for fn in sorted((VAL_DIR/"NORMAL").glob("*")):
    if fn.suffix.lower() in (".jpg",".jpeg",".png"):
        xs.append(str(fn)); ys.append(0)
for fn in sorted((VAL_DIR/"PNEUMONIA").glob("*")):
    if fn.suffix.lower() in (".jpg",".jpeg",".png"):
        xs.append(str(fn)); ys.append(1)

if not xs:
    raise SystemExit("No validation images found at " + str(VAL_DIR))

meta_raws = []
labels = []
print("Computing meta raw outputs for", len(xs), "samples...")
for i, p in enumerate(xs):
    r = predict_image(p, verbose=False, debug=False)
    meta_raws.append(float(r.get("meta_prob_raw", r.get("meta_prob", 0.0))))
    labels.append(int(r.get("label", 0)))
    if (i+1) % 50 == 0:
        print(" processed", i+1)

meta_raws = np.array(meta_raws)
labels = np.array(labels)
eps = 1e-7
meta_raws = np.clip(meta_raws, eps, 1-eps)

# Convert to logits
logits = np.log(meta_raws / (1 - meta_raws))

def nll_for_T(T):
    T = float(T[0])
    scaled = logits / T
    probs = 1.0 / (1.0 + np.exp(-scaled))
    return log_loss(labels, probs)

res = minimize(lambda x: nll_for_T(x), x0=[1.0], bounds=[(0.05, 10.0)], method="L-BFGS-B")
T_opt = float(res.x[0])
print("Fitted temperature T =", T_opt)

probs_before = meta_raws
logits = np.log(probs_before/(1-probs_before))
probs_after = 1.0 / (1.0 + np.exp(-(logits / T_opt)))

ece_before = compute_ece(probs_before, labels, n_bins=15)
ece_after = compute_ece(probs_after, labels, n_bins=15)
print(f"ECE before: {ece_before:.6f}   after: {ece_after:.6f}")

out = { META_KEY: float(T_opt), "meta": float(T_opt) }
with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=2)
print("Saved temperature map to:", OUT_JSON)
