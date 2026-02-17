# File: D:\Pneumonia\calibrate_and_ensemble.py
import os, json, numpy as np
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)
    except Exception as e:
        print("Could not set memory growth:", e)
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.metrics import log_loss, accuracy_score
from scipy.optimize import minimize

MODEL_DIR = r"D:\Pneumonia"
VAL_DIR = r"D:\Pneumonia\archive\chest_xray\val"
OUT_JSON = os.path.join(MODEL_DIR, "calibration.json")

def list_val_files(val_dir):
    items = []
    for label, cls in enumerate(["NORMAL","PNEUMONIA"]):
        clsdir = os.path.join(val_dir, cls)
        if not os.path.isdir(clsdir): continue
        for fn in sorted(os.listdir(clsdir)):
            items.append((os.path.join(clsdir, fn), label))
    return items

def load_val_for_model(val_files, target_size=(224,224), color_mode='rgb'):
    X, y = [], []
    for p, label in val_files:
        try:
            img = load_img(p, target_size=target_size, color_mode=color_mode)
            arr = img_to_array(img).astype('float32') / 255.0
            # ensure shape (H,W,1) for grayscale expectations
            if color_mode == 'grayscale' and arr.ndim == 3 and arr.shape[-1] == 3:
                # average channels if somehow loaded RGB
                arr = arr.mean(axis=-1, keepdims=True)
            X.append(arr); y.append(label)
        except Exception as e:
            print("skip", p, e)
    return np.array(X), np.array(y)

def compute_ece(probs, labels, n_bins=15):
    bins = np.linspace(0,1,n_bins+1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (probs>lo)&(probs<=hi)
        if mask.sum()==0: continue
        acc = labels[mask].mean()
        conf = probs[mask].mean()
        ece += (mask.sum()/probs.shape[0]) * abs(acc-conf)
    return ece

def logits_from_probs(p, eps=1e-7):
    p = np.clip(p, eps, 1-eps)
    return np.log(p/(1-p))

def fit_temperature(probs, y):
    logits = logits_from_probs(probs)
    def nll(T):
        scaled = logits / float(T)
        ps = 1/(1+np.exp(-scaled))
        return log_loss(y, ps)
    res = minimize(lambda t: nll(t), x0=np.array([1.0]), bounds=[(0.05, 10.0)])
    return float(res.x)

# --- main ---
print("Listing validation files...")
val_files = list_val_files(VAL_DIR)
if len(val_files) == 0:
    raise SystemExit("No validation images found. Ensure val/NORMAL and val/PNEUMONIA exist and are populated.")

# Choose models to calibrate
model_paths = [
    os.path.join(MODEL_DIR, "resnet_full_model.h5"),
    os.path.join(MODEL_DIR, "googlenet.h5")
]
for p in model_paths:
    if not os.path.isfile(p):
        raise SystemExit(f"Missing model file: {p}")

models = []
for p in model_paths:
    print("Loading model:", p)
    m = load_model(p)
    models.append((os.path.basename(p), m))

probs_dict = {}
y_ref = None

for name, model in models:
    ishape = model.input_shape
    if len(ishape) == 4:
        _, H, W, C = ishape
    else:
        raise SystemExit(f"Unexpected input_shape for model {name}: {ishape}")
    H = int(H) if H is not None else 224
    W = int(W) if W is not None else 224
    C = int(C) if C is not None else 3
    color_mode = 'grayscale' if C == 1 else 'rgb'
    print(f"Preparing val images for {name}: target_size=({H},{W}), color_mode={color_mode}")

    X_val, y_val = load_val_for_model(val_files, target_size=(W,H), color_mode=color_mode)
    if y_ref is None:
        y_ref = y_val
    else:
        if len(y_ref) != len(y_val) or not np.all(y_ref == y_val):
            print("Warning: label/order mismatch between models' val loads. Calibration may be incorrect.")

    if C == 1 and X_val.ndim == 4 and X_val.shape[-1] == 3:
        X_val = X_val.mean(axis=-1, keepdims=True)

    print(f"Predicting with {name} on {len(X_val)} samples (batch_size=1)...")
    # use small batch to reduce memory pressure
    preds_raw = model.predict(X_val, batch_size=1)

# handle Keras returning list outputs, multi-output, or softmax (N,2)
if isinstance(preds_raw, list):
    preds_raw = preds_raw[0]
preds_raw = np.array(preds_raw)

# If model outputs class logits/probabilities as shape (N,2), take prob of positive class
if preds_raw.ndim == 2 and preds_raw.shape[1] >= 2:
    probs = preds_raw[:, 1]
else:
    # flatten anything else to (N,)
    probs = preds_raw.reshape(-1)

probs = np.clip(probs, 1e-7, 1 - 1e-7)
probs_dict[name] = probs
# Fit temperature scaling and compute calibrated probs
temps = {}
calibrated = {}
for name, preds in probs_dict.items():
    print("Metrics (raw) for", name, "acc:", accuracy_score(y_ref, (preds>=0.5).astype(int)),
          "ECE:", compute_ece(preds, y_ref))
    T = fit_temperature(preds, y_ref)
    temps[name] = T
    cal = 1/(1+np.exp(-(logits_from_probs(preds)/T)))
    calibrated[name] = cal
    print(f"Fitted temperature for {name}: {T:.4f}  | acc(cal): {accuracy_score(y_ref, (cal>=0.5).astype(int))}  | ECE(cal): {compute_ece(cal, y_ref):.4f}")

ensemble = np.mean(np.vstack([v for v in calibrated.values()]), axis=0)
print("Ensemble acc:", accuracy_score(y_ref, (ensemble>=0.5).astype(int)),
      "Ensemble ECE:", compute_ece(ensemble, y_ref))

with open(OUT_JSON, "w") as f:
    json.dump(temps, f, indent=2)

print("Saved temperatures to:", OUT_JSON)
print("Done.")
