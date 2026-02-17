# File: D:\Pneumonia\platt_calibrate.py
import os, joblib, json, numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.isotonic import IsotonicRegression

MODEL_DIR = r"D:\Pneumonia"
VAL_DIR = r"D:\Pneumonia\archive\chest_xray\val"
OUT_CAL = os.path.join(MODEL_DIR, "platt_calibrators.joblib")

def list_val_files(val_dir):
    items = []
    for label, cls in enumerate(["NORMAL","PNEUMONIA"]):
        clsdir = os.path.join(val_dir, cls)
        for fn in sorted(os.listdir(clsdir)):
            items.append((os.path.join(clsdir, fn), label))
    return items

def load_val_for_size(val_files, size=(224,224), color_mode='rgb'):
    X, y = [], []
    for p,label in val_files:
        img = load_img(p, target_size=size, color_mode=color_mode)
        arr = img_to_array(img).astype('float32')/255.0
        if color_mode=='grayscale' and arr.shape[-1]==3:
            arr = arr.mean(axis=-1, keepdims=True)
        X.append(arr); y.append(label)
    return np.array(X), np.array(y)

def compute_ece(probs, labels, n_bins=15):
    bins = np.linspace(0,1,n_bins+1)
    ece = 0.0
    for i in range(n_bins):
        lo,hi = bins[i], bins[i+1]
        mask = (probs>lo)&(probs<=hi)
        if mask.sum()==0: continue
        acc = labels[mask].mean()
        conf = probs[mask].mean()
        ece += (mask.sum()/probs.shape[0]) * abs(acc-conf)
    return ece

# --- main ---
val_files = list_val_files(VAL_DIR)
if not val_files:
    raise SystemExit("No validation images found.")

models = {
    "resnet_full_model.h5": os.path.join(MODEL_DIR, "resnet_full_model.h5"),
    "googlenet.h5": os.path.join(MODEL_DIR, "googlenet.h5")
}
probs = {}
y_ref = None
for name, path in models.items():
    m = load_model(path)
    _, H, W, C = m.input_shape
    H = int(H) if H is not None else 224
    W = int(W) if W is not None else 224
    color = 'grayscale' if int(C)==1 else 'rgb'
    X, y = load_val_for_size(val_files, size=(W,H), color_mode=color)
    if y_ref is None: y_ref = y
    preds_raw = m.predict(X, batch_size=1)
    if isinstance(preds_raw, list):
        preds_raw = preds_raw[0]
    preds = np.array(preds_raw)
    if preds.ndim==2 and preds.shape[1]>=2:
        preds = preds[:,1]
    else:
        preds = preds.reshape(-1)
    preds = np.clip(preds, 1e-7, 1-1e-7)
    probs[name] = preds

calibrators = {}
for name, p in probs.items():
    print("----", name)
    print("raw acc:", accuracy_score(y_ref, (p>=0.5).astype(int)))
    print("raw ECE:", compute_ece(p, y_ref))
    # Platt scaling (logistic on probs)
    X_train = p.reshape(-1,1)
    lr = LogisticRegression(solver='lbfgs')
    lr.fit(X_train, y_ref)
    p_platt = lr.predict_proba(X_train)[:,1]
    print("Platt acc:", accuracy_score(y_ref, (p_platt>=0.5).astype(int)))
    print("Platt ECE:", compute_ece(p_platt, y_ref))
    # also fit isotonic (optional, uncomment to use)
    # ir = IsotonicRegression(out_of_bounds='clip')
    # ir.fit(p, y_ref)
    # p_iso = ir.transform(p)
    # print("Isotonic ECE:", compute_ece(p_iso, y_ref))
    calibrators[name] = {"type":"platt", "model": lr}

joblib.dump(calibrators, OUT_CAL)
print("Saved calibrators to:", OUT_CAL)
print("NOTE: validation set is small ({} samples). Calibrators may be unreliable — prefer larger val set.".format(len(y_ref)))
