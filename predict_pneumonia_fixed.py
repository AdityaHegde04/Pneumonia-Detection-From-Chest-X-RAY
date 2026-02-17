"""
predict_pneumonia_fixed_v2.py
Robust stacked-ensemble predictor with calibration, memory-growth, and debug flag.

Usage (demo):
  conda activate tfgpu
  python -c "from predict_pneumonia_fixed_v2 import predict_image; print(predict_image(r'D:\\Pneumonia\\archive\\chest_xray\\test\\PNEUMONIA\\person100_bacteria_481.jpeg', verbose=False))"

Functions:
  - predict_image(img_path, threshold=0.5, verbose=True, debug=False)
      returns a dict with calibrated meta probability, label, and small diagnostics.
"""

import os
import sys
import traceback
from pathlib import Path
import json

import numpy as np
import cv2
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model

# ---------------- CONFIG (edit paths if needed) ----------------
MODULE_DIR = os.path.dirname(__file__)
BASE_MODEL_PATHS = [
    os.path.join(MODULE_DIR, "vgg16.h5"),
    os.path.join(MODULE_DIR, "resnet_full_model.h5"),
    os.path.join(MODULE_DIR, "alexnet.h5"),
    os.path.join(MODULE_DIR, "googlenet.h5"),
]
META_MODEL_PATH = os.path.join(MODULE_DIR, "meta_model_stacked.h5")
POSITIVE_CLASS_INDEX = 1  # index for Pneumonia class if meta returns softmax
CALIBRATOR_CANDIDATES = [
    os.path.join(MODULE_DIR, "meta_calibrator.joblib"),
    os.path.join(MODULE_DIR, "models", "meta_calibrator.joblib"),
    r"D:\Pneumonia\models\meta_calibrator.joblib",
    os.path.join(MODULE_DIR, "platt_calibrators.joblib"),
    os.path.join(MODULE_DIR, "calibration.json"),
]
# ----------------------------------------------------------------

# Allow user to override GPU usage by setting env var BEFORE importing TF.
# Do NOT hard-disable GPU here; comment or set CUDA_VISIBLE_DEVICES externally if desired.
# Enable memory growth to avoid large OOMs when possible.
try:
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for g in gpus:
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except Exception:
                pass
except Exception:
    pass

# Globals
_members = []
_meta = None
_calibrator = None  # could be sklearn logistic/isotonic or other

# --- Load calibrator if present (joblib or JSON temperature mapping) ---
def _try_load_calibrator():
    global _calibrator
    _calibrator = None
    for p in CALIBRATOR_CANDIDATES:
        if not p:
            continue
        try:
            if os.path.isfile(p):
                # JSON temperature map
                if p.lower().endswith(".json"):
                    with open(p) as f:
                        data = json.load(f)
                    _calibrator = {"__temp_map__": data}
                    print("Loaded temperature JSON calibrator:", p)
                    return

                # joblib (could be sklearn object OR a mapping dict)
                obj = joblib.load(p)
                print("Loaded calibrator (joblib):", p, " type:", type(obj))
                # If it's a dict mapping filenames -> {'type':..., 'model': clf}, extract model
                if isinstance(obj, dict):
                    # prefer exact meta model basename key
                    meta_key = os.path.basename(META_MODEL_PATH)
                    if meta_key in obj and isinstance(obj[meta_key], dict) and 'model' in obj[meta_key]:
                        _calibrator = obj[meta_key]['model']
                        print(f"  Using inner calibrator for meta model key: {meta_key} (type: {type(_calibrator)})")
                        return
                    # else, if dict maps to a single calibrator under a single key, try to extract that model
                    # (useful if saved as {"meta_model_stacked.h5": {...}} or similar)
                    # find first value that looks like {'model': clf}
                    for k, v in obj.items():
                        if isinstance(v, dict) and 'model' in v:
                            _calibrator = v['model']
                            print(f"  Using first inner calibrator found under key: {k} (type: {type(_calibrator)})")
                            return
                    # if the dict itself is directly a sklearn object serialized weirdly, keep it
                    # otherwise save the dict as mapping for temp-map fallback
                    # (fall back to storing whole dict; it might be a temp-map)
                    _calibrator = obj
                    print("  Loaded object is a dict but no inner 'model' found; keeping dict as calibrator.")
                    return
                else:
                    # Not a dict: assume it's a sklearn calibrator object (predict_proba/predict)
                    _calibrator = obj
                    return
        except Exception as e:
            print("Failed to load calibrator at", p, "->", e)
            _calibrator = None
    print("No calibrator loaded (will use meta_model raw output if available).")


# --- Helper: safely load models once ---
def _load_models_once():
    global _members, _meta
    if _members and _meta is not None:
        return

    _members = []
    print("=== Loading base models ===")
    for p in BASE_MODEL_PATHS:
        try:
            if not p or not os.path.isfile(p):
                print(f" - skip missing base model: {p}")
                continue
            print("Loading:", p)
            m = load_model(p, compile=False)
            _members.append(m)
            print("  ✅ loaded", os.path.basename(p), "input_shape:", m.input_shape)
        except Exception as e:
            print(f"  ❌ failed to load {p}: {e}")
            traceback.print_exc()
            # continue (we still allow running with subset of models)
    print("=== Loading meta model ===")
    if not os.path.isfile(META_MODEL_PATH):
        raise FileNotFoundError(f"Missing meta model: {META_MODEL_PATH}")
    try:
        _meta = load_model(META_MODEL_PATH, compile=False)
        print("  ✅ meta model loaded, input_shape:", _meta.input_shape)
    except Exception as e:
        print("  ❌ failed to load meta model:", e)
        traceback.print_exc()
        raise

# --- Image preprocessing helpers ---
def model_input_hw_ch(model):
    shape = getattr(model, "input_shape", None)
    if isinstance(shape, list):
        shape = shape[0]
    if shape is None:
        return (224, 224, 3)
    if len(shape) == 4:
        _, h, w, c = shape
    elif len(shape) == 3:
        h, w, c = shape
    else:
        return (224, 224, 3)
    return int(h or 224), int(w or 224), int(c or 3)

def _read_and_prepare_image(img_path, target_w, target_h, target_c):
    # read with OpenCV
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Image not readable: {img_path}")

    # drop alpha channel if present
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]

    # convert BGR -> RGB if colored
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # resize (note OpenCV takes width,height order)
    resized = cv2.resize(img, (target_w, target_h))

    # ensure channels
    if target_c == 1:
        if resized.ndim == 3:
            resized = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
            resized = np.expand_dims(resized, -1)
    else:
        if resized.ndim == 2:
            resized = np.stack([resized] * target_c, axis=-1)
        elif resized.ndim == 3 and resized.shape[2] != target_c:
            # pad or trim channels
            tmp = np.zeros((target_h, target_w, target_c), dtype=resized.dtype)
            ch = min(resized.shape[2], target_c)
            tmp[..., :ch] = resized[..., :ch]
            resized = tmp

    arr = resized.astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)  # shape (1,H,W,C)

# --- Flatten and coerce model outputs to reasonable probability-like vectors ---
def _flatten_model_output(out):
    """
    Convert keras predict output (ndarray or list) to ndarray shape (1, D).
    """
    if isinstance(out, (list, tuple)):
        parts = []
        for o in out:
            a = np.asarray(o)
            if a.ndim > 1:
                parts.append(a.reshape(a.shape[0], -1))
            else:
                parts.append(a.reshape(a.shape[0], 1))
        arr = np.hstack(parts)
    else:
        arr = np.asarray(out)
        if arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr

def _to_probability_vector(flat_arr):
    """
    Try to get a probability-like 1D vector from flattened array (shape (1, D) or (N, D)).
    Strategy:
      - If D >= 2 and values in [0,1], assume softmax probs -> take last column (class prob)
      - If values outside [0,1], treat as logits -> apply sigmoid elementwise and take last element
      - Else if single-column and in [0,1], use it
    Returns 1D np.array of length N (here N=1 usually)
    """
    a = np.asarray(flat_arr)
    if a.ndim == 2 and a.shape[1] >= 2:
        # if looks like probabilities (all in [0,1]), take last column
        if np.all((a >= 0.0) & (a <= 1.0)):
            return a[:, -1]
        # else treat each as logits -> apply softmax across columns and take last
        try:
            exp = np.exp(a - a.max(axis=1, keepdims=True))
            sm = exp / exp.sum(axis=1, keepdims=True)
            return sm[:, -1]
        except Exception:
            pass
    # single-dim or fallback
    if a.ndim == 2 and a.shape[1] == 1:
        v = a[:, 0]
        if np.all((v >= 0.0) & (v <= 1.0)):
            return v
        # else treat as logits
        return 1.0 / (1.0 + np.exp(-v))
    # final fallback: flatten and sigmoid first element
    flat = a.reshape(a.shape[0], -1)
    v = flat[:, -1]
    # if values out of [0,1], sigmoid
    if np.any((v < 0.0) | (v > 1.0)):
        return 1.0 / (1.0 + np.exp(-v))
    return v

# --- Build stacked vector from base models ---
def _build_stacked_vector_for_image(img_path, verbose=True):
    _load_models_once()
    if len(_members) == 0:
        raise RuntimeError("No base models loaded.")

    per_member_vectors = []
    per_model_outputs = []
    preprocess_stats = []

    for i, m in enumerate(_members):
        h, w, c = model_input_hw_ch(m)
        if verbose:
            print(f"[member {i+1}/{len(_members)}] expecting {h}x{w}x{c}")
        x = _read_and_prepare_image(img_path, target_w=w, target_h=h, target_c=c)
        if verbose:
            print(f"  prepared input shape: {x.shape} (min:{float(x.min()):.4f} mean:{float(x.mean()):.4f})")
        preprocess_stats.append({
            "model_index": i,
            "shape": tuple(x[0].shape),
            "min": float(x.min()),
            "mean": float(x.mean()),
            "std": float(x.std()),
        })

        # Predict with OOM fallback
        try:
            out = m.predict(x, verbose=0)
        except tf.errors.ResourceExhaustedError:
            if verbose:
                print("  GPU OOM for member -> retrying on CPU")
            with tf.device("/CPU:0"):
                out = m.predict(x, verbose=0)

        per_model_outputs.append(out)
        flat = _flatten_model_output(out)   # shape (1, D)
        prob_vec = _to_probability_vector(flat)  # length 1 (per-sample)
        # ensure shape (1, D') to concatenate later
        prob_vec = np.asarray(prob_vec).reshape(1, -1)
        per_member_vectors.append(prob_vec)
        if verbose:
            print(f"  flattened -> prob-like shape: {prob_vec.shape}")

    stacked = np.hstack(per_member_vectors)
    if verbose:
        print(f"[stacked] concatenated shape: {stacked.shape}")
    return stacked, per_model_outputs, preprocess_stats

# --- Prediction entrypoint ---
def predict_image(img_path, threshold=0.5, verbose=True, debug=False):
    """
    Predict single image; returns dict with:
      - meta_prob (calibrated if calibrator present)
      - meta_prob_raw (raw meta output)
      - label, label_name
      - stacked_vector_shape, per_model_output_shapes, preprocess_stats
    If debug=True, includes 'stacked_vector' and 'per_model_outputs' (can be large).
    """
    # Load calibrator if not done
    if _calibrator is None:
        _try_load_calibrator()

    _load_models_once()

    # Build stacked vector
    stacked, per_model_outputs, preprocess_stats = _build_stacked_vector_for_image(img_path, verbose=verbose)

    # Adjust stacked to meta input dim
    meta_shape = getattr(_meta, "input_shape", None)
    if isinstance(meta_shape, list):
        meta_shape = meta_shape[0]
    if meta_shape is None:
        raise RuntimeError("Meta model input shape unknown.")
    if len(meta_shape) == 2:
        expected_dim = int(meta_shape[1])
    else:
        expected_dim = int(meta_shape[-1])

    got_dim = stacked.shape[1]
    if got_dim < expected_dim:
        pad = np.zeros((1, expected_dim - got_dim), dtype=stacked.dtype)
        stacked = np.hstack([stacked, pad])
        if verbose:
            print(f"[WARN] stacked too short {got_dim} -> padded to {expected_dim}")
    elif got_dim > expected_dim:
        if verbose:
            print(f"[WARN] stacked too long {got_dim} -> truncating to {expected_dim}")
        stacked = stacked[:, :expected_dim]

    if verbose:
        print(f"[final stacked] feeding meta shape: {stacked.shape}")

    # Predict with meta (with OOM fallback)
    try:
        meta_out = _meta.predict(stacked, verbose=0)
    except tf.errors.ResourceExhaustedError:
        if verbose:
            print("Meta GPU OOM -> retrying on CPU")
        with tf.device("/CPU:0"):
            meta_out = _meta.predict(stacked, verbose=0)

    meta_arr = np.asarray(meta_out)
    # Interpret meta output robustly
    if meta_arr.ndim == 1:
        meta_raw = float(meta_arr.squeeze())
    elif meta_arr.ndim == 2 and meta_arr.shape[1] == 1:
        meta_raw = float(meta_arr.squeeze())
    elif meta_arr.ndim == 2:
        if meta_arr.shape[1] > POSITIVE_CLASS_INDEX:
            meta_raw = float(meta_arr[0, POSITIVE_CLASS_INDEX])
        else:
            meta_raw = float(meta_arr[0, -1])
    else:
        meta_raw = float(meta_arr.reshape(-1)[0])

    # Apply calibrator if present
    calibrated_prob = float(meta_raw)
    try:
        if _calibrator is not None:
            # JSON temperature mapping
            if isinstance(_calibrator, dict) and "__temp_map__" in _calibrator:
                temp_map = _calibrator["__temp_map__"]
                # meta model filename key check
                key = os.path.basename(META_MODEL_PATH)
                T = temp_map.get(key, temp_map.get("meta", 1.0))
                T = float(T)
                logit = np.log(np.clip(meta_raw, 1e-7, 1 - 1e-7) / (1 - np.clip(meta_raw, 1e-7, 1 - 1e-7)))
                calibrated_prob = float(1.0 / (1.0 + np.exp(-(logit / T))))
                if verbose:
                    print(f"Calibrated via temp map: T={T} raw={meta_raw:.4f} -> cal={calibrated_prob:.4f}")
            # sklearn-like calibrator
            elif hasattr(_calibrator, "predict_proba"):
                probs = _calibrator.predict_proba(np.array([[meta_raw]]))
                if hasattr(_calibrator, "classes_"):
                    cls = list(_calibrator.classes_)
                    idx = cls.index(1) if 1 in cls else -1
                else:
                    idx = -1
                calibrated_prob = float(probs[0, idx])
                if verbose:
                    print(f"Calibrator.predict_proba applied: raw={meta_raw:.4f} -> cal={calibrated_prob:.4f}")
            elif hasattr(_calibrator, "predict"):
                val = _calibrator.predict(np.array([meta_raw]))
                calibrated_prob = float(np.asarray(val).ravel()[0])
                if verbose:
                    print(f"Calibrator.predict applied: raw={meta_raw:.4f} -> cal={calibrated_prob:.4f}")
            else:
                if verbose:
                    print("Loaded calibrator not compatible; using raw meta output.")
    except Exception as e:
        print("Calibrator application failed:", e)
        traceback.print_exc()
        calibrated_prob = float(meta_raw)

    # ✅ Prevent extreme calibrator outputs (e.g., 0.0 or 1.0)
    calibrated_prob = float(np.clip(calibrated_prob, 1e-6, 1 - 1e-6))

    final_prob = float(np.clip(calibrated_prob, 0.0, 1.0))
    label = int(final_prob >= float(threshold))
    label_name = "Pneumonia" if label == 1 else "Normal"

    result = {
        "meta_prob": final_prob,
        "meta_prob_raw": float(meta_raw),
        "label": label,
        "label_name": label_name,
        "stacked_vector_shape": tuple(stacked.shape),
        "per_model_output_shapes": [tuple(np.asarray(o).shape) for o in per_model_outputs],
        "preprocess_stats": preprocess_stats,
    }

    if debug:
        # include raw stacked vector + per-model outputs (can be large)
        result["stacked_vector"] = stacked.tolist()
        # convert per_model_outputs carefully
        pm = []

        for o in per_model_outputs:
            if isinstance(o, (list, tuple)):
                pm.append([np.asarray(x).tolist() for x in o])
            else:
                pm.append(np.asarray(o).tolist())
        result["per_model_outputs"] = pm

    return result

# Demo CLI
if __name__ == "__main__":
    print("=== predict_pneumonia_fixed_v2 demo ===")
    _try_load_calibrator()
    try:
        _load_models_once()
    except Exception as e:
        print("Model loading failed:", e)
        sys.exit(1)

    demo_img = os.path.join(MODULE_DIR, "archive", "chest_xray", "test", "PNEUMONIA")
    # find a sample image
    sample = None
    if os.path.isdir(demo_img):
        for f in sorted(os.listdir(demo_img)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                sample = os.path.join(demo_img, f)
                break
    if not sample:
        print("No demo image found under:", demo_img)
        sys.exit(1)

    try:
        res = predict_image(sample, threshold=0.5, verbose=True, debug=False)
        print("\n🩺 Prediction:", res["label_name"], f"({res['meta_prob']*100:.2f}% confidence)")
        print("Raw meta:", res["meta_prob_raw"])
        print("Stacked shape:", res["stacked_vector_shape"])
    except Exception:
        traceback.print_exc()
        sys.exit(1)





















