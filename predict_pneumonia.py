# predict_pneumonia_fixed.py
import os, sys, traceback
import numpy as np
import cv2
import tensorflow as tf
from keras.models import load_model

# ---------------- CONFIG (edit paths if needed) ----------------
BASE_MODEL_PATHS = [
    r"D:\Pneumonia\vgg16.h5",
    r"D:\Pneumonia\resnet_full_model.h5",
    r"D:\Pneumonia\alexnet.h5",
    r"D:\Pneumonia\googlenet.h5"
]
META_MODEL_PATH = r"D:\Pneumonia\meta_model_stacked.h5"
POSITIVE_CLASS_INDEX = 1   # not used for building stacked features here; kept for compatibility
# --------------------------------------------------------------

# Globals so models are loaded once per session
_members = None
_meta = None

def _load_models_once():
    global _members, _meta
    if _members is not None and _meta is not None:
        return
    # load base models
    _members = []
    for p in BASE_MODEL_PATHS:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing base model: {p}")
        _members.append(load_model(p, compile=False))
    # load meta-model
    if not os.path.exists(META_MODEL_PATH):
        raise FileNotFoundError(f"Missing meta model: {META_MODEL_PATH}")
    _meta = load_model(META_MODEL_PATH)

def model_input_hw_ch(model):
    """Return (H,W,C) expected by model input (fallback to 224,224,3)."""
    shape = getattr(model, "input_shape", None)
    if isinstance(shape, list):
        shape = shape[0]
    if shape is None:
        return (224,224,3)
    if len(shape) == 4:
        _, h, w, c = shape
    elif len(shape) == 3:
        h, w, c = shape
    else:
        return (224,224,3)
    return int(h or 224), int(w or 224), int(c or 3)

def _preprocess_image_for_model(img_path, model):
    """Preprocess single image to model's expected shape and channels; returns (1,H,W,C) float32 [0-1]."""
    h,w,c = model_input_hw_ch(model)
    img_bgr = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img_bgr is None:
        raise FileNotFoundError(f"Image not readable: {img_path}")
    # convert to RGB if color
    if img_bgr.ndim == 3:
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        img = img_bgr.copy()
    resized = cv2.resize(img, (w, h))
    if c == 1:
        if resized.ndim == 3 and resized.shape[2] == 3:
            resized = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        resized = np.expand_dims(resized, axis=-1)
    else:
        if resized.ndim == 2:
            resized = np.stack([resized]*c, axis=-1)
        elif resized.ndim == 3 and resized.shape[2] != c:
            # trim or pad channels
            tmp = np.zeros((h, w, c), dtype=resized.dtype)
            ch = min(resized.shape[2], c)
            tmp[..., :ch] = resized[..., :ch]
            resized = tmp
    arr = resized.astype('float32') / 255.0
    return np.expand_dims(arr, axis=0)

def _flatten_model_output(out):
    """Convert model.predict output (ndarray or list) to a 2D np.ndarray (1, D)."""
    if isinstance(out, list):
        # join horizontally
        try:
            arr = np.hstack([np.asarray(o) for o in out])
        except Exception:
            arr = np.asarray(out[0])
    else:
        arr = np.asarray(out)
    # ensure shape is (1, D) or (N, D); for our use N==1
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim == 2:
        pass
    else:
        # higher-dim output (e.g. feature map) — flatten to vector
        arr = arr.reshape(arr.shape[0], -1)
    return arr

def _build_stacked_vector_for_image(img_path, verbose=True):
    """Return stacked vector (1, total_features) constructed by concatenating raw outputs of each member."""
    _load_models_once()
    per_member_vectors = []
    for i, m in enumerate(_members):
        if verbose:
            print(f"[member {i+1}/{len(_members)}] input expected: {model_input_hw_ch(m)}")
        x = _preprocess_image_for_model(img_path, m)
        if verbose:
            print(f"  input fed shape: {x.shape}")
        try:
            out = m.predict(x, verbose=0)
        except tf.errors.ResourceExhaustedError:
            # fallback to CPU
            if verbose:
                print("  GPU OOM -> retrying on CPU")
            with tf.device('/CPU:0'):
                out = m.predict(x, verbose=0)
        arr = _flatten_model_output(out)   # shape (1, D_i)
        if verbose:
            print(f"  raw output shape (flattened): {arr.shape}")
        per_member_vectors.append(arr)
    # horizontally concatenate
    stacked = np.hstack(per_member_vectors)  # (1, sum(D_i))
    if verbose:
        print(f"[stacked] concatenated shape: {stacked.shape}")
    return stacked

def predict_image(img_path, threshold=0.5, verbose=True):
    """
    Predict single image using base models + meta-model.
    Behavior:
      - Builds stacked vector by concatenating each base-model's full output vector for the image.
      - If stacked length != meta expected input dim:
           * If smaller -> pad with zeros on the right.
           * If larger  -> truncate on the right (warn).
    Returns: dict { 'stacked_vector': np.ndarray (1, expected_dim), 'meta_prob': float, 'label': int }
    """
    _load_models_once()
    stacked = _build_stacked_vector_for_image(img_path, verbose=verbose)  # (1, got_dim)

    # introspect meta expected dim
    meta_input_shape = getattr(_meta, "input_shape", None)
    if isinstance(meta_input_shape, list):
        meta_input_shape = meta_input_shape[0]
    if meta_input_shape is None:
        raise RuntimeError("Unable to read meta model input shape.")
    expected_dim = int(meta_input_shape[1])
    got_dim = stacked.shape[1]
    if got_dim < expected_dim:
        pad = np.zeros((1, expected_dim - got_dim), dtype=stacked.dtype)
        stacked_padded = np.hstack([stacked, pad])
        if verbose:
            print(f"[WARN] stacked vector too short: {got_dim} -> padding to {expected_dim}")
        stacked = stacked_padded
    elif got_dim > expected_dim:
        # truncate (warning)
        if verbose:
            print(f"[WARN] stacked vector too long: {got_dim} -> truncating to {expected_dim}")
        stacked = stacked[:, :expected_dim]

    if verbose:
        print(f"[final stacked] shape fed to meta: {stacked.shape}")

    try:
        meta_out = _meta.predict(stacked, verbose=0)
    except tf.errors.ResourceExhaustedError:
        if verbose:
            print("Meta model GPU OOM -> retrying on CPU")
        with tf.device('/CPU:0'):
            meta_out = _meta.predict(stacked, verbose=0)

    # convert meta output to probability of pneumonia
    meta_arr = np.asarray(meta_out)
    if meta_arr.ndim == 1:
        meta_prob = float(meta_arr.squeeze())
    elif meta_arr.ndim == 2 and meta_arr.shape[1] == 1:
        meta_prob = float(meta_arr.squeeze())
    elif meta_arr.ndim == 2:
        # multiclass: take POSITIVE_CLASS_INDEX if available else last column
        if meta_arr.shape[1] > POSITIVE_CLASS_INDEX:
            meta_prob = float(meta_arr[0, POSITIVE_CLASS_INDEX])
        else:
            meta_prob = float(meta_arr[0, -1])
    else:
        meta_prob = float(meta_arr.reshape(-1)[0])
    label = int(meta_prob >= threshold)
    return {"stacked_vector": stacked, "meta_prob": meta_prob, "label": label}

# Verbose demo when run directly
if __name__ == "__main__":
    print("=== predict_pneumonia_fixed (demo) ===")
    try:
        print("Model files present:")
        for p in BASE_MODEL_PATHS + [META_MODEL_PATH]:
            print(" ", p, "->", "FOUND" if os.path.exists(p) else "MISSING")
        # load and run demo image (auto-select if user-specified not found)
        demo_img = r"D:\New folder\PNEUMONITIS 4.jpg"
        if not os.path.exists(demo_img):
            # auto-select any test image
            folder = r"D:\Pneumonia\archive\chest_xray\test"
            demo_img = None
            for root, dirs, files in os.walk(folder):
                for f in files:
                    if f.lower().endswith(('.png','.jpg','.jpeg')):
                        demo_img = os.path.join(root, f)
                        break
                if demo_img:
                    break
            if demo_img is None:
                raise FileNotFoundError("No demo image found in test folder.")
            print("Auto-selected demo image:", demo_img)
        else:
            print("Using demo image:", demo_img)

        _load_models_once()
        res = predict_image(demo_img, threshold=0.5, verbose=True)
        print("\nFINAL OUTPUT:", res)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
