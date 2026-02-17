# debug_predict.py
"""
Full debug script — robust, self-contained.
Place this file in D:\Pneumonia and run from your tfgpu env:

    conda activate tfgpu
    python debug_predict.py

If GPU OOM persists, uncomment the line that sets CUDA_VISIBLE_DEVICES="" to force CPU.
"""

import os
import sys
import traceback
import numpy as np
from pathlib import Path

# If you want to force CPU (no GPU) to avoid OOM, uncomment the next line BEFORE importing TF:
# os.environ["CUDA_VISIBLE_DEVICES"] = ""

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Try to enable memory growth (safe to call)
try:
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
except Exception as e:
    print("Could not set memory growth:", e)

# Optional preprocessors
try:
    from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
except Exception:
    vgg_preprocess = None
try:
    from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
except Exception:
    resnet_preprocess = None
try:
    from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_preprocess
except Exception:
    inception_preprocess = None

# === Edit these paths to match your files ===
VGG_PATH    = Path(r"D:\Pneumonia\vgg16.h5")
RESNET_PATH = Path(r"D:\Pneumonia\resnet_full_model.h5")
ALEX_PATH   = Path(r"D:\Pneumonia\alexnet.h5")
GOOG_PATH   = Path(r"D:\Pneumonia\googlenet.h5")
META_PATH   = Path(r"D:\Pneumonia\meta_model_stacked.h5")
IMG_PATH    = Path(r"D:\New folder\PNEUMONITIS 4.jpg")
# ==========================================

def check_files(paths):
    ok = True
    for p in paths:
        print(p, "exists:", p.exists())
        if not p.exists():
            ok = False
    return ok

def model_input_spec(model):
    shp = getattr(model, "input_shape", None)
    if shp is None:
        return (224, 224, 3)
    if isinstance(shp, tuple):
        if len(shp) == 4:
            _, h, w, c = shp
            return (int(h) if h is not None else 224, int(w) if w is not None else 224, int(c) if c is not None else 3)
        if len(shp) == 3:
            h, w, c = shp
            return (int(h) if h is not None else 224, int(w) if w is not None else 224, int(c) if c is not None else 3)
    return (224, 224, 3)

def pick_preprocessor(model_path):
    name = model_path.name.lower()
    if "vgg" in name and vgg_preprocess is not None:
        return vgg_preprocess, "vgg_preprocess"
    if "resnet" in name and resnet_preprocess is not None:
        return resnet_preprocess, "resnet_preprocess"
    if ("inception" in name or "goog" in name) and inception_preprocess is not None:
        return inception_preprocess, "inception_preprocess"
    return lambda x: x / 255.0, "simple_/255"

def load_image_for(size_hwc, img_path, preprocessor):
    h, w, c = size_hwc
    # load_img expects (height, width)
    pil = image.load_img(img_path, target_size=(h, w), color_mode='rgb')
    arr = image.img_to_array(pil)  # shape (h,w,3)
    # Convert channels if needed
    if c == 1 and arr.shape[-1] == 3:
        gray = np.dot(arr[..., :3], [0.2989, 0.5870, 0.1140])
        arr = np.expand_dims(gray, axis=-1)  # (h,w,1)
    if c == 3 and arr.shape[-1] == 1:
        # tile single channel into 3 channels
        arr = np.concatenate([arr, arr, arr], axis=-1)
    batch = np.expand_dims(arr.copy(), 0).astype(np.float32)
    try:
        processed = preprocessor(batch)
    except Exception:
        processed = batch / 255.0
    return processed

def safe_predict(model, x, name):
    try:
        return model.predict(x)
    except Exception as e:
        print(f"Error during predict() on model {name}: {e}")
        traceback.print_exc()
        raise

def to_vector(output):
    if isinstance(output, (list, tuple)):
        parts = []
        for o in output:
            parts.append(np.array(o).flatten())
        return np.concatenate(parts)
    else:
        return np.array(output).flatten()

def main():
    if not check_files([VGG_PATH, RESNET_PATH, ALEX_PATH, GOOG_PATH, META_PATH, IMG_PATH]):
        print("Missing files — fix the paths at the top of the script and re-run.")
        sys.exit(1)

    print("\nLoading models (may take a while)...")
    vgg = load_model(str(VGG_PATH))
    resnet = load_model(str(RESNET_PATH))
    alex = load_model(str(ALEX_PATH))
    goog = load_model(str(GOOG_PATH))
    meta = load_model(str(META_PATH))
    print("Models loaded.\n")

    # determine specs + preprocessors
    specs = {}
    preprocessors = {}
    for key, mdl, path in [("vgg", vgg, VGG_PATH), ("resnet", resnet, RESNET_PATH),
                          ("alex", alex, ALEX_PATH), ("goog", goog, GOOG_PATH)]:
        specs[key] = model_input_spec(mdl)
        pre_fn, pre_name = pick_preprocessor(path)
        preprocessors[key] = (pre_fn, pre_name)
        print(f"{key}: input spec (h,w,c)={specs[key]}, preprocessor={pre_name}")

    # prepare inputs
    x_vgg  = load_image_for(specs["vgg"], str(IMG_PATH), preprocessors["vgg"][0])
    x_res  = load_image_for(specs["resnet"], str(IMG_PATH), preprocessors["resnet"][0])
    x_alex = load_image_for(specs["alex"], str(IMG_PATH), preprocessors["alex"][0])
    x_goog = load_image_for(specs["goog"], str(IMG_PATH), preprocessors["goog"][0])

    print("\nPrepared image shapes and ranges:")
    print("x_vgg",  x_vgg.shape, "min/max", float(x_vgg.min()), float(x_vgg.max()))
    print("x_res",  x_res.shape, "min/max", float(x_res.min()), float(x_res.max()))
    print("x_alex", x_alex.shape, "min/max", float(x_alex.min()), float(x_alex.max()))
    print("x_goog", x_goog.shape, "min/max", float(x_goog.min()), float(x_goog.max()))

    # sequential predictions
    print("\nPredicting base models (sequentially)...")
    p_vgg_raw  = safe_predict(vgg, x_vgg, "vgg")
    p_res_raw  = safe_predict(resnet, x_res, "resnet")
    p_alex_raw = safe_predict(alex, x_alex, "alex")
    p_goog_raw = safe_predict(goog, x_goog, "goog")

    # convert to vectors
    p_vgg  = to_vector(p_vgg_raw)
    p_res  = to_vector(p_res_raw)
    p_alex = to_vector(p_alex_raw)
    p_goog = to_vector(p_goog_raw)

    print("\nBase outputs (vector shapes + sample values):")
    print("VGG vector:", p_vgg.shape, np.round(p_vgg[:10],6))
    print("ResNet vector:", p_res.shape, np.round(p_res[:10],6))
    print("AlexNet vector:", p_alex.shape, np.round(p_alex[:10],6))
    print("GoogLeNet vector:", p_goog.shape, np.round(p_goog[:10],6))

    # build stacked vector (order MUST match meta training)
    stacked = np.concatenate([p_vgg, p_res, p_alex, p_goog])[None, :]
    print("\nStacked vector shape:", stacked.shape)
    print("Stacked first values:", np.round(stacked.flatten()[:60],6))

    # meta predict
    print("\nPredicting meta-model...")
    meta_raw = safe_predict(meta, stacked, "meta")
    meta_arr = np.array(meta_raw).flatten()
    print("Meta raw output shape:", meta_arr.shape, "values:", np.round(meta_arr[:10],6))
    meta_prob = float(meta_arr[0])
    label = int(meta_prob >= 0.5)
    print(f"\nFinal -> meta_prob: {meta_prob:.6f}, label: {label}")
    print("\nNOTE: If results seem reversed, your meta-model may output probability for the other class (flip interpretation).")

if __name__ == "__main__":
    main()
