# probe_gradcam_layers.py
import os
# force CPU to avoid GPU memory problems during probing
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from gradcam import load_model_safe, make_true_gradcam_overlay, find_last_conv_layer
import traceback, numpy as np

MODEL = "vgg16.h5"
IMG = r"archive/chest_xray/train/NORMAL/IM-0115-0001.jpeg"

print("Model exists:", os.path.exists(MODEL))
print("Image exists:", os.path.exists(IMG))

m = load_model_safe(MODEL)
print("Top-level layers:")
for i,l in enumerate(m.layers):
    print(i, l.name, type(l).__name__, getattr(l, "output_shape", None))

# Candidate conv names (common VGG convs)
candidates = [
    "block5_conv3","block5_conv2","block5_conv1",
    "block4_conv3","block4_conv2","block4_conv1",
    "block3_conv3","block3_conv2","block3_conv1"
]

# Also append last conv discovered by recursive search
try:
    last = find_last_conv_layer(m.layers[0] if isinstance(m.layers[0], type(m)) else m)
    if last and last.name not in candidates:
        candidates.append(last.name)
except Exception:
    pass

print("Trying candidates:", candidates)

for name in candidates:
    try:
        print("\n--- Trying conv:", name)
        overlay, cam = make_true_gradcam_overlay(IMG, MODEL, last_conv_layer=name, preprocess_size=None, alpha=0.45)
        out = f"probe_gradcam_success_{name}.png"
        import cv2
        cv2.imwrite(out, overlay)
        print("SUCCESS: wrote", out, "cam shape", None if cam is None else cam.shape, "min/max", None if cam is None else (float(cam.min()), float(cam.max())))
        break
    except Exception as e:
        print("FAILED for", name, "->", repr(e))
        traceback.print_exc()
