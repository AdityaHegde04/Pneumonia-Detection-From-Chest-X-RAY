# test_true_gradcam.py
from gradcam import make_true_gradcam_overlay, load_model_safe
import os, traceback

IMG = r"archive/chest_xray/train/NORMAL/IM-0115-0001.jpeg"   # change to an image that exists
MODEL = r"vgg16.h5"   # ensure this file exists in project root

print("Exists image?", os.path.exists(IMG))
print("Exists model?", os.path.exists(MODEL))

try:
    overlay, cam = make_true_gradcam_overlay(IMG, MODEL, preprocess_size=None, alpha=0.45)
    out = "test_true_gradcam_out.png"
    import cv2
    cv2.imwrite(out, overlay)
    print("Wrote:", out)
    print("cam shape:", None if cam is None else cam.shape, "min/max:", None if cam is None else (float(cam.min()), float(cam.max())))
except Exception as e:
    print("Exception in make_true_gradcam_overlay:")
    traceback.print_exc()
