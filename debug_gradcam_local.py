# debug_gradcam_local.py
import os, traceback
from gradcam import make_gradcam_overlay
# adjust these paths to match one example you used in the UI
IMG = r"D:\Pneumonia\archive\chest_xray\train\NORMAL\IM-0115-0001.jpeg"   # change to the image you uploaded
MODEL = r"vgg16.h5"                                   # change to the model you selected in frontend
BASE_DIR = os.path.abspath(os.getcwd())
img_path = os.path.join(BASE_DIR, IMG)
model_path = os.path.join(BASE_DIR, MODEL)

print("IMG:", img_path)
print("MODEL:", model_path)
try:
    overlay, heat = make_gradcam_overlay(img_path, model_path, last_conv_layer=None, preprocess_size=(256,256))
    out = os.path.join(BASE_DIR, "debug_gradcam_out.png")
    import cv2
    cv2.imwrite(out, overlay)
    print("Saved overlay to", out)
except Exception as e:
    print("Grad-CAM raised an exception:")
    traceback.print_exc()
