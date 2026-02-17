# saliency.py
import os, numpy as np, tensorflow as tf, cv2
from gradcam import load_model_safe, preprocess_image_for_model

MODEL = "vgg16.h5"
IMG = r"archive/chest_xray/train/NORMAL/IM-0115-0001.jpeg"
MODEL_INPUT = (256,256)

m = load_model_safe(MODEL)
print("Loaded", MODEL)
x_raw, orig_rgb = preprocess_image_for_model(IMG, target_size=MODEL_INPUT, to_rgb=True)
x = np.expand_dims(x_raw, axis=0).astype("float32")
t = tf.convert_to_tensor(x)

with tf.GradientTape() as tape:
    tape.watch(t)
    preds = m(t)
    if int(preds.shape[-1]) == 1:
        loss = preds[:,0]
    else:
        loss = preds[:, tf.argmax(preds[0])]
grads = tape.gradient(loss, t)
if grads is None:
    raise RuntimeError("Input-gradient is None")
gr = np.abs(grads.numpy())[0]  # H,W,3
gr = gr.mean(axis=-1)  # average channels -> H,W
# Normalize
gr -= gr.min()
if gr.max() != 0:
    gr /= gr.max()
heat = cv2.resize(gr, (orig_rgb.shape[1], orig_rgb.shape[0]))
heat_uint8 = np.uint8(255 * heat)
heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
overlay = cv2.addWeighted(orig_bgr, 0.6, heat_color, 0.4, 0)
cv2.imwrite("saliency_overlay.png", overlay)
print("Wrote saliency_overlay.png")
