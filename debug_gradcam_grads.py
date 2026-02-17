# debug_gradcam_grads.py  (fixed: uses persistent tape)
import os, traceback
import numpy as np
import tensorflow as tf
import cv2

from gradcam import load_model_safe, find_last_conv_layer, _build_connected_grad_model, preprocess_image_for_model

MODEL = "vgg16.h5"
IMG = r"archive/chest_xray/train/NORMAL/IM-0115-0001.jpeg"
PREPROCESS_SIZE = (256,256)  # VGG uses 256 per your earlier discovery

model = load_model_safe(MODEL)
print("Loaded", MODEL)
conv_layer = None
try:
    conv_layer = find_last_conv_layer(model)
    print("Found conv layer:", conv_layer.name, getattr(conv_layer, "output_shape", None))
except Exception as e:
    print("Could not find conv layer:", e)
    raise

# Build grad_model (try simple, else connected)
try:
    grad_model = tf.keras.models.Model([model.inputs], [conv_layer.output, model.output])
    print("Built simple grad_model")
except Exception:
    grad_model = _build_connected_grad_model(model, conv_layer)
    print("Built connected grad_model (nested parent case)")

# prepare input
x_raw, _ = preprocess_image_for_model(IMG, target_size=PREPROCESS_SIZE, to_rgb=True)
x = np.expand_dims(x_raw, axis=0).astype("float32")

t = tf.convert_to_tensor(x)

# Use persistent tape so we can compute multiple gradients
try:
    with tf.GradientTape(persistent=True) as tape:
        conv_outputs, preds = grad_model(t)
        # explicit watch (safe)
        try:
            tape.watch(conv_outputs)
        except Exception:
            pass
        if int(preds.shape[-1]) == 1:
            loss = preds[:,0]
        else:
            loss = preds[:, tf.argmax(preds[0])]

    # gradients wrt conv feature maps
    grads_conv = tape.gradient(loss, conv_outputs)
    # gradients wrt trainable variables of grad_model
    grads_vars = tape.gradient(loss, grad_model.trainable_variables)
    # delete tape to free resources
    del tape

    print("preds shape:", preds.shape, "preds[:5]:", preds.numpy().flatten().tolist()[:5])
    print("conv_outputs shape:", conv_outputs.shape)
    if grads_conv is None:
        print("grads_conv is None")
    else:
        g = grads_conv.numpy()
        print("grads_conv shape:", g.shape, "min/max/mean:", float(g.min()), float(g.max()), float(g.mean()))

    # summarize grads_vars
    none_count = 0
    total = 0
    for i, gv in enumerate(grads_vars):
        total += 1
        if gv is None:
            none_count += 1
            print(f"grad var {i}: None")
        else:
            arr = gv.numpy()
            print(f"grad var {i}: shape {arr.shape}, min/max/mean {arr.min():.6g}/{arr.max():.6g}/{float(arr.mean()):.6g}")
    print("Grad vars: None count:", none_count, "of", total)

except Exception:
    traceback.print_exc()
