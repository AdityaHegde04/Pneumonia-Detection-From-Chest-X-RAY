# gradcam_debug.py
import numpy as np, cv2, os
from tensorflow.keras.models import Model
import tensorflow as tf
from predict_pneumonia_fixed import _build_stacked_vector_for_image, _preprocess_image_for_model, _members

def find_strongest_model_idx(img_path):
    # uses internal helper to get per-model outputs (non-verbose)
    stacked, per_model_outputs, preprocess_stats = _build_stacked_vector_for_image(img_path, verbose=False)
    # get scalar pneumonia scores per model: if output is multiclass take last col, else squeeze
    scores = []
    for out in per_model_outputs:
        arr = np.asarray(out)
        if arr.ndim == 3:  # e.g. shape (1,1,2) -> handle
            arr = arr.reshape(arr.shape[0], -1)
        arr = arr.reshape(arr.shape[0], -1)
        # if >1 dimension, take last element as Pneumonia prob (common in your outputs)
        val = float(arr[0, -1]) if arr.size > 1 else float(arr[0,0])
        scores.append(val)
    idx = int(np.argmax(scores))
    return idx, scores

def make_gradcam_for_model(img_path, model_idx, last_conv_name=None, out_path="gradcam.jpg"):
    model = _members[model_idx]
    x = _preprocess_image_for_model(img_path, model)  # shape (1,H,W,C)
    img = x[0]
    # find conv layer if not provided
    if last_conv_name is None:
        for layer in reversed(model.layers):
            if 'conv' in layer.name or 'block' in layer.name:
                last_conv_name = layer.name
                break
    if last_conv_name is None:
        raise RuntimeError("Could not find a conv layer in model to use for Grad-CAM.")

    grad_model = Model([model.inputs], [model.get_layer(last_conv_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(x)
        # pick last channel for pneumonia
        pred = predictions[:, -1] if predictions.shape[-1] > 1 else predictions[:, 0]
    grads = tape.gradient(pred, conv_outputs)
    guided_grads = grads[0]
    conv_outputs = conv_outputs[0]
    weights = tf.reduce_mean(guided_grads, axis=(0,1))
    cam = np.zeros(conv_outputs.shape[:2], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * conv_outputs[:, :, i]
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam.numpy(), (img.shape[1], img.shape[0]))
    img_rgb = (img * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap, 0.5, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), 0.5, 0)
    cv2.imwrite(out_path, overlay)
    return out_path

if __name__ == "__main__":
    IMG = r"D:\Pneumonia\your_wrong_image.jpg"   # change to the mispredicted image path
    idx, scores = find_strongest_model_idx(IMG)
    print("Strongest model index:", idx, "scores:", scores)
    path = make_gradcam_for_model(IMG, idx, out_path="gradcam_debug.jpg")
    print("Saved Grad-CAM to:", path)
