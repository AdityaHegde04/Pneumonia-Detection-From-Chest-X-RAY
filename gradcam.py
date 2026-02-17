# gradcam.py
import os
import numpy as np
import tensorflow as tf
import cv2

# -------------------------
# Safe model loader
# -------------------------
def load_model_safe(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)
    return tf.keras.models.load_model(model_path, compile=False)

# -------------------------
# Find last conv layer (recursive)
# -------------------------
def _find_last_conv_in_layers(layers):
    for layer in reversed(layers):
        if isinstance(layer, tf.keras.Model):
            found = _find_last_conv_in_layers(layer.layers)
            if found is not None:
                return found
        cls = layer.__class__.__name__.lower()
        if cls.startswith("conv") or "conv" in cls:
            return layer
    return None

def find_last_conv_layer(model):
    layer = _find_last_conv_in_layers(model.layers)
    if layer is None:
        raise ValueError("Could not find a convolutional layer in model.")
    return layer

# -------------------------
# Preprocess image helper
# -------------------------
def preprocess_image_for_model(img_path, target_size=(224,224), to_rgb=True):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(img_path)
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB) if to_rgb else img_bgr
    img_resized = cv2.resize(img, (target_size[1], target_size[0]))
    x = img_resized.astype("float32") / 255.0
    return x, img_resized

# -------------------------
# Build connected grad model (handles nested Functional/Sequential)
# -------------------------
def _build_connected_grad_model(outer_model, conv_layer_obj):
    # Try simple direct mapping first
    try:
        outer_model.get_layer(conv_layer_obj.name)
        return tf.keras.models.Model([outer_model.inputs], [conv_layer_obj.output, outer_model.output])
    except Exception:
        pass

    # Find parent submodel that contains conv_layer_obj
    parent_model = None
    parent_index = None
    for idx, layer in enumerate(outer_model.layers):
        if isinstance(layer, tf.keras.Model):
            try:
                _ = layer.get_layer(conv_layer_obj.name)
                parent_model = layer
                parent_index = idx
                break
            except Exception:
                for inner in layer.layers:
                    if inner.name == conv_layer_obj.name:
                        parent_model = layer
                        parent_index = idx
                        break
                if parent_model:
                    break

    if parent_model is None:
        raise RuntimeError(f"Parent submodel for conv layer '{conv_layer_obj.name}' not found.")

    parent_input = parent_model.input
    parent_output = parent_model(parent_input)
    x = parent_output
    for layer in outer_model.layers[parent_index+1:]:
        x = layer(x)

    return tf.keras.models.Model([parent_input], [conv_layer_obj.output, x])

# -------------------------
# Standard Grad-CAM (robust)
# -------------------------
def make_gradcam_overlay(
    img_path,
    model_path,
    last_conv_layer=None,
    out_path=None,
    target_index=None,
    preprocess_size=None,
    colormap=cv2.COLORMAP_JET,
    alpha=0.4
):
    model = load_model_safe(model_path)

    # get conv layer object
    if last_conv_layer:
        try:
            conv_layer_obj = model.get_layer(last_conv_layer)
        except Exception:
            conv_layer_obj = None
            for lyr in model.layers:
                if isinstance(lyr, tf.keras.Model):
                    try:
                        conv_layer_obj = lyr.get_layer(last_conv_layer)
                        break
                    except Exception:
                        pass
            if conv_layer_obj is None:
                raise ValueError(f"Specified conv layer '{last_conv_layer}' not found.")
    else:
        conv_layer_obj = find_last_conv_layer(model)

    # auto-detect preprocess size if not provided (prefer parent submodel input)
    if preprocess_size is None:
        try:
            parent = None
            for lyr in model.layers:
                if isinstance(lyr, tf.keras.Model):
                    try:
                        lyr.get_layer(conv_layer_obj.name)
                        parent = lyr
                        break
                    except Exception:
                        pass
            shape = parent.input_shape if parent is not None else model.input_shape
            preprocess_size = (int(shape[1]), int(shape[2]))
        except Exception:
            preprocess_size = (224,224)

    # preprocess image
    x, orig_rgb = preprocess_image_for_model(img_path, target_size=preprocess_size, to_rgb=True)
    x_in = np.expand_dims(x, axis=0).astype("float32")

    # build grad model (try simple then connected)
    try:
        grad_model = tf.keras.models.Model([model.inputs], [conv_layer_obj.output, model.output])
    except Exception:
        grad_model = _build_connected_grad_model(model, conv_layer_obj)

    # compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(tf.convert_to_tensor(x_in))
        try:
            tape.watch(conv_outputs)
        except Exception:
            pass
        if target_index is None:
            try:
                pred_dim = int(preds.shape[-1])
            except Exception:
                pred_dim = 1
            if pred_dim == 1:
                pred_index = 0
            else:
                pred_index = tf.argmax(preds[0])
        else:
            pred_index = tf.constant(target_index, dtype=tf.int64)
        loss = preds[:, pred_index]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        raise RuntimeError("Gradients are None → Grad-CAM not possible.")

    conv_out_np = conv_outputs[0].numpy()
    grads_np = grads[0].numpy()
    weights = np.mean(grads_np, axis=(0,1))
    cam = np.dot(conv_out_np, weights)
    cam = np.maximum(cam, 0)
    if cam.max() != 0:
        cam /= cam.max()

    cam_resized = cv2.resize(cam, (orig_rgb.shape[1], orig_rgb.shape[0]))
    cam_uint8 = np.uint8(255 * cam_resized)
    cam_color = cv2.applyColorMap(cam_uint8, colormap)

    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(orig_bgr, 1.0 - alpha, cam_color, alpha, 0)

    if out_path:
        cv2.imwrite(out_path, overlay)

    return overlay, cam_resized

# -------------------------
# Saliency fallback (gradient wrt input)
# -------------------------
def make_saliency_overlay(img_path, model_path, preprocess_size=(224,224), alpha=0.4):
    model = load_model_safe(model_path)
    x_raw, orig_rgb = preprocess_image_for_model(img_path, target_size=preprocess_size, to_rgb=True)
    x = np.expand_dims(x_raw, axis=0).astype("float32")
    t = tf.convert_to_tensor(x)

    with tf.GradientTape() as tape:
        tape.watch(t)
        preds = model(t)
        if int(preds.shape[-1]) == 1:
            loss = preds[:,0]
        else:
            loss = preds[:, tf.argmax(preds[0])]
    grads = tape.gradient(loss, t)
    if grads is None:
        raise RuntimeError("Saliency gradient is None.")

    sal = np.abs(grads.numpy())[0].mean(axis=-1)
    sal -= sal.min()
    if sal.max() != 0:
        sal /= sal.max()

    sal_resized = cv2.resize(sal, (orig_rgb.shape[1], orig_rgb.shape[0]))
    sal_uint8 = np.uint8(255 * sal_resized)
    sal_color = cv2.applyColorMap(sal_uint8, cv2.COLORMAP_JET)

    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(orig_bgr, 1.0 - alpha, sal_color, alpha, 0)
    return overlay, sal_resized
def make_smoothgrad_overlay(img_path, model_path, preprocess_size=(224,224), alpha=0.4, n_samples=16, noise_level=0.15):
    """
    SmoothGrad: average input gradients over noisy samples.
    n_samples: number of noisy samples to average (8-32 typical)
    noise_level: fraction of input dynamic range to use for gaussian noise (0.1-0.3)
    """
    model = load_model_safe(model_path)
    x_raw, orig_rgb = preprocess_image_for_model(img_path, target_size=preprocess_size, to_rgb=True)
    x0 = x_raw.astype("float32")
    H, W = x0.shape[:2]

    grads_accum = np.zeros((H, W), dtype=np.float32)
    for i in range(n_samples):
        noise = np.random.normal(loc=0.0, scale=noise_level, size=x0.shape).astype("float32")
        x_noisy = np.clip(x0 + noise, 0.0, 1.0)
        x_in = np.expand_dims(x_noisy, axis=0).astype("float32")
        t = tf.convert_to_tensor(x_in)
        with tf.GradientTape() as tape:
            tape.watch(t)
            preds = model(t)
            if int(preds.shape[-1]) == 1:
                loss = preds[:,0]
            else:
                loss = preds[:, tf.argmax(preds[0])]
        grads = tape.gradient(loss, t)
        if grads is None:
            # if this happens rarely, skip this sample
            continue
        gr = np.abs(grads.numpy())[0].mean(axis=-1)  # H,W
        grads_accum += gr

    if grads_accum.max() == 0:
        raise RuntimeError("SmoothGrad produced zero map (no gradients).")

    grads_mean = grads_accum / (n_samples if n_samples>0 else 1)
    grads_mean -= grads_mean.min()
    if grads_mean.max() != 0:
        grads_mean /= grads_mean.max()

    heat = cv2.resize(grads_mean, (orig_rgb.shape[1], orig_rgb.shape[0]))
    heat_uint8 = np.uint8(255 * heat)
    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(orig_bgr, 1.0 - alpha, heat_color, alpha, 0)
    return overlay, heat

# -------------------------
# True Grad-CAM using parent submodel input (for wrapped models like Sequential([vgg_base,...]))
# -------------------------
def make_true_gradcam_overlay(img_path,
                              model_path,
                              last_conv_layer=None,
                              out_path=None,
                              target_index=None,
                              preprocess_size=None,
                              colormap=cv2.COLORMAP_JET,
                              alpha=0.4):
    """
    TRUE Grad-CAM for models like:
    Sequential([ VGG16_base, Flatten(), Dense(), Dense() ])
    
    This function:
    - Loads the FULL model
    - Extracts ONLY the VGG16 conv base (first layer)
    - Computes Grad-CAM on the conv base
    - Uses full model prediction for label
    """
    # Load full model
    full_model = load_model_safe(model_path)

    # Extract VGG16 parent model (your first layer)
    parent_model = full_model.layers[0]     # <--- THIS IS VGG16 FUNCTIONAL
    parent_input = parent_model.input

    # Find conv layer inside parent
    if last_conv_layer:
        conv_layer = parent_model.get_layer(last_conv_layer)
    else:
        conv_layer = find_last_conv_layer(parent_model)

    # auto input size
    if preprocess_size is None:
        shape = parent_model.input_shape
        preprocess_size = (int(shape[1]), int(shape[2]))

    # preprocess
    x, orig_rgb = preprocess_image_for_model(img_path, target_size=preprocess_size)
    x_in = np.expand_dims(x, axis=0).astype("float32")

    # Get full model prediction (classification)
    preds_full = full_model.predict(x_in, verbose=0)
    if target_index is None:
        if preds_full.shape[-1] == 1:
            target_index = 0
        else:
            target_index = int(np.argmax(preds_full[0]))

    # Build Grad-CAM model: parent_input → conv → conv_output, pred_output
    conv_output = conv_layer.output
    grad_model = tf.keras.models.Model([parent_input],
                                       [conv_output, full_model(parent_input)])

    # Gradients
    with tf.GradientTape() as tape:
        conv_out_tensor, pred_tensor = grad_model(x_in)
        if pred_tensor.shape[-1] == 1:
            loss = pred_tensor[:, 0]
        else:
            loss = pred_tensor[:, target_index]

    grads = tape.gradient(loss, conv_out_tensor)
    if grads is None:
        raise RuntimeError("True Grad-CAM gradients are None.")

    # Grad-CAM computation
    conv_out = conv_out_tensor[0].numpy()
    grads_np = grads[0].numpy()
    weights = np.mean(grads_np, axis=(0,1))

    cam = np.dot(conv_out, weights)
    cam = np.maximum(cam, 0)
    cam /= cam.max() + 1e-9

    # Resize + overlay
    cam_resized = cv2.resize(cam, (orig_rgb.shape[1], orig_rgb.shape[0]))
    cam_uint8 = np.uint8(255 * cam_resized)
    cam_color = cv2.applyColorMap(cam_uint8, colormap)

    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(orig_bgr, 1 - alpha, cam_color, alpha, 0)

    if out_path:
        cv2.imwrite(out_path, overlay)

    return overlay, cam_resized