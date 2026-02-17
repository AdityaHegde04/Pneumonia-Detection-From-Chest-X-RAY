# find_parent_and_build.py
import sys, os, traceback
import tensorflow as tf
import numpy as np
import cv2

def load_model(path):
    print("Loading model:", path)
    return tf.keras.models.load_model(path, compile=False)

def find_layer_in_model(model, layer_name):
    """Return layer object if found by name (top-level) else None."""
    try:
        return model.get_layer(layer_name)
    except Exception:
        return None

def find_parent_submodel(outer_model, conv_layer_name):
    """
    Search outer_model.layers for a submodel that contains a layer named conv_layer_name.
    Returns (parent_model, parent_index, parent_layer_obj) or (None, None, None).
    """
    for idx, layer in enumerate(outer_model.layers):
        # If the layer itself is a Model (Functional/Sequential), try to get_layer
        if isinstance(layer, tf.keras.Model):
            try:
                l = layer.get_layer(conv_layer_name)
                if l is not None:
                    return layer, idx, l
            except Exception:
                # fall through to recursive search if needed
                for inner in layer.layers:
                    if inner.name == conv_layer_name:
                        return layer, idx, inner
        # also try that the outer layer could be a wrapper whose inner layer has the name
        if layer.name == conv_layer_name:
            return outer_model, idx, layer
    return None, None, None

def build_connected_grad_model(outer_model, parent_model, conv_layer_obj, parent_index):
    """
    Build a grad model using parent_model.input as input and outputs [conv_output, full_model_output]
    """
    parent_input = parent_model.input
    parent_output = parent_model(parent_input)  # run parent on its input
    x = parent_output
    # apply layers after parent_index in outer_model
    for layer in outer_model.layers[parent_index+1:]:
        x = layer(x)
    full_output = x
    grad_model = tf.keras.models.Model([parent_input], [conv_layer_obj.output, full_output])
    return grad_model

def preprocess_image(img_path, size=(224,224)):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h,w = size
    img = cv2.resize(img, (w,h))
    return np.expand_dims(img.astype("float32")/255.0, axis=0)

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python find_parent_and_build.py <model.h5> <conv_layer_name> <image_path>")
        sys.exit(1)
    model_file = sys.argv[1]
    conv_name = sys.argv[2]
    img_path = sys.argv[3]

    model_path = os.path.abspath(model_file)
    if not os.path.exists(model_path):
        print("Model not found:", model_path); sys.exit(1)
    try:
        m = load_model(model_path)
        print("\nTop-level layers in outer model:")
        for i, L in enumerate(m.layers):
            print(i, L.name, type(L).__name__, getattr(L, "output_shape", None))
        # try direct layer
        layer = find_layer_in_model(m, conv_name)
        if layer:
            print("\nFound layer as top-level:", layer.name, type(layer).__name__, getattr(layer,"output_shape",None))
            parent_model = m
            parent_index = None
            conv_layer_obj = layer
        else:
            print("\nSearching for parent submodel containing:", conv_name)
            parent_model, parent_index, conv_layer_obj = find_parent_submodel(m, conv_name)
            if parent_model is None:
                print("Parent submodel NOT found for layer name", conv_name)
                sys.exit(1)
            print("Found parent submodel:", parent_model.name, "at outer index", parent_index)
            print("Parent submodel top-level layers (showing last 10):")
            for i, L in enumerate(parent_model.layers[-10:], start=max(0,len(parent_model.layers)-10)):
                print("  ", i, L.name, type(L).__name__, getattr(L,"output_shape",None))
            print("Found conv layer object:", conv_layer_obj.name, type(conv_layer_obj).__name__, getattr(conv_layer_obj,"output_shape",None))
        # build grad model
        if parent_index is None:
            # conv layer is top-level; simple build
            grad_model = tf.keras.models.Model([m.inputs], [conv_layer_obj.output, m.output])
            print("\nBuilt grad_model using outer model inputs.")
        else:
            grad_model = build_connected_grad_model(m, parent_model, conv_layer_obj, parent_index)
            print("\nBuilt connected grad_model using parent_model.input as input.")
        print("Grad model inputs:", grad_model.inputs)
        print("Grad model outputs:", grad_model.outputs)

        # small run to ensure tensors are connected
        x = preprocess_image(img_path, size=(256,256))
        out = grad_model(tf.convert_to_tensor(x))
        print("Grad model ran successfully; output shapes:", [o.shape for o in out])

        print("\nSUCCESS: Connected grad model built and ran.")
    except Exception:
        traceback.print_exc()
        sys.exit(1)
