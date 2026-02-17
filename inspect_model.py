# inspect_model.py
import tensorflow as tf, sys, os
model_file = sys.argv[1] if len(sys.argv)>1 else "vgg16.h5"
model_path = os.path.abspath(model_file)
print("Loading", model_path)
m = tf.keras.models.load_model(model_path, compile=False)
print("Model summary for", model_file)
m.summary()
print("\nLayer list (index, name, class, output_shape):")
for i, layer in enumerate(m.layers):
    print(i, layer.name, layer.__class__.__name__, getattr(layer, "output_shape", None))
