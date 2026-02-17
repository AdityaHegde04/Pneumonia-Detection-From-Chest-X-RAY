# rebuild_and_finetune_gap.py
import os
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
import numpy as np

# --- CONFIG ---
OLD_MODEL = "vgg16.h5"                # your existing model (Sequential([vgg_base,...]))
NEW_MODEL = "vgg16_gap.h5"            # save new model here (won't overwrite old)
IMG_SIZE = (256,256)                  # must match your base input size
BATCH_SIZE = 16
EPOCHS_HEAD = 5
EPOCHS_FINETUNE = 5
LEARNING_RATE_HEAD = 1e-3
LEARNING_RATE_FINETUNE = 1e-4
TRAIN_DIR = r"archive/chest_xray/train"    # adjust paths
VAL_DIR   = r"archive/chest_xray/val"
# --------------

assert os.path.exists(OLD_MODEL), f"{OLD_MODEL} not found"

print("Loading old model (to extract base)...")
old = tf.keras.models.load_model(OLD_MODEL, compile=False)
print("Old model loaded. Top-level layers:", [l.name for l in old.layers])

# assume base is first layer
base = old.layers[0]
print("Detected base model:", base.name, "input shape:", base.input_shape, "output shape:", base.output_shape)

# Build new model
inp = base.input  # reuse same Input tensor
x = base.output
x = layers.GlobalAveragePooling2D(name="gap")(x)
x = layers.Dense(128, activation="relu", name="dense_gap")(x)
out = layers.Dense(1, activation="sigmoid", name="pred")(x)
new_model = tf.keras.Model(inputs=inp, outputs=out, name="vgg16_with_gap")

# Copy weights for the conv base (base is already the same object so weights are shared)
# Note: because we used base from old model (same object), weights are already present.
# If base were a clone you'd need base.set_weights(old_base.get_weights())

print("New model summary:")
new_model.summary()

# Prepare data generators (simple ImageDataGenerator — replace with tf.data if preferred)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=12,
    width_shift_range=0.05,
    height_shift_range=0.05,
    shear_range=0.02,
    zoom_range=0.05,
    horizontal_flip=False,
    fill_mode="nearest"
).flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

val_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

# 1) Train head only (freeze base)
for layer in base.layers:
    layer.trainable = False

new_model.compile(
    optimizer=optimizers.Adam(learning_rate=LEARNING_RATE_HEAD),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
)

cb = [
    callbacks.ModelCheckpoint(NEW_MODEL, save_best_only=True, monitor="val_loss"),
    callbacks.EarlyStopping(patience=4, monitor="val_loss", restore_best_weights=True)
]

print("Training classifier head...")
new_model.fit(
    train_gen,
    epochs=EPOCHS_HEAD,
    validation_data=val_gen,
    callbacks=cb
)

# 2) Optional: unfreeze last conv block and fine-tune
# You can leave this out if you don't want to risk changing base weights much.
print("Unfreezing last conv block for fine-tuning...")
# example: unfreeze layers whose name contains 'block5' (adjust if needed)
for layer in base.layers:
    if "block5" in layer.name or "block4" in layer.name:
        layer.trainable = True
    else:
        layer.trainable = False

new_model.compile(
    optimizer=optimizers.Adam(learning_rate=LEARNING_RATE_FINETUNE),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
)

cb2 = [
    callbacks.ModelCheckpoint(NEW_MODEL.replace(".h5", "_finetuned.h5"), save_best_only=True, monitor="val_loss"),
    callbacks.EarlyStopping(patience=5, monitor="val_loss", restore_best_weights=True)
]

new_model.fit(
    train_gen,
    epochs=EPOCHS_FINETUNE,
    validation_data=val_gen,
    callbacks=cb2
)

# Save final model (if not already saved)
print("Saving final model to", NEW_MODEL)
new_model.save(NEW_MODEL, include_optimizer=False)
print("Done.")
