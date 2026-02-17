"""
train_base_models.py
Compatible with your folder:
D:\Pneumonia\archive\chest_xray\train
D:\Pneumonia\archive\chest_xray\val
D:\Pneumonia\archive\chest_xray\test
"""

import os
import argparse
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import VGG16, ResNet50
from tensorflow.keras.preprocessing import image_dataset_from_directory

# ------------ CORRECT PATHS FOR YOUR PC ------------
BASE_DIR = r"D:\Pneumonia"

TRAIN_DIR = os.path.join(BASE_DIR, "archive", "chest_xray", "train")
VAL_DIR   = os.path.join(BASE_DIR, "archive", "chest_xray", "val")
TEST_DIR  = os.path.join(BASE_DIR, "archive", "chest_xray", "test")

# Optional real-world images:
REAL_DIR  = os.path.join(BASE_DIR, "real_world_train")

OUT_DIR   = os.path.join(BASE_DIR, "models")
os.makedirs(OUT_DIR, exist_ok=True)

# ------------ MODEL INPUT SIZES ------------
INPUT_SIZES = {
    "vgg16": (256,256),
    "resnet": (128,128)
}

# ------------ AUGMENTATIONS ------------
def build_augment():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.08),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomContrast(0.2),
    ])

# ------------ LOAD DATA ------------
def load_dataset(img_size, batch_size=16):
    train_ds = image_dataset_from_directory(
        TRAIN_DIR,
        label_mode="binary",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True
    )
    val_ds = image_dataset_from_directory(
        VAL_DIR,
        label_mode="binary",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False
    )

    # Normalize
    train_ds = train_ds.map(lambda x, y: (tf.cast(x, tf.float32)/255.0, y))
    val_ds = val_ds.map(lambda x, y: (tf.cast(x, tf.float32)/255.0, y))

    return train_ds.prefetch(2), val_ds.prefetch(2)

# ------------ BUILD MODELS ------------
def build_vgg16_gap(input_shape):
    base = VGG16(include_top=False, weights="imagenet", input_shape=input_shape)
    base.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    return models.Model(base.input, out)

def build_resnet_gap(input_shape):
    base = ResNet50(include_top=False, weights="imagenet", input_shape=input_shape)
    base.trainable = False

    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    return models.Model(base.input, out)

# ------------ TRAINING ROUTINE ------------
def train(model_name, batch=16, head_epochs=5, finetune_epochs=5):
    img_size = INPUT_SIZES[model_name]
    input_shape = (img_size[0], img_size[1], 3)

    train_ds, val_ds = load_dataset(img_size, batch)

    print(f"\n[INFO] Training {model_name.upper()} with GAP...")

    if model_name == "vgg16":
        model = build_vgg16_gap(input_shape)
        out_name = "vgg16_gap"
    else:
        model = build_resnet_gap(input_shape)
        out_name = "resnet50_gap"

    model.compile(
        optimizer=optimizers.Adam(1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC()]
    )

    # ------------------ Phase A ------------------
    print("\n[PHASE A] Training top layers...")
    model.fit(
        train_ds, validation_data=val_ds,
        epochs=head_epochs
    )

    # ------------------ Phase B ------------------
    print("\n[PHASE B] Fine-tuning last blocks...")
    for layer in model.layers[-30:]:
        layer.trainable = True

    model.compile(
        optimizer=optimizers.Adam(1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC()]
    )

    model.fit(
        train_ds, validation_data=val_ds,
        epochs=finetune_epochs
    )

    # Save final model
    save_path = os.path.join(OUT_DIR, out_name + "_final.h5")
    model.save(save_path)
    print(f"\n[SAVED] Model saved to: {save_path}\n")


# ------------ MAIN ------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["vgg16","resnet"], default="vgg16")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--head_epochs", type=int, default=5)
    parser.add_argument("--finetune_epochs", type=int, default=5)
    args = parser.parse_args()

    train(args.model, args.batch, args.head_epochs, args.finetune_epochs)
