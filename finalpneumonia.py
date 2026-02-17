import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def reconstruct_model_for_gradcam(loaded_model, img_height=224, img_width=224):
    """
    Reconstruct the model as a functional model that works with Grad-CAM
    """
    print("Reconstructing model for Grad-CAM compatibility...")
    
    # Create input layer
    inputs = tf.keras.Input(shape=(img_height, img_width, 3))
    x = inputs
    
    # Get all layer configurations and weights
    layer_configs = []
    layer_weights = []
    
    for layer in loaded_model.layers:
        config = layer.get_config()
        weights = layer.get_weights()
        layer_configs.append((layer.__class__, config))
        layer_weights.append(weights)
    
    # Rebuild layers
    new_layers = []
    for (layer_class, config), weights in zip(layer_configs, layer_weights):
        # Create new layer
        new_layer = layer_class.from_config(config)
        new_layers.append(new_layer)
        
        # Apply layer to build it
        x = new_layer(x)
        
        # Set weights if available
        if weights:
            new_layer.set_weights(weights)
    
    # Create functional model
    new_model = tf.keras.Model(inputs=inputs, outputs=x)
    
    print("Model reconstructed successfully!")
    return new_model


def predict_with_gradcam(image_path, model_path=r"D:\Pneumonia\pneumonia_detector_model (1).h5", 
                         img_height=224, img_width=224):
    """
    Complete prediction with Grad-CAM visualization
    """
    
    print("Loading model...")
    loaded_model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully\n")
    
    # Reconstruct as functional model
    model = reconstruct_model_for_gradcam(loaded_model, img_height, img_width)
    
    # Load and preprocess image
    print(f"Processing image: {image_path}")
    img = Image.open(image_path).convert('RGB')
    img_display = np.array(img)
    img = img.resize((img_height, img_width))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
    
    # Make prediction
    prediction = model.predict(img_array, verbose=0)[0][0]
    
    if prediction > 0.5:
        result = 'PNEUMONIA'
        confidence = prediction
    else:
        result = 'NORMAL'
        confidence = 1 - prediction
    
    print(f"Prediction: {prediction:.4f}")
    print(f"Diagnosis: {result}")
    print(f"Confidence: {confidence:.2%}\n")
    
    # Find last convolutional layer
    print("Generating Grad-CAM visualization...")
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer
            print(f"Using layer: {layer.name}")
            break
    
    if last_conv_layer is None:
        print("No Conv2D layer found!")
        return result, confidence, None
    
    # Create grad model - now this will work!
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[last_conv_layer.output, model.output]
    )
    
    # Compute Grad-CAM
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]
    
    # Get gradients
    grads = tape.gradient(loss, conv_outputs)
    
    # Global average pooling
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weight the channels
    conv_outputs = conv_outputs[0].numpy()
    pooled_grads = pooled_grads.numpy()
    
    for i in range(pooled_grads.shape[0]):
        conv_outputs[:, :, i] *= pooled_grads[i]
    
    # Create heatmap
    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) != 0:
        heatmap = heatmap / np.max(heatmap)
    
    # Resize heatmap to original image size
    heatmap_resized = cv2.resize(heatmap, (img_display.shape[1], img_display.shape[0]))
    
    # Apply colormap
    heatmap_colored = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Create overlay
    superimposed = heatmap_colored * 0.4 + img_display
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
    
    # Visualize everything
    fig = plt.figure(figsize=(20, 5))
    
    # Original image
    plt.subplot(1, 5, 1)
    plt.imshow(img_display, cmap='gray')
    plt.title('Original X-Ray', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    # Resized image
    plt.subplot(1, 5, 2)
    plt.imshow(img)
    plt.title(f'Model Input\n({img_height}x{img_width})', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    # Heatmap
    plt.subplot(1, 5, 3)
    plt.imshow(heatmap_resized, cmap='jet')
    plt.title('Grad-CAM Heatmap', fontsize=14, fontweight='bold')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')
    
    # Overlay
    plt.subplot(1, 5, 4)
    plt.imshow(superimposed)
    plt.title(f'Grad-CAM Overlay\n{result}', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    # Probabilities
    plt.subplot(1, 5, 5)
    colors = ['#27ae60' if result == 'NORMAL' else '#95a5a6',
              '#e74c3c' if result == 'PNEUMONIA' else '#95a5a6']
    bars = plt.bar(['NORMAL', 'PNEUMONIA'], [1-prediction, prediction],
                   color=colors, alpha=0.85, edgecolor='black', linewidth=2.5)
    
    # Add percentage labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.03,
                f'{height:.1%}',
                ha='center', va='bottom', fontsize=13, fontweight='bold')
    
    plt.ylabel('Probability', fontsize=13, fontweight='bold')
    plt.title(f'Diagnosis\nConfidence: {confidence:.1%}', 
              fontsize=14, fontweight='bold')
    plt.ylim([0, 1.2])
    plt.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*70)
    print(f"  FINAL DIAGNOSIS: {result}")
    print(f"  CONFIDENCE: {confidence:.2%}")
    print("="*70)
    
    return result, confidence, superimposed


def batch_predict(image_paths, model_path=r"D:\Pneumonia\pneumonia_detector_model (1).h5"):
    """Predict multiple images"""
    results = []
    
    for i, img_path in enumerate(image_paths):
        print(f"\n{'='*70}")
        print(f"Image {i+1}/{len(image_paths)}")
        print(f"{'='*70}\n")
        
        result, confidence, _ = predict_with_gradcam(img_path, model_path)
        results.append({
            'image': img_path,
            'diagnosis': result,
            'confidence': confidence
        })
        
        print(f"\nCompleted {i+1}/{len(image_paths)}")
    
    # Summary
    print("\n" + "="*70)
    print("BATCH PREDICTION SUMMARY")
    print("="*70)
    for i, res in enumerate(results):
        print(f"{i+1}. {res['diagnosis']} - {res['confidence']:.1%} confidence")
    print("="*70)
    
    return results


# ============================================
# USAGE
# ============================================

# Update these paths to match your files:
MODEL_PATH = r"D:\Pneumonia\pneumonia_detector_model (1).h5"
IMAGE_PATH = r"D:\New folder\Normal\CHEST 1.jpg"

result, confidence, gradcam_img = predict_with_gradcam(IMAGE_PATH, MODEL_PATH)


# For multiple images:
# image_list = [
#     '/content/CHEST 1.jpg',
#     '/content/CHEST 2.jpg',
#     '/content/CHEST 3.jpg'
# ]
# results = batch_predict(image_list, MODEL_PATH)