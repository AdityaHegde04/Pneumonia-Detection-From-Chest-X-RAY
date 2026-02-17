"""
Convert bias_aware_pneumonia_model.h5 to a compatible format
Run this script once to convert your trained model
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121
import json

def build_bias_aware_model(img_height=224, img_width=224, architecture='densenet'):
    """Rebuild the exact model architecture"""
    if architecture == 'densenet':
        base_model = DenseNet121(
            weights='imagenet',
            include_top=False,
            input_shape=(img_height, img_width, 3)
        )
        
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        
        inputs = layers.Input(shape=(img_height, img_width, 1))
        x = layers.Conv2D(3, (1, 1), padding='same')(inputs)
        x = base_model(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu', 
                       kernel_regularizer=tf.keras.regularizers.l2(0.002))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(128, activation='relu',
                       kernel_regularizer=tf.keras.regularizers.l2(0.002))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.35)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs)
        
    else:  # custom
        model = models.Sequential([
            layers.Input(shape=(img_height, img_width, 1)),
            
            layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                        kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                        kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            
            layers.Conv2D(64, (3, 3), activation='relu', padding='same',
                        kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same',
                        kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            
            layers.Conv2D(128, (3, 3), activation='relu', padding='same',
                        kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same',
                        kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.4),
            
            layers.Conv2D(256, (3, 3), activation='relu', padding='same',
                        kernel_regularizer=tf.keras.regularizers.l2(0.001),
                        name='last_conv_layer'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            
            layers.Dense(128, activation='relu',
                       kernel_regularizer=tf.keras.regularizers.l2(0.002)),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def convert_model(old_model_path, new_model_path, architecture='densenet'):
    """Convert old model to new compatible format"""
    print(f"Converting {old_model_path}...")
    print(f"Architecture: {architecture}")
    
    # Build new model with same architecture
    print("Building new model architecture...")
    new_model = build_bias_aware_model(architecture=architecture)
    
    # Try to load weights from old model
    print("Loading weights from old model...")
    try:
        # Load old model with compile=False to get weights
        import h5py
        
        # Try using load_weights directly (this often works even when load_model fails)
        new_model.load_weights(old_model_path)
        print("✓ Weights loaded successfully!")
        
    except Exception as e:
        print(f"✗ Failed to load weights: {e}")
        print("\nTrying alternative method...")
        
        try:
            # Alternative: manually copy weights layer by layer
            with h5py.File(old_model_path, 'r') as f:
                if 'model_weights' in f.keys():
                    weight_group = f['model_weights']
                else:
                    weight_group = f
                
                # Get layer names
                layer_names = [n.decode('utf8') for n in weight_group.attrs['layer_names']]
                
                for layer_name in layer_names:
                    layer = new_model.get_layer(layer_name)
                    weight_names = [n.decode('utf8') for n in weight_group[layer_name].attrs['weight_names']]
                    weights = [weight_group[layer_name][weight_name][:] for weight_name in weight_names]
                    layer.set_weights(weights)
                
                print("✓ Weights loaded using h5py!")
        
        except Exception as e2:
            print(f"✗ Alternative method also failed: {e2}")
            raise Exception("Could not load model weights. Please check if the model file is correct.")
    
    # Save in new format
    print(f"Saving converted model to {new_model_path}...")
    new_model.save(new_model_path, save_format='h5')
    
    # Copy metadata if it exists
    old_metadata_path = old_model_path.replace('.h5', '_metadata.json')
    new_metadata_path = new_model_path.replace('.h5', '_metadata.json')
    
    if os.path.exists(old_metadata_path):
        import shutil
        shutil.copy(old_metadata_path, new_metadata_path)
        print(f"✓ Metadata copied to {new_metadata_path}")
    
    print("\n" + "="*60)
    print("CONVERSION COMPLETE!")
    print("="*60)
    print(f"New model saved as: {new_model_path}")
    print("\nYou can now use this model in your Flask app.")
    print("Update the model name in your app or rename the file.")
    
    # Test the new model
    print("\nTesting converted model...")
    test_input = np.random.random((1, 224, 224, 1)).astype(np.float32)
    prediction = new_model.predict(test_input, verbose=0)
    print(f"✓ Test prediction successful! Output: {prediction[0][0]:.4f}")

if __name__ == "__main__":
    import sys
    
    # Configuration
    OLD_MODEL = "bias_aware_pneumonia_model.h5"
    NEW_MODEL = "bias_aware_pneumonia_model_converted.h5"
    
    # Try to detect which architecture was used
    print("="*60)
    print("BIAS-AWARE MODEL CONVERTER")
    print("="*60)
    
    # Check if old model exists
    if not os.path.exists(OLD_MODEL):
        print(f"Error: {OLD_MODEL} not found!")
        print("Please make sure the model file is in the current directory.")
        sys.exit(1)
    
    print(f"\nFound model: {OLD_MODEL}")
    print("\nWhich architecture did you use during training?")
    print("1. DenseNet121 (default/recommended)")
    print("2. Custom CNN")
    
    choice = input("\nEnter choice (1 or 2, default=1): ").strip()
    
    if choice == "2":
        architecture = "custom"
    else:
        architecture = "densenet"
    
    print()
    
    try:
        convert_model(OLD_MODEL, NEW_MODEL, architecture=architecture)
        
        print("\n" + "="*60)
        print("NEXT STEPS:")
        print("="*60)
        print("1. Rename the converted model:")
        print(f"   mv {NEW_MODEL} {OLD_MODEL}.backup")
        print(f"   mv {NEW_MODEL} {OLD_MODEL}")
        print("\n2. Or update your Flask app to use: " + NEW_MODEL)
        print("\n3. Restart your Flask application")
        
    except Exception as e:
        print(f"\n✗ Conversion failed: {e}")
        print("\nPlease check:")
        print("1. Is the model file corrupted?")
        print("2. Did you select the correct architecture?")
        print("3. Do you have the necessary dependencies installed?")
        sys.exit(1)