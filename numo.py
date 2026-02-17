# Import required libraries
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

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class PneumoniaDetector:
    def __init__(self, img_height=150, img_width=150, batch_size=32):
        """
        Initialize the Pneumonia Detector

        Parameters:
        - img_height: Height of input images
        - img_width: Width of input images
        - batch_size: Batch size for training
        """
        self.img_height = img_height
        self.img_width = img_width
        self.batch_size = batch_size
        self.model = None
        self.history = None
        self.class_weights = None

    def prepare_data(self, data_dir):
        """
        Prepare and augment the dataset

        Parameters:
        - data_dir: Path to the dataset directory containing train, val, and test folders
        """
        # Data augmentation for training set
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )

        # Only rescaling for validation and test sets
        val_test_datagen = ImageDataGenerator(rescale=1./255)

        # Prepare training data
        self.train_generator = train_datagen.flow_from_directory(
            os.path.join(data_dir, 'train'),
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=True
        )

        # Prepare validation data
        self.val_generator = val_test_datagen.flow_from_directory(
            os.path.join(data_dir, 'val'),
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=False
        )

        # Prepare test data
        self.test_generator = val_test_datagen.flow_from_directory(
            os.path.join(data_dir, 'test'),
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=False
        )

        print(f"Classes: {self.train_generator.class_indices}")
        print(f"Number of training samples: {self.train_generator.samples}")
        print(f"Number of validation samples: {self.val_generator.samples}")
        print(f"Number of test samples: {self.test_generator.samples}")

    def build_model(self, architecture='custom'):
        """
        Build the CNN model

        Parameters:
        - architecture: 'custom' for custom CNN or 'transfer' for transfer learning
        """
        if architecture == 'custom':
            self.model = models.Sequential([
                # First Convolutional Block
                layers.Conv2D(32, (3, 3), activation='relu',
                            input_shape=(self.img_height, self.img_width, 3)),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),

                # Second Convolutional Block
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),

                # Third Convolutional Block
                layers.Conv2D(128, (3, 3), activation='relu'),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),

                # Fourth Convolutional Block
                layers.Conv2D(256, (3, 3), activation='relu',
                            name='last_conv_layer'),  # Named for Grad-CAM
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),

                # Fully Connected Layers
                layers.Flatten(),
                layers.Dense(512, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                layers.Dense(128, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                layers.Dense(1, activation='sigmoid')
            ])

        elif architecture == 'transfer':
            # Use pre-trained VGG16 model
            base_model = tf.keras.applications.VGG16(
                weights='imagenet',
                include_top=False,
                input_shape=(self.img_height, self.img_width, 3)
            )
            base_model.trainable = False

            self.model = models.Sequential([
                base_model,
                layers.GlobalAveragePooling2D(),
                layers.Dense(256, activation='relu'),
                layers.Dropout(0.5),
                layers.Dense(128, activation='relu'),
                layers.Dropout(0.5),
                layers.Dense(1, activation='sigmoid')
            ])

        # Compile the model
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )

        print(self.model.summary())

    def train(self, epochs=25):
        """
        Train the model

        Parameters:
        - epochs: Number of training epochs
        """
        # Define callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                'best_pneumonia_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=0.00001,
                verbose=1
            )
        ]

        # Train the model
        self.history = self.model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.val_generator,
            callbacks=callbacks,
            verbose=1
        )

    def plot_training_history(self):
        """
        Plot training and validation accuracy/loss
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Plot accuracy
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)

        # Plot loss
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.show()

    def evaluate(self):
        """
        Evaluate the model on test set
        """
        # Get predictions
        predictions = self.model.predict(self.test_generator)
        predicted_classes = (predictions > 0.5).astype(int).reshape(-1)
        true_classes = self.test_generator.classes

        # Calculate metrics
        print("\n=== Model Evaluation ===")
        test_loss, test_accuracy, test_auc = self.model.evaluate(self.test_generator)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test AUC: {test_auc:.4f}")
        print(f"Test Loss: {test_loss:.4f}")

        # Classification report
        print("\n=== Classification Report ===")
        class_names = ['NORMAL', 'PNEUMONIA']
        print(classification_report(true_classes, predicted_classes, target_names=class_names))

        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()

    def make_gradcam_heatmap(self, img_array, last_conv_layer_name='last_conv_layer'):
        """
        Generate Grad-CAM heatmap

        Parameters:
        - img_array: Preprocessed image array
        - last_conv_layer_name: Name of the last convolutional layer

        Returns:
        - heatmap: Grad-CAM heatmap
        """
        # Create a model that maps the input image to the activations of the last conv layer
        # and the output predictions
        grad_model = tf.keras.models.Model(
            [self.model.inputs],
            [self.model.get_layer(last_conv_layer_name).output, self.model.output]
        )

        # Compute the gradient of the top predicted class for our input image
        # with respect to the activations of the last conv layer
        with tf.GradientTape() as tape:
            last_conv_layer_output, preds = grad_model(img_array)
            class_channel = preds[:, 0]

        # This is the gradient of the output neuron with regard to the output feature map
        grads = tape.gradient(class_channel, last_conv_layer_output)

        # This is a vector where each entry is the mean intensity of the gradient
        # over a specific feature map channel
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Multiply each channel in the feature map array by the gradient importance
        last_conv_layer_output = last_conv_layer_output[0]
        heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Normalize the heatmap between 0 & 1 for visualization
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        return heatmap.numpy()

    def create_gradcam_overlay(self, img_path, heatmap, alpha=0.4):
        """
        Create an overlay of Grad-CAM heatmap on the original image

        Parameters:
        - img_path: Path to the original image
        - heatmap: Grad-CAM heatmap
        - alpha: Transparency factor for overlay

        Returns:
        - superimposed_img: Image with Grad-CAM overlay
        """
        # Load the original image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize heatmap to match the image size
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

        # Convert heatmap to RGB
        heatmap = np.uint8(255 * heatmap)

        # Apply colormap
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # Superimpose the heatmap on original image
        superimposed_img = heatmap * alpha + img
        superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

        return img, heatmap, superimposed_img

    def predict_with_gradcam(self, image_path, last_conv_layer_name='last_conv_layer'):
        """
        Predict pneumonia for a single X-ray image with Grad-CAM visualization

        Parameters:
        - image_path: Path to the X-ray image
        - last_conv_layer_name: Name of the last convolutional layer

        Returns:
        - prediction: 'PNEUMONIA' or 'NORMAL'
        - confidence: Confidence score
        """
        # Load and preprocess the image
        img = Image.open(image_path).convert('RGB')
        img = img.resize((self.img_height, self.img_width))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Make prediction
        prediction = self.model.predict(img_array, verbose=0)[0][0]

        # Determine class and confidence
        if prediction > 0.5:
            result = 'PNEUMONIA'
            confidence = prediction
        else:
            result = 'NORMAL'
            confidence = 1 - prediction

        # Generate Grad-CAM heatmap
        heatmap = self.make_gradcam_heatmap(img_array, last_conv_layer_name)

        # Create overlay
        original_img, heatmap_img, superimposed_img = self.create_gradcam_overlay(
            image_path, heatmap, alpha=0.4
        )

        # Visualize results
        fig = plt.figure(figsize=(16, 5))

        # Original image
        plt.subplot(1, 4, 1)
        plt.imshow(original_img, cmap='gray')
        plt.title('Original X-Ray')
        plt.axis('off')

        # Heatmap
        plt.subplot(1, 4, 2)
        plt.imshow(heatmap_img)
        plt.title('Grad-CAM Heatmap')
        plt.axis('off')

        # Overlay
        plt.subplot(1, 4, 3)
        plt.imshow(superimposed_img)
        plt.title(f'Grad-CAM Overlay\n{result} ({confidence:.2%})')
        plt.axis('off')

        # Prediction probabilities
        plt.subplot(1, 4, 4)
        plt.bar(['NORMAL', 'PNEUMONIA'], [1-prediction, prediction], 
                color=['green', 'red'])
        plt.ylabel('Probability')
        plt.title('Prediction Probabilities')
        plt.ylim([0, 1])
        plt.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.show()

        return result, confidence, superimposed_img

    def predict_single_image(self, image_path):
        """
        Predict pneumonia for a single X-ray image (without Grad-CAM)

        Parameters:
        - image_path: Path to the X-ray image

        Returns:
        - prediction: 'PNEUMONIA' or 'NORMAL'
        - confidence: Confidence score
        """
        # Load and preprocess the image
        img = Image.open(image_path).convert('RGB')
        img = img.resize((self.img_height, self.img_width))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Make prediction
        prediction = self.model.predict(img_array, verbose=0)[0][0]

        # Determine class and confidence
        if prediction > 0.5:
            result = 'PNEUMONIA'
            confidence = prediction
        else:
            result = 'NORMAL'
            confidence = 1 - prediction

        # Display the image with prediction
        plt.figure(figsize=(10, 6))

        plt.subplot(1, 2, 1)
        plt.imshow(Image.open(image_path), cmap='gray')
        plt.title(f'X-Ray Image\nPrediction: {result}\nConfidence: {confidence:.2%}')
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.bar(['NORMAL', 'PNEUMONIA'], [1-prediction, prediction])
        plt.ylabel('Probability')
        plt.title('Prediction Probabilities')
        plt.ylim([0, 1])

        plt.tight_layout()
        plt.show()

        return result, confidence

    def save_model(self, filepath='pneumonia_detector_model.h5'):
        """
        Save the trained model
        """
        self.model.save(filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath='pneumonia_detector_model.h5'):
        """
        Load a pre-trained model
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

# Main execution
def main():
    """
    Main function to run the pneumonia detection pipeline
    """
    # Initialize the detector
    detector = PneumoniaDetector(img_height=224, img_width=224, batch_size=32)

    # Prepare the data
    data_directory = '/kaggle/input/chest-xray-pneumonia/chest_xray/chest_xray'
    detector.prepare_data(data_directory)

    # Build the model
    detector.build_model(architecture='custom')

    # Train the model
    detector.train(epochs=25)

    # Plot training history
    detector.plot_training_history()

    # Evaluate the model
    detector.evaluate()

    # Save the model
    detector.save_model()

# Example usage for prediction with Grad-CAM
def predict_with_visualization(image_path, model_path='pneumonia_detector_model.h5'):
    """
    Quick prediction function with Grad-CAM visualization
    """
    detector = PneumoniaDetector()
    detector.load_model(model_path)
    
    # Use Grad-CAM visualization
    result, confidence, gradcam_img = detector.predict_with_gradcam(
        image_path, 
        last_conv_layer_name='last_conv_layer'  # Change if using transfer learning
    )
    
    print(f"\nDiagnosis: {result}")
    print(f"Confidence: {confidence:.2%}")
    
    return result, confidence, gradcam_img

if __name__ == "__main__":
    # Run the main training pipeline
    main()

    # Or use for quick prediction with Grad-CAM:
    # predict_with_visualization('path/to/your/xray.jpg')