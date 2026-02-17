import tensorflow as tf

# List available physical devices
print("Available GPUs:", tf.config.list_physical_devices('GPU'))

# Check if TensorFlow is using GPU
print("Is GPU available?", tf.test.is_gpu_available())
print("GPU device name:", tf.test.gpu_device_name())