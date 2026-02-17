import tensorflow as tf
tf.debugging.set_log_device_placement(True)
a = tf.constant([[1.0, 2.0],[3.0, 4.0]])
b = tf.constant([[1.0, 1.0],[0.0, 1.0]])
c = tf.matmul(a, b)
print("Result:\n", c.numpy())
print("GPU devices:", tf.config.list_physical_devices('GPU'))
