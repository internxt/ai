# Utils for nn scaler

import tensorflow as tf
import os
import random

# Load a PNG and scale it to the given width/height
def load_png(filename, height, width):
    raw_png = tf.read_file(filename)
    decoded_png = tf.image.decode_png(raw_png, channels=3)
    scaled_png = tf.image.resize_images(decoded_png, [height, width], method=tf.image.ResizeMethod.BILINEAR, align_corners=True)
    return scaled_png
