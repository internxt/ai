# 3x super resolution model
import tensorflow as tf
import json

class NNScaler:
    def __init__(self, scale_factor):
        self.scale_factor = scale_factor


        self.layer_1_size = 5
        self.layer_1_depth = 16

        self.layer_2_size = 3
        self.layer_2_depth = 8

        self.reconstruct_size = 3


    def get_padding(self):
        return (self.layer_1_size // 2) + (self.layer_2_size // 2) + (self.reconstruct_size // 2)


    # input_tensor: RGB uint8 image
    # returns: RGB uint8 image
    def scaler_conv_net(self, input_image, scaled_image, reuse):
        with tf.variable_scope("scale_net", reuse=reuse):
            padding = self.get_padding()
            self.input_padded = tf.pad(input_image, [[0, 0], [padding, padding], [padding, padding], [0, 0]])

