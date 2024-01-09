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

