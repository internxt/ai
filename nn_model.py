# 3x super resolution model
import tensorflow as tf
import json

class NNScaler:
    def __init__(self, scale_factor):
        self.scale_factor = scale_factor

