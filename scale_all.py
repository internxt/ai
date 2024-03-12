#!/usr/bin/env python3
# Scale an image using super resolution
import sys, os
import tensorflow as tf
import nn_model
import nn_utils

scale_factor = 3
input_w = 1920
input_h = 1080

def load_pngs(height, width, scale_factor, scaled_name, low_res_name, output_name):
    scaled_img = nn_utils.load_png(scaled_name, height, width)
    low_res_img = nn_utils.load_png(low_res_name, height // scale_factor, width // scale_factor)

    return scaled_img, low_res_img, output_name
