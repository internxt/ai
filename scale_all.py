#!/usr/bin/env python3
# Scale an image using super resolution
import sys, os
import tensorflow as tf
import nn_model
import nn_utils

scale_factor = 3
input_w = 1920
input_h = 1080

# Error: incomplete load_pngs function