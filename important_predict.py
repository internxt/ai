#!/usr/bin/env python
# coding: utf-8

import os
import sys
import time

import numpy as np
import pandas as pd 

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import tensorflow as tf

from sklearn.model_selection import train_test_split

from transformers import BertTokenizer
from transformers import TFBertForSequenceClassification
from transformers import logging as hf_logging
hf_logging.set_verbosity_error()

import argostranslate.package
import argostranslate.translate
from langdetect import detect
from langdetect import DetectorFactory

DetectorFactory.seed = 18

dict_labels = {'non-important': 0, 'important':1}

from_codes = ['sq', 'ar', 'az', 'bn', 'bg', 'ca', 'zt', 'zh', 'cs', 'da', 'nl',
              'eo', 'et', 'fi', 'fr', 'de', 'el', 'he', 'hi', 'hu', 'id', 'ga',
              'it', 'ja', 'ko', 'lv', 'lt', 'ms', 'nb', 'fa', 'pl', 'pt', 'ro',
              'ru', 'sk', 'sl', 'es', 'sv', 'tl', 'th', 'tr', 'uk', 'ur']

to_code = 'en'

max_length = 256 # 512
batch_size = 8 # 32

path_base = '/usr/app/' # for dockerfile compatibility
path_output = path_base + 'tmp/'
#path_base = './' # for local development
#path_output = path_base

path_datasets = path_base + 'datasets/'

custom_subject = sys.argv[1]
custom_body = sys.argv[2]

custom_text = custom_subject + " " + custom_body

# detect language (if needed) and translate to "en"
try:
    from_code = detect(custom_text)
    print ('language inferred: "' + from_code + '"')
except:
    from_code = 'en'
    print ('language could not be inferred')


if from_code!=to_code:
    if from_code in from_codes: # translation available (download if not already present locally)
        # Download and install Argos Translate package
        argostranslate.package.update_package_index()
        available_packages = argostranslate.package.get_available_packages()
        package_to_install = next(filter(
            lambda x: x.from_code == from_code and x.to_code == to_code, available_packages))
        argostranslate.package.install_from_path(package_to_install.download())
        print ('translating text from "' + from_code + '" to "' + to_code + '"...')
        custom_text = argostranslate.translate.translate(custom_text, from_code, to_code) # translate
    else:
        print ('translation not available, trying classification with original language')

# Tokenization
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
custom_val_encoding = tokenizer([custom_text], truncation=True, padding=True, max_length=max_length)

# Model
num_labels = len (dict_labels)
model_r = TFBertForSequenceClassification.from_pretrained(
        path_output + 'bert_important_256_8_3epochs', num_labels=num_labels)

model_r.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy'])

custom_val_dataset = tf.data.Dataset.from_tensor_slices((dict(custom_val_encoding))).batch(1)

start = time.time()
pred_raw = model_r.predict(custom_val_dataset, verbose=0)
pred = np.argmax(pred_raw['logits'])
print ('1st inference ->', [k.upper() for k, v in dict_labels.items() if v==pred][0],
       '(time of inference: {:.4f} s)'.format(time.time()-start))

start = time.time()
pred_raw = model_r.predict(custom_val_dataset, verbose=0)
pred = np.argmax(pred_raw['logits'])
print ('2nd inference ->', [k.upper() for k, v in dict_labels.items() if v==pred][0],
       '(time of inference: {:7.4f} s)'.format(time.time()-start))

