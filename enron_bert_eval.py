#!/usr/bin/env python
# coding: utf-8

import os
import time

import numpy as np
import pandas as pd 

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import tensorflow as tf

from sklearn.model_selection import train_test_split

from transformers import BertTokenizer
from transformers import TFBertForSequenceClassification

dict_labels = {'personal': 0, 'attachments': 1, 'meetings': 2,
               'schedule_crawler': 3, 'logistics': 4, 'tw_commercial_group': 5,
               'california': 6, 'bill_williams_iii': 7, 'e_mail_bin': 8,
               'tufco': 9, 'resumes': 10, 'ces': 11, 'online_trading': 12}

max_length = 256 # 512
batch_size = 8 # 32

path_base = '/usr/app/'
path_datasets = path_base + 'datasets/'
path_output = path_base + 'tmp/'

dfc = pd.read_csv (path_datasets + 'enron_20150507_clean.csv')
dfc['Subject'] = dfc['Subject'].replace({np.nan:''})
dfc['Text'] = dfc['Subject'] + " " + dfc['Email Body']
dfc['Label'] = dfc['Category'].map(dict_labels)

_, val_texts, _, val_labels = train_test_split(
        dfc['Text'], dfc['Label'], test_size=0.2, random_state=18)
del dfc

# Tokenization
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
val_encodings = tokenizer(val_texts.tolist(), truncation=True,
                          padding=True, max_length=max_length)
del val_texts

# Convert encodings to TensorFlow datasets

val_dataset = tf.data.Dataset.from_tensor_slices((
    dict(val_encodings), val_labels
)).batch(batch_size)

# del val_encodings, val_labels

num_labels = len (dict_labels)
model_r = TFBertForSequenceClassification.from_pretrained(
        path_output + 'bert_256_8_3epochs', num_labels=num_labels)
model_r.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy'])
# results_r = model_r.evaluate(val_dataset)
# print(f"Validation loss: {results_r[0]}, Validation accuracy: {results_r[1]}")

# val_dataset
# val_dataset.take(1)

val_dataset = tf.data.Dataset.from_tensor_slices((
    dict(val_encodings), val_labels)).batch(1)

print ('1st inference')
start = time.time()
model_r.evaluate(val_dataset.shuffle(val_dataset.cardinality()).take(1))
print (time.time()-start)

print ('2nd inference')
start = time.time()
model_r.evaluate(val_dataset.shuffle(val_dataset.cardinality()).take(1))
print (time.time()-start)

print ('3rd inference')
start = time.time()
model_r.evaluate(val_dataset.shuffle(val_dataset.cardinality()).take(1))
print (time.time()-start)

# 0.7 - 0.9 s
