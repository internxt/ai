#!/usr/bin/env python
# coding: utf-8

import os

import csv
import email

import numpy as np
import pandas as pd 

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import tensorflow as tf

from sklearn.model_selection import train_test_split

from transformers import BertTokenizer
from transformers import TFBertForSequenceClassification

dict_labels = {'spam': 0, 'ham':1}

max_length = 256 # 512
batch_size = 8 # 32

def convert_to_csv (path_datasets, output_csv):
    with open (output_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Email Contents','Category'])  # Write the header row
        # spam
        category = 'spam'
        for f in os.listdir(path_datasets + 'spam/'):
            with open(path_datasets + 'spam/' + f, 'r', encoding="ISO-8859-1") as email:
            # with open(path_datasets + 'spam/' + f, 'rb') as email:
                email_contents = email.read()
            writer.writerow([email_contents, category])
        # ham
        category = 'ham'
        for f in os.listdir(path_datasets + 'ham/'):
            with open(path_datasets + 'ham/' + f, 'r', encoding="ISO-8859-1") as email:
            # with open(path_datasets + 'ham/' + f, 'rb') as email:
                email_contents = email.read()
            writer.writerow([email_contents, category])

path_base = '/usr/app/'
path_datasets = path_base + 'datasets/'
path_output = path_base + 'tmp/'

convert_to_csv (path_base, path_datasets + 'spam.csv')

df = pd.read_csv (path_datasets + 'spam.csv')
df = df.sample(frac=1, random_state=18).reset_index(drop=True)

# Iterate over the rows of the input DataFrame
list_extract = []
for index, row in df.iterrows():
    raw_message = row['Email Contents']
    category = row['Category']
    lines = raw_message.split('\n')
    # Parse email contents and extract the body
    body = ''
    subject_found = False
    for line in lines:
        if line.startswith('Subject:'):
            subject = line[8:].replace('\t','')
            if subject!=subject:
                subject = ''
            subject_found = True
        if subject_found:
            if (':' not in line) & ('Original Message' not in line) & ('>;' not in line) & (not line.startswith('>')):
                body+= line.strip()

    # Append the extracted body and username to the output DataFrame
    list_extract.append({'Subject': subject, 'Email Body': body, 'Category': category})

dfc = pd.DataFrame (list_extract, columns=['Subject', 'Email Body', 'Category']) # extracted data
# discard empty messages
dfc = dfc[dfc['Email Body']!='']

# Save the output DataFrame to a new CSV file
# try:
dfc.to_csv(path_datasets + 'spam_clean.csv', index=False)
# except:
#     print ('clean csv already exists!')

try:
    del df
except:
    print ('df does not exist')

try:
    del dfc
except:
    print ('dfc does not exist')

dfc = pd.read_csv (path_datasets + 'spam_clean.csv')
dfc['Subject'] = dfc['Subject'].replace({np.nan:''})
dfc['Text'] = dfc['Subject'] + " " + dfc['Email Body']
dfc['Label'] = dfc['Category'].map(dict_labels)

train_texts, val_texts, train_labels, val_labels = train_test_split(
        dfc['Text'], dfc['Label'], test_size=0.2, random_state=18)
del dfc

# Tokenization
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
train_encodings = tokenizer(train_texts.tolist(), truncation=True,
                            padding=True, max_length=max_length)
val_encodings = tokenizer(val_texts.tolist(), truncation=True,
                          padding=True, max_length=max_length)
del train_texts, val_texts

# Convert encodings to TensorFlow datasets
train_dataset = tf.data.Dataset.from_tensor_slices((
    dict(train_encodings), train_labels
)).shuffle(len(train_labels)).batch(batch_size)

val_dataset = tf.data.Dataset.from_tensor_slices((
    dict(val_encodings), val_labels
)).batch(batch_size)

del train_encodings, train_labels, val_encodings, val_labels

print ('datasets generated...')

# BERT model
num_labels = len (dict_labels)
model = TFBertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=num_labels)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# training
model.fit(train_dataset, epochs=3, validation_data=val_dataset)

# 1488/1488 [==============================] - 22938s 15s/step - loss: 0.9581 - accuracy: 0.7059 - val_loss: 0.5063 - val_accuracy: 0.8380
# 1488/1488 [==============================] - 31832s 21s/step - loss: 0.3717 - accuracy: 0.8757 - val_loss: 0.4241 - val_accuracy: 0.8589
# 1488/1488 [==============================] - 36008s 24s/step - loss: 0.2254 - accuracy: 0.9222 - val_loss: 0.4356 - val_accuracy: 0.8582

# evaluation
results = model.evaluate(val_dataset)
print(f"Validation loss: {results[0]}, Validation accuracy: {results[1]}")

model.save_pretrained(path_output + 'spam_bert_256_8_3epochs')

model_r = TFBertForSequenceClassification.from_pretrained(
        path_output + 'spam_bert_256_8_3epochs', num_labels=num_labels)
model_r.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                metrics=['accuracy'])
results_r = model_r.evaluate(val_dataset)
print(f"Validation loss: {results_r[0]}, Validation accuracy: {results_r[1]}")

