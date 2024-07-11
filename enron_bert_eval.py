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

## inference for a different language (es)...

import argostranslate.package
import argostranslate.translate
from langdetect import detect
from langdetect import DetectorFactory
DetectorFactory.seed = 18

# [print ("'" + p.from_code + "'", end = ', ') for p in argostranslate.package.get_available_packages() if p.to_code=='en'];
# available "from languages" when to_code=='en' (argotranslate==1.9.6)
from_codes = ['sq', 'ar', 'az', 'bn', 'bg', 'ca', 'zt', 'zh', 'cs', 'da', 'nl',
              'eo', 'et', 'fi', 'fr', 'de', 'el', 'he', 'hi', 'hu', 'id', 'ga',
              'it', 'ja', 'ko', 'lv', 'lt', 'ms', 'nb', 'fa', 'pl', 'pt', 'ro',
              'ru', 'sk', 'sl', 'es', 'sv', 'tl', 'th', 'tr', 'uk', 'ur']

# custom text
custom_subject = " Currículum de Zach Streight"
custom_body = '''
¿Quieres que me encargue de enrutar esto? Gracias SheriPM ---------------------------Hola,
Gracias de antemano por tomarse el tiempo de revisar el currículum de Zach en busca de posibles oportunidades en Enron. 
Agradezco su oferta de identificar si hay áreas dentro de Enron que podrían utilizar su conocimiento técnico, 
habilidades de implementación de proyectos y negocios. Zach ha trabajado los últimos 4 años como consultor técnico. 
en nuestra práctica de CustomerRelationship Management de Deloitte Consulting.? Su experiencia demuestra 
una amplia gama de experiencia técnica y comercial trabajando para clientes como el estado de California, 
Puget Sound Energy y KaiserPermanente.? Zach también jugó un papel integral en el proyecto de comercio electrónico 
internacional con sede en Suiza. Zach está interesado en encontrar un puesto que le permita aprovechar sus 
habilidades técnicas en un rol comercial para una empresa. Su información de contacto aparece en su currículum si 
siente que sus habilidades podrían satisfacer las necesidades de una división dentro de Enron. Gracias nuevamente por su tiempo.
Andrea Crump# 404-631-2062 - trabajo# 713-859-7850 - celular# 916-772-1624 - casa<<Zach Streight.pdf>>- Zach Streight.pdf
'''
custom_text = custom_subject + " " + custom_body

to_code = 'en'
# detect language
try:
    from_code = detect(custom_text)
except:
    from_code = 'en'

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
custom_label = 10

custom_val_encoding = tokenizer([custom_text], truncation=True, padding=True, max_length=max_length)
custom_val_dataset = tf.data.Dataset.from_tensor_slices((
    dict(custom_val_encoding), [custom_label]
)).batch(1)
start = time.time()
model_r.evaluate(custom_val_dataset)
print (time.time()-start)

