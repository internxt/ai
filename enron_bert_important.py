#!/usr/bin/env python
# coding: utf-8

import os
import time

import numpy as np
import pandas as pd 

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import tensorflow as tf

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import train_test_split

from transformers import BertTokenizer
from transformers import TFBertForSequenceClassification

dict_labels = {'non-important': 0, 'important':1}

max_length = 256 # 512
batch_size = 8 # 32

def df_from_enron (root_folder):

    list_mails = []

    # loop over user folders
    for username in os.listdir(root_folder):
        user_folder = os.path.join(root_folder, username)
        if not os.path.isdir(user_folder):
            continue
        list_cats = []

        # loop over type folders
        for foldername in os.listdir(user_folder):
            folder_folder = os.path.join(user_folder, foldername)
            if not os.path.isdir(folder_folder):
                continue

            # loop over individual mails
            for mailname in os.listdir(folder_folder):
                mail_file = os.path.join(folder_folder, mailname)
                if os.path.isdir(mail_file):
                    continue

                # extract data of interest
                with open(mail_file, 'r', encoding='ISO-8859-1') as fmail:
                    email_contents = fmail.read()
                    lines = email_contents.split('\n')
                    # Parse email contents and extract the body
                    body = ''
                    for line in lines:
                        if line.startswith('Subject:'):
                            subject = line[8:].replace('\t','')
                            if subject!=subject:
                                subject = ''
                        if (':' not in line) & ('Original Message' not in line) & ('>;' not in line) & (not line.startswith('>')):
                            body+= line.strip()
                list_mails.append({'user': username, 'folder': foldername, 'subject': subject, 'body': body})

    df = pd.DataFrame.from_dict(list_mails)
    return df

# path_root = '/data/2024_i-mail/datasets/maildir/'
path_root = '/usr/app/maildir/'
# path_output = '/data/2024_i-mail/tmp/'
path_output = '/usr/app/tmp/'
df = df_from_enron(path_root)
df['subject'] = df['subject'].replace({np.nan:''})
df['text'] = df['subject'] + ' ' + df['body']
print ('df shape', df.shape)

# vectorise using all documents (only sparse)
stopwords = ENGLISH_STOP_WORDS
stopwords = stopwords.union(['ect', 'hou', 'com', 'recipient'])
vect = TfidfVectorizer(analyzer='word', stop_words=list(stopwords), max_df=0.5, min_df=2)
X = vect.fit_transform(df['text'])
features = vect.get_feature_names_out()

dfq = df.copy()

# queries = ["salary", "salaries", "wage", "expense", "expenses", "invest", "investment", "account", "accounts",
#            "verify", "verification", "money", "bank", "privacy", "security", "secure", "urgent", "ASAP"]
queries = ["account", "accounts", "money", "payment", "privacy", "secure", "security", "verification", "verify"]

lqueries = ['sim_' + query for query in queries]

vec_queries = vect.transform(queries)
lks = linear_kernel(X, vec_queries)

for j, lq in enumerate(lqueries):
    dfq[lq] = lks[:,j]

dfq['label'] = (dfq[lqueries].sum(axis=1)>0).astype(int)
dfq.drop(columns=lqueries,inplace=True)

dfq['category'] = dfq['label'].apply(lambda x: 'important' if x==1 else 'non-important')

dfq_0 = dfq[dfq['label']==0]
dfq_1 = dfq[dfq['label']==1]

n_max = min(7000,len(dfq_1))

dfq = pd.concat([dfq_0.sample(n_max, random_state=18), dfq_1.sample(n_max, random_state=18)], axis=0)
dfq = dfq.sample(len(dfq),random_state=18)

del df, vect, X, vec_queries, features, dfq_0, dfq_1

# dfq['label'].value_counts(dropna=False)

train_texts, val_texts, train_labels, val_labels = train_test_split(dfq['text'], dfq['label'], test_size=0.2, random_state=18)
del dfq
print ('train_texts shape', train_texts.shape)

# Tokenization
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
train_encodings = tokenizer(train_texts.tolist(), truncation=True, padding=True, max_length=max_length)
val_encodings = tokenizer(val_texts.tolist(), truncation=True, padding=True, max_length=max_length)
del train_texts, val_texts
print ('train_encodings shape', len(train_encodings['input_ids']))

# Convert encodings to TensorFlow datasets
train_dataset = tf.data.Dataset.from_tensor_slices((
    dict(train_encodings), train_labels
)).shuffle(len(train_labels)).batch(batch_size)

val_dataset = tf.data.Dataset.from_tensor_slices((
    dict(val_encodings), val_labels
)).batch(batch_size)

del train_encodings, train_labels, val_encodings, val_labels
print ('train_dataset shape', train_dataset.cardinality())

# BERT model
num_labels = len (dict_labels)
model = TFBertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=num_labels)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# training
model.fit(train_dataset, epochs=3, validation_data=val_dataset)

# evaluation
results = model.evaluate(val_dataset,)
print(f"Validation loss: {results[0]}, Validation accuracy: {results[1]}")

model.save_pretrained(path_output + 'enron_bert_important_256_8_3epochs')

model_r = TFBertForSequenceClassification.from_pretrained(path_output + 'enron_bert_important_256_8_3epochs', num_labels=num_labels)
model_r.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                metrics=['accuracy'])
results_r = model_r.evaluate(val_dataset)
print(f"Validation loss: {results_r[0]}, Validation accuracy: {results_r[1]}")

