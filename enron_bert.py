#!/usr/bin/env python
# coding: utf-8

# In[1]:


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


from jupyterthemes import jtplot
jtplot.style('solarizedd')


# In[2]:


dict_labels = {'personal': 0,'attachments': 1,'meetings': 2,'schedule_crawler': 3,'logistics': 4,
               'tw_commercial_group': 5,'california': 6,'bill_williams_iii': 7, 'e_mail_bin': 8,
               'tufco': 9,'resumes': 10, 'ces': 11, 'online_trading': 12}

# dict_labels = {'personal': 0,'attachments': 1,'meetings': 2,'schedule_crawler': 3,'logistics': 4}

# dict_labels = {'resumes': 0, 'ces': 1}

max_length = 256 # 512
batch_size = 8 # 32


# In[3]:


# adaptation of functions found at https://github.com/MridangK/EnronEmailDataSetAnalysis

def convert_to_csv (root_folder, output_csv, labels):
    # Open the output CSV file in write mode
    with open (output_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Username', 'Email Type', 'Email Contents'])  # Write the header row

        # Iterate over the usernames in the root folder
        for username in os.listdir(root_folder):
            username_folder = os.path.join(root_folder, username)
            if not os.path.isdir(username_folder):
                continue

            # for category in ['sent_items']:
            # :%s/pattern//gn @ l (find datasets/maildir/ -print)
            for category in labels:
                
                # Iterate over the category in the username folder
                email_type_folder = os.path.join(username_folder, category)
                if not os.path.isdir(email_type_folder):
                    continue
    
                # Iterate over the email files in the email type folder
                for email_file in os.listdir(email_type_folder):
                    email_file_path = os.path.join(email_type_folder, email_file)
                    if os.path.isdir(email_file_path):
                        continue
    
                    # Open each email file and read its contents
                    with open(email_file_path, 'r', encoding="ISO-8859-1") as email:
                        email_contents = email.read()
    
                    # Write the username, email type, and email contents to the CSV file
                    writer.writerow([username, category, email_contents])


# In[4]:


path_base = '/data/2024_i-mail/'
path_datasets = path_base + 'datasets/'
path_output = path_base + 'tmp/'

convert_to_csv (path_datasets + 'maildir/', path_datasets + 'enron_20150507.csv', list(dict_labels.keys()))


# In[5]:


df = pd.read_csv (path_datasets + 'enron_20150507.csv')

# Iterate over the rows of the input DataFrame
list_extract = []
for index, row in df.iterrows():
    raw_message = row['Email Contents']
    category = row['Email Type']
    lines = raw_message.split('\n')
    # Parse email contents and extract the body
    body = ''
    for line in lines:
        if line.startswith('Subject:'):
            subject = line[8:].replace('\t','')
            if subject!=subject:
                subject = ''
        if (':' not in line) & ('Original Message' not in line) & ('>;' not in line) & (not line.startswith('>')):
            body+= line.strip()

    # Append the extracted body and username to the output DataFrame
    list_extract.append({'User Name': row['Username'], 'Category': category, 'Subject': subject, 'Email Body': body})

dfc = pd.DataFrame (list_extract, columns=['User Name', 'Category', 'Subject', 'Email Body']) # extracted data

# discard empty messages
dfc = dfc[dfc['Email Body']!='']

# Save the output DataFrame to a new CSV file
dfc.to_csv(path_datasets + 'enron_20150507_clean.csv', index=False)


# In[6]:


try:
    del df
except:
    print ('df does not exist')

try:
    del dfc
except:
    print ('dfc does not exist')


# In[7]:


dfc = pd.read_csv (path_datasets + 'enron_20150507_clean.csv')
dfc['Subject'] = dfc['Subject'].replace({np.nan:''})
dfc['Text'] = dfc['Subject'] + " " + dfc['Email Body']
dfc['Label'] = dfc['Category'].map(dict_labels)

dfc


# In[8]:


train_texts, val_texts, train_labels, val_labels = train_test_split(dfc['Text'], dfc['Label'], test_size=0.2, random_state=18)
del dfc


# In[9]:


# Tokenization
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
train_encodings = tokenizer(train_texts.tolist(), truncation=True, padding=True, max_length=max_length)
val_encodings = tokenizer(val_texts.tolist(), truncation=True, padding=True, max_length=max_length)
del train_texts, val_texts


# In[10]:


# Convert encodings to TensorFlow datasets
train_dataset = tf.data.Dataset.from_tensor_slices((
    dict(train_encodings), train_labels
)).shuffle(len(train_labels)).batch(batch_size)

val_dataset = tf.data.Dataset.from_tensor_slices((
    dict(val_encodings), val_labels
)).batch(batch_size)

del train_encodings, train_labels, val_encodings, val_labels


# In[11]:


# BERT model
num_labels = len (dict_labels)
model = TFBertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=num_labels)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])


# In[12]:


# training
model.fit(train_dataset, epochs=3, validation_data=val_dataset)


# In[ ]:


# 1488/1488 [==============================] - 22938s 15s/step - loss: 0.9581 - accuracy: 0.7059 - val_loss: 0.5063 - val_accuracy: 0.8380
# 1488/1488 [==============================] - 31832s 21s/step - loss: 0.3717 - accuracy: 0.8757 - val_loss: 0.4241 - val_accuracy: 0.8589
# 1488/1488 [==============================] - 36008s 24s/step - loss: 0.2254 - accuracy: 0.9222 - val_loss: 0.4356 - val_accuracy: 0.8582


# In[13]:


# evaluation
results = model.evaluate(val_dataset,)
print(f"Validation loss: {results[0]}, Validation accuracy: {results[1]}")


# In[14]:


model.save_pretrained(path_output + 'bert_256_8_3epochs')


# In[16]:


model_r = TFBertForSequenceClassification.from_pretrained(path_output + 'bert_256_8_3epochs', num_labels=num_labels)
model_r.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                metrics=['accuracy'])
results_r = model_r.evaluate(val_dataset)
print(f"Validation loss: {results_r[0]}, Validation accuracy: {results_r[1]}")


# In[17]:


model_b = TFBertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=num_labels)
model_b.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                metrics=['accuracy'])
results_b = model_b.evaluate(val_dataset)
print(f"Validation loss: {results_b[0]}, Validation accuracy: {results_b[1]}")


# In[ ]:




