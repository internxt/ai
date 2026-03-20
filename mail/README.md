# Current performance (2025/12/11)

<center>

| **Metric** | **Value** |
|:-----------------------|:--|
|Accuracy in testing  | 0.90952 ± 0.25333|
|Recall in testing    | 0.88361 ± 0.39681|
|Precision in testing | 0.95021 ± 0.30936|
|F score in testing   | 0.90412 ± 0.32834|
|Inference time       | 0.5 s |
|Model's size         | 271 MB|

 </center>

# Code presentation

In this repo we can find several scripts at src regarding python to create [transformers](https://arxiv.org/abs/1706.03762) for binary spam detection:
 - **src.models.py**: Pytorch modules representing the transformer architecture needed by the RoBERTa model
 - **src.attention.py**: Pytorch modules representing the transformer attention mechanisms layers
 - **src.loss.py**: Pytorch modules with custom loss functions, so long, it is an empty script
 - **src.dataset.py**: pytorch dataset management modules. They create batches to execute the gradient descent algorithms
 - **src.tokenizer.py**: Here is our own implementation of the BPE tokenizer to generate bag of words (BoW) and their corresponding merge-rules
 - **src.constants.py**: Constants to be used for all the framework, such as computational device and others
 - **src.trainers.py**: Contains functions with the training and testing routines
 - **src.utils.py**: Miscelanious functions to help other modules
 - **src.cli.py**: A CLI to train, test and export the spam-detector-transformers

# Used datasets 

From all the datasets that are going to be mentioned, we have spam messages (email and sms) from 2000 up to 2022. 
<center>

|Category   |ham   |spam  |
|:----------|:-----|:-----|
|Total      |159736 |182902|  
|Training   |113254 |112647|
|Testing    |19107  |31794 |
|Validation |27375  |38461 |

</center>

## Enron Dataset

The [Enron dataset](https://www2.aueb.gr/users/ion/data/enron-spam/). This dataset from 2002 contains 27716 messages: 15045 ham and 12671 spam ones. These messages come from employees of the Enron corporation during the 2002 yers. These messages have been pre-processed and divided into 5 folders:

- 3672 ham and 1500 spam messages
- 4361 ham and 1496 spam messages
- 4012 ham and 1500 spam messages
- 1500 ham and 4500 spam messages
- 1500 ham and 3675 spam messages

## Trec2007 Dataset

The [Trec2007](https://plg.uwaterloo.ca/~gvcormac/treccorpus07/about.html) [mirror_link](https://www.kaggle.com/datasets/imdeepmind/preprocessed-trec-2007-public-corpus-dataset). This dataset from 2007 contains 75419 messages: 25220 ham and 50199 spam ones. These messages constitute all the messages delivered to a particular server between these dates: from Sun, 8 Apr 2007 13:07:21 -0400 to Fri, 6 Jul 2007 07:04:53 -0400.

## Assasin Dataset

The Spam Assassin Dataset is a a selection of mail messages, suitable for use in testing spam filtering systems. This particular set was obtained from the [Apache Public Datasets](https://spamassassin.apache.org/old/publiccorpus/), cleaned and organized into a csv file in a manner which it can be convenient to use.
Content

The dataset initial started out in 5 grouped folders named the spam, spam_2, easy_ham, easy_ham_2, &hard_ham.
The spam contained 500 spam messages, all received from non-spam-trap sources. The spam_2 contained 1397 spam messages. These are more recent.

The non-spam mails contained 2500 non-spam messages. These are typically quite easy to differentiate from spam, since they frequently do not contain any "spammish" signatures (like HTML etc).
    
The easy_ham_2 contained 1400 non-spam messages. Like spam_2 a more recent addition to the set. The hard_ham contained 250 non-spam messages which are closer in many respects to typical spam: use of HTML, unusual HTML markup, coloured text, "spammish-sounding" phrases etc.

The dataset provided [here](https://www.kaggle.com/datasets/ganiyuolalekan/spam-assassin-email-classification-dataset) is a combination of the spam, spam_2, easy_ham & easy_ham_2 groups excluded the hard_ham and some of the mails in the others four (4) which were not encoded in UTF-8. The four (4) groups has been missed together to form the dataset and can only identify now as either spam or not spam. 

## Ling-Spam Dataset

The [Ling-Spam dataset](https://www.kaggle.com/datasets/mandygu/lingspam-dataset) is a collection of 2,893 spam and non-spam messages curated from the Linguist List. These messages focus on linguistic interests around job postings, research opportunities and software discussion.
Content

Header information are removed.

    2412 legitimate messages
    481 spam messages

## Spam email Dataset

This [dataset](https://www.kaggle.com/datasets/jackksoncsie/spam-email-dataset)  contains a collection of email text messages, labeled as either spam or not spam. Each email message is associated with a binary label, where "1" indicates that the email is spam, and "0" indicates that it is not spam. The dataset is intended for use in training and evaluating spam email classification models.

Columns:

text (Text): This column contains the text content of the email messages. It includes the body of the emails along with any associated subject lines or headers.

spam_or_not (Binary): This column contains binary labels to indicate whether an email is spam or not. "1" represents spam, while "0" represents not spam.

## Twitter sms spam hunter

This [dataset](https://sites.google.com/view/twitterspamsms) corresponds to sms spam exposed on twitter. It corresponds to data from 2018 to 2022. SMS data nowadays follows the same trends as email spam when it comes to trick people into clicking on suspicious links or provide fake or pushy advertisement. This dataset contains spam in many languages, so the [deep-translator](https://pypi.org/project/deep-translator/) package for python was used to translate all message sto english. In total, 25890 spam messages were extracted from this dataset. 

## UTKML1 sms spam contest dataset

The darta of this Kaggle competiton can be found [Here](https://www.kaggle.com/c/twitter-spam/data)

File descriptions
- train.csv - the training set
- test.csv - the test set
- sampleSubmission.csv - a sample submission file in the correct format

Data fields
- Tweet - This is the text that was tweeted
- following -The number of people the account that tweeted is following
- followers - The number of people following the account that tweeted
- actions - The total number of favorites, replies, and retweets of said tweet
- is_retweet - Binary [0,1] value: If 0 its not a retweet, if 1 it is a retweet
- location - The self-written location provided by the user on their profile, May not exist, be "Unkown", and is NOT standardized! ex. could be ("NY", "New York", "Upper East Side", Etc!)
- Type - Either Quality or Spam

## SMS Phishing Dataset For Machine Learning And Pattern Recognition

The messages can be found [Here](https://data.mendeley.com/datasets/f45bkkt8pr/1?utm_source=chatgpt.com). The dataset is a set of labelled text messages that have been collected for SMS Phishing research. It has 5971 text messages labeled as Legitimate (Ham) or Spam or Smishing. It includes 489 spam messages, 638 smishing messages, and 4844 ham messages. This dataset contains raw message content that can be used as labelled data in Deep Learning or for extracting further attributes. The dataset contains extracted attributes from malicious messages that can be used for Classification of messages as malicious or legitimate. This dataset also includes python code that are used for extracting attributes. The data has been collected by converting the images obtained from the Internet to text using Python code. Attributes have been selected based on their relevance. The details of dataset attributes are given below: 

LABEL- Classification label categorizing the message as ham, spam, or Smishing
TEXT- The raw content of the message. 
URL- Gives out whether the message contains a URL or not.
EMAIL- Gives out whether the message contains an email id or not.
PHONE - Gives out whether the message contains a phone number or not.
Python code for extraction of the above listed dataset attributes is attached. The snapshot of this dataset is also attached. Frequency chart of the attributes are also attached.

# GPT generated data

Using the chatGPT api, we could generate 'ham' and 'spam' datasets from different topics, length and nature. In total, 20720 ham messages and 18320 spam messages were generated. These messages were used only for training purposes and have not been added to testing nor validation phases, this, in order to prevent our model to be a detector of 'AI-spam-generated messages'. 

# Model

In this repository 5 possible models can be used:

- "spam": A Pytorch RoBERTa model usign its transformer module, nonetheless, is not compatible with onnx
- "spam_nav": A naive approximation to a [RoBERTa](https://arxiv.org/abs/1907.11692) model for spam detection
- "huggingFace": A RoBERTa pretrained model from hugging face, finetuned for spam detection
- "HRM" : A HRM model, check [here](https://arxiv.org/abs/2506.21734). This model is not compatible with onnx
- "transformer": A spam detector using the full-transformer architecture. [Here](https://ieeexplore.ieee.org/document/9433507)

## RoBERTa

![full_network](../figures/architechture.png)

In this case, we deciced to use a model with size 256 with 4 heads and 2 layers. Also, the maximum zise of a token vector is 160. These parameters were chosen to ensure a high accuracy using the lowest ammount of parameters. The classification layer performs firstly a max pool operation followed by a linear layer, GeLU layer, linear Layer and a softmax layer to obtain the corresponding probabilities. 

# Tokenizer Byte Pair Encoding (BPE)

The [BPE algorithm](https://en.wikipedia.org/wiki/Byte-pair_encoding) was used to perform the text encoding. The Enron training dataset was used to build the bag of words (BOW) and the merging rules required by the model. The BOW has a size of 18000, larger BOW can be constructed but that may induce models which much more parameters. 

The BPE was also implemented in cpp to be exported to JS using Emscripten. 

# Optimization routine 

The [ADAM](https://arxiv.org/pdf/1412.6980) gradient descent routine is used to perform the optimizations. After several training loops, the learning rate around of 5e-5 was found to be the most suitable for the current problem

# Loss function

Since we are working on a classification problem, the straightforward loss function is the [mean-cross-entropy metric](https://en.wikipedia.org/wiki/Structural_similarity_index_measure). In this case, we try to create a model that fits the distribution of the data partition, the higher the loss score, the less alike the predicted distribution is to the data one. Mathematically, if q is the target distribution and p is the predicted one, the MCE is:

    Loss(p,q) = - sum p(x) log(q(x))-||w||_2 

Where w is a parameters used to give weights to the inputs using a exponential layer. 

# Install

Install poetry:

    $ pip install poetry

and execute

    $ poetry install

It will install all dependencies and required packages to use this repo. Take into consideration that python version must be >3.11

# Trainer CLI

The CLI (command line interface) found at cli.py can be invoked as:

    $ poetry run cli --help

The output should be the following: 

    Usage: cli [OPTIONS] COMMAND [ARGS]...

    CLI interface for training Spam classification using RoBERTa algorithm

    Options:
    --help  Show this message and exit.

    Commands:
    buildbow          Builds a bag of words (BoW) and its rules
    buildfolders      Sorts messages into folders and builds training,...
    buildtokenshf     Creates a custom vocab and merges for huggingFace models
    buildwiki         Creates a corpus using wikipedia search terms
    collapsefolder    Collapses txt files from an input folder into a...
    exportonnx        Exports Onnx models, only for spam_nav
    pretrain          RoBERTa pre-training phase
    test              Testing models phase
    tokentexts        Tokenizes folders with .txt files.
    train             RoBERTa model training phase
    translatefolders  Translates folder with subfolders with ham/spam...

Each command has its own parameters, for example:

    $ poetry run cli train --help
    
Generates the following output:
    Usage: cli train [OPTIONS]

    RoBERTa model training phase

    Options:
    --config TEXT  Path to your config JSON  [required]
    --help         Show this message and exit.

The arguments --config must be a JSON file with the configuration for the pretraining, training, testing and exporting routines. An example config file can be found in **/mail/src/data/config/jsons/mainconfig/config_example.json**. It is possible to set in which devices the models will run. It is possible to use more GPUS in case that the batches and the model are too large for a single GPU, in its current version, DP is being used to broadcast tensors, so no speed is gained from using it. In future, is is expected to use DDP instead.  

 As the trainer uses tqdm and  tensorboard loggers, you will see two new folders /runs and /pt_models, in the first one, all the training and validation scores are saved. In the second one, the best models during the validation phase are recorded. Examples to use the CLI:

Example:

    $ poetry run cli train --config /path/to/your/congif/file.json

After these commands are executed you will see outputs like this one:

    Using single GPU
    100%|██████████████████████████████████████████████████████████████| 5519/5519 [01:15<00:00, 73.33it/s]
    100%|██████████████████████████████████████████████████████████████| 1776/1776 [00:16<00:00, 110.10it/s]
    Epoch: 0
    **********
    train_loss: 0.409± 0.221,  val_loss: 0.738 ± 0.207
    train_acc: 0.853± 0.211,  val_acc: 0.635 ± 0.147
    train_recc: 0.839± 0.281,  val_recc: 0.545 ± 0.203
    train_prec: 0.864± 0.239,  val_prec: 0.738 ± 0.217
    train_f: 0.846± 0.246,  val_f: 0.621 ± 0.177

When using this repo for the first time, it is expected that the user has some of the previous datasets. Each dataset must be contained in a folder and a JSON for building the training, validation and testing csvs must be set. An example of such JSON can be found at **mail/src/data/config/jsons/buildFolders/build_folder_example.json** once the JSON has been set, run:

    $ poetry run cli buildfolders --jsonpath path/to/my/build/folder/script.json --build True

This command may take a while since it parses and organizes all the datasets into subfolders: spam/ham. It also creates the corresponding csv files for training and testing required by the models. Once these folders are set but the csv want to be rebuilt, just run:

    $ poetry run cli buildfolders --jsonpath path/to/my/build/folder/script.json --build False

If you have docker installed on your computer, you can check the evolution of the training process deploying a tensorboard container with the following command:

    $ docker run -p 8888:8888 -p 6006:6006 --rm -v your/path/to/your/runs:/logdir tensorflow/tensorflow tensorboard --logdir /logdir --bind_all 

The tensorboard can be observed at http://localhost:6006

# Tests

Currently only shape related tests regarding models and attention mechanims have been implemented. To run the corresponding tests use:

    $ poetry run pytest -s -v

To check current coverage run:

    $ poetry run coverage run -m pytest

To have a in shell report run:

    $ poetry run coverage report -m 

To have a HTML report:

    $ poetry run coverage html

