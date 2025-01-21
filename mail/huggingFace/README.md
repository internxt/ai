# Current performance (2025/09/18)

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

In this repo we can find several scripts regarding python:
 - **modelhf.py**: Pytorch modules representing the transformer architecture needed by the RoBERTa model
 - **loss.py**: Pytorch modules with custom loss functions, so long, it is an empty script
 - **dataloaderhf.py**: pytorch dataset management modules. They create batches to execute the gradient descent algorithms.
 - **constants.py**: Constants to be used for all the framework, such as maximum token size, number of heads for the attention mechanisms, model dimension, BoW JSON and size, etc...
 - **trainerhf.py**: Contains functions with the optimization adn testing routines
 - **utilshf.py**: Miscelanious functions to help other modules
 - **mainhf.py**: A CLI to train and test the transformer-encoders a.k.a RoBERTa

# Used datasets 

From all the datasets that are going to be mentioned, we have spam messages (email and sms) from 2000 up to 2025. 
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

The [Trec2007](https://plg.uwaterloo.ca/~gvcormac/treccorpus07/about.html). This dataset from 2007 contains 75419 messages: 25220 ham and 50199 spam ones. These messages constitute all the messages delivered to a particular server between these dates: from Sun, 8 Apr 2007 13:07:21 -0400 to Fri, 6 Jul 2007 07:04:53 -0400.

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

Using the chatGPT api, we could generate 'ham' and 'spam' datasets from different topics, length and nature. In total, 20720 ham messages and 18320 spam messages were generated. These messages were used only for training purposes and have not been added to testing nor validation phases, this, in order to prevent our model to be a detector of 'AI spam generated messages'. 

# Model

The model used for this application is a transformer, following the RoBERTa  architecture and training heuristic. In this case, a huggingFace checkpoint is used, more specifically: https://huggingface.co/FacebookAI/roberta-base. It is worthy to mention that this model must be finetuned depending on the task in which it wants to be employed. In this case a consolutional layer, used to summarize the hidden dimension od the model, followed by a feed-forward layer, were added at the top of the model to classify spam or ham.  

Some relevants aspects of this pre-trained model must be commented, like for example, its implicit BoW has approx 52k words. Its hidden dimension is 768, it has 12 attention heads, and 12 encoding layers. It is possible to cut or trim the ammount of layers of the model to reduce its size and inference time. 

# Tokenizer

For this case, the tokenizer its implictit to the model. And as it has been mentioned before, it depends on the size of the transformer's implicit BoW. More details can be found here: https://huggingface.co/FacebookAI/roberta-base 


# Optimization routine 

The [ADAM](https://arxiv.org/pdf/1412.6980) gradient descent routine is used to perform the optimizations. After several training loops, the learning rate of 5e-5 was found to be the most suitable for the current problem

# Loss function

Since we are working on a classification problem, the straightforward loss function is the [mean-cross-entropy metric](https://en.wikipedia.org/wiki/Structural_similarity_index_measure). In this case, we try to create a model that fits the distribution of the data partition, the higher the loss score, the less alike the predicted distribution is to the data one. Mathematically, if q is the target distribution and p is the predicted one, the MCE is:

    Loss(p,q) = - sum p(x) log(q(x))

# Trainer CLI

The CLI (command line interface) found at mainhf.py can be invoked as:


    $(src) python mainhf.py --help

The output should be the following: 

    Usage: mainhf.py [OPTIONS] COMMAND [ARGS]...

    Options:
    --help  Show this message and exit.

    Commands:
    buildfolders  Sorts messages into folders and builds training, testing...
    exportonnx    Export model to ONNX
    testing       Test fine-tuned model
    training      Fine tunes RoBERTa model

Each command has its own parameters, for example:

    $(src) python mainhf.py training --help
    
    Usage: mainhf.py training [OPTIONS]

    Fine tunes RoBERTa model

    Options:
    --t TEXT      Path to training dataset csv  [required]
    --v TEXT      Path to validation dataset csv  [required]
    --l INTEGER   Max length for tokens
    --nl INTEGER  Number of layers
    --b INTEGER   Batch size
    --e INTEGER   Number of epochs
    --lr FLOAT    Learning rate
    --n TEXT      Models name when saved
    --c TEXT      Path to checkpoint
    --help        Show this message and exit.


The arguments --t and --v  are necessary to execute the program, the remaining ones are optional.

The trainer and tester uses your GPU if possible, so be aware of it. The batch size and training figure size should be modified depending on your GPU capabilities. The default batch size was chosen using a NVIDIA GTX 1050 ti (4GB). As the trainer uses tqdm and  tensorboard loggers, you will see two new folders /runs and /pt_models, in the first one, all the training and validation scores are saved. In the second one, the best models during the validation phase are recorded. Examples to use the CLI:

Example 1:
    $ python mainhf.py training --t csvs/train.csv --v csvs/validation.csv 

After these commands are executed you will see outputs like this one:
    Some weights of RobertaModel were not initialized from the model checkpoint at roberta-base and are newly initialized: ['pooler.dense.bias', 'pooler.dense.weight']
    You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.
    100%|█████████████████████████████████████████████████████████████████████████| 612/612 [10:23<00:00,  1.02s/it]
    100%|█████████████████████████████████████████████████████████████████████████| 218/218 [03:56<00:00,  1.09s/it]
    Epoch: 0, train_loss: 0.31577,  val_loss: 0.24167, train_accuracy : 0.90238 ± 0.18291, val_accuracy : 0.9443 ± 0.04438 
    100%|█████████████████████████████████████████████████████████████████████████| 612/612 [10:38<00:00,  1.04s/it]
    100%|█████████████████████████████████████████████████████████████████████████| 218/218 [03:54<00:00,  1.08s/it]
    Epoch: 1, train_loss: 0.14848,  val_loss: 0.17732, train_accuracy : 0.96707 ± 0.03493, val_accuracy : 0.95063 ± 0.04345 
    100%|█████████████████████████████████████████████████████████████████████████| 612/612 [10:27<00:00,  1.03s/it]
    100%|█████████████████████████████████████████████████████████████████████████| 218/218 [03:45<00:00,  1.03s/it]


If you have docker installed on your computer, you can check the evolution of the training process deploying a tensorboard container with the following command:

    $ docker run -p 8888:8888 -p 6006:6006 --rm -v your/path/to/your/runs:/logdir tensorflow/tensorflow tensorboard --logdir /logdir --bind_all 

The tensorboard can be observed at http://localhost:6006
