FROM ubuntu:24.04
LABEL author="sjm"

WORKDIR /usr/app

RUN apt update

RUN apt install -y vim
RUN apt install -y python3 && apt install -y python3-pip
RUN mv /usr/lib/python3.12/EXTERNALLY-MANAGED /usr/lib/python3.12/EXTERNALLY-MANAGED.old

RUN useradd -ms /bin/bash apprunner

RUN mkdir /usr/app/scripts
RUN mkdir /usr/app/datasets
RUN mkdir /usr/app/tmp

RUN chown apprunner:apprunner -R /usr/app/

USER apprunner

ENV PATH="${PATH}:/home/apprunner/.local/bin"

RUN pip3 install transformers pandas numpy tensorflow tf-keras
RUN pip3 install scikit-learn

# wget https://www.cs.cmu.edu/~./enron/enron_mail_20150507.tar.gz
# gunzip enron_mail_20150507.tar.gz
# tar xvf enron_mail_20150507.tar
# rm enron_mail_20150507.tar

# COPY datasets/maildir/* /usr/app/maildir/
COPY enron_mail_20150507.tar /usr/app/datasets
COPY bert_256_8_3epochs /usr/app/tmp/bert_256_8_3epochs
RUN tar xf /usr/app/datasets/enron_mail_20150507.tar
COPY enron_20150507_clean.csv /usr/app/datasets

COPY *.py /usr/app/scripts/

RUN python3 /usr/app/scripts/enron_bert_eval.py >> /usr/app/out

