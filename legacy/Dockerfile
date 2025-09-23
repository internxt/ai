FROM ubuntu:24.04
LABEL author="sjm"

WORKDIR /usr/app

RUN apt update

RUN apt install -y vim && apt install -y python3 && apt install -y python3-pip
RUN mv /usr/lib/python3.12/EXTERNALLY-MANAGED /usr/lib/python3.12/EXTERNALLY-MANAGED.old

RUN useradd -ms /bin/bash apprunner

RUN mkdir /usr/app/scripts /usr/app/datasets /usr/app/tmp

RUN chown apprunner:apprunner -R /usr/app/

USER apprunner

ENV PATH="${PATH}:/home/apprunner/.local/bin"

COPY requirements.txt .
RUN pip3 install -r requirements.txt

COPY enron_mail_20150507.tar /usr/app/datasets
COPY enron_20150507_clean.csv /usr/app/datasets
COPY bert_256_8_3epochs /usr/app/tmp/bert_256_8_3epochs

COPY ham.tar /usr/app/datasets
COPY spam.tar /usr/app/datasets
COPY spam_clean.csv /usr/app/datasets
COPY spam_bert_256_8_3epochs /usr/app/tmp/spam_bert_256_8_3epochs

COPY bert_important_256_8_3epochs /usr/app/tmp/bert_important_256_8_3epochs

COPY *.py /usr/app/scripts/

USER root
RUN chown apprunner:apprunner -R /usr/app/
USER apprunner

RUN tar xf /usr/app/datasets/enron_mail_20150507.tar
RUN tar xf /usr/app/datasets/ham.tar
RUN tar xf /usr/app/datasets/spam.tar

# CMD python3 /usr/app/scripts/enron_bert_eval.py
# CMD ["python3", "/usr/app/scripts/enron_bert.py"]
# CMD python3 /usr/app/scripts/spam_bert_eval.py
CMD ["python3", "/usr/app/scripts/spam_bert.py"]
