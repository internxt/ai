FROM python:3.10
WORKDIR usr/local/app

COPY requirements.txt ./
RUN python -m pip install -r requirements.txt

COPY src ./src
RUN mkdir rawdata
VOLUME ./src/data
VOLUME ./rawdata

ENV DK=64
ENV DMODEL=256
ENV TEXTMAXL=160
ENV BOWPATH=./src/data/csvs/enron_vocab_6000.js
ENV BOWRULESPATH=./src/data/csvs/enron_rules_6000.js

EXPOSE 5000

ENTRYPOINT [ "python", "src/main.py" ]


