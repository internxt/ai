# ai

## Spam or Ham

### Docker container

```bash
cd docker/
docker build -t ubuntu-sjm:v0 .
docker run ubuntu-sjm:v0 # train
docker run ubuntu-sjm:v0 python3 /usr/app/scripts/spam_bert_eval.py # eval
```

### Test custom mail

Test your own mail by providing its `Subject`, `Body` and `Label` (0 for spam, 1 for ham):

```bash
python3 spam_bert_eval_args.py "subject" "body" "label"
python3 spam_predict.py "subject" "body"
```

Example of use:

```bash
python3 spam_bert_eval_args.py "hola" '''solo quería saludarte''' 1
python3 spam_predict.py "hola" '''solo quería saludarte'''
python3 spam_predict.py "enlarge your p**is" '''viagra ++++'''
```

From docker container:
```bash
docker run ubuntu-sjm:v0 python3 /usr/app/scripts/spam_bert_eval_args.py "hola" '''solo quería saludarte''' 1
docker run ubuntu-sjm:v0 python3 /usr/app/scripts/spam_predict.py "hola" '''solo quería saludarte'''
docker run ubuntu-sjm:v0 python3 /usr/app/scripts/spam_predict.py "enlarge your p**is" '''viagra ++++'''
```


## Important email detection

### Docker container

```bash
cd docker/
docker build -t ubuntu-sjm:v0 .
docker run ubuntu-sjm:v0 python3 /usr/app/scripts/enron_bert_important.py # train
```

### Test custom mail

Test your own mail by providing its `Subject`, and `Body`:

```bash
python3 important_predict.py "subject" "body"
```

Example of use:

```bash
python3 important_predict.py "aviso de cuenta" '''su cuenta está a punto de caducar, entre para extender el período de uso'''
python3 important_predict.py "aviso de dispensación" '''su artículo está a punto de ser entregado'''
```

From docker container:
```bash
docker run ubuntu-sjm_v0 python3 /usr/app/scripts/important_predict.py "aviso de cuenta" '''su cuenta está a punto de caducar, entre para extender el período de uso'''
docker run ubuntu-sjm_v0 python3 /usr/app/scripts/important_predict.py "aviso de dispensación" '''su artículo está a punto de ser entregado'''
```


## Email classification

### Docker container

```bash
cd docker/
docker build -t ubuntu-sjm:v0 .
docker run ubuntu-sjm:v0 python3 /usr/app/scripts/enron_bert.py # train
docker run ubuntu-sjm:v0 python3 /usr/app/scripts/enron_bert_eval.py # eval
```


