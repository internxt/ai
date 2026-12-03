# Illicit content detector (text)

Classifies a Spanish text as `safe`, `terrorism` (glorification of jihadist terrorism), `drugs` (drug sale or trafficking) or `weapons` (illegal sale of firearms, ammunition or explosives). The model is [SELECTRA small](https://huggingface.co/Recognai/selectra_small) fine-tuned and exported to ONNX, so it runs in the browser and the text is never sent to a server.

## Limitations

- It only works in Spanish. The dataset also has English texts, but the models are trained only on the Spanish ones.
- The datasets have sensitive material and are not in this repository. The models are not in it either, so **the demo does not work right after cloning**: see [Demo](#demo).
- `src/data/synthetic.csv` cannot be regenerated: the templates it was made from are lost. `buildsynthetic` only writes `synthetic_slang_es.csv`.
- The thresholds of the v3 and v4 models are 0.9 for every class and have not been recalibrated.

## Setup

```
poetry install
poetry run pytest -q
```

Run the commands from `text/` with `poetry run cli <command>`. `--help` lists the options of each one.

## Dataset

Put the raw data in `src/data/`:

- `Agora.csv`: *Dark Net Marketplace Data (Agora 2014-2015)*, from Kaggle. `Drugs/*` are drugs and `Weapons/*` are weapons, except fireworks, melee and non-lethal ones.
- `Tweets.csv`: *How ISIS Uses Twitter*, from Kaggle.

Then download the safe texts of Wikipedia and Wikinews:

```
poetry run cli buildwiki --terms src/config/wiki_terms.json --out src/data/wiki
poetry run cli buildwiki --terms src/config/wikinews_terms.json --out src/data/wikinews --api_url https://en.wikinews.org/w/api.php
poetry run cli buildwiki --terms src/config/wiki_terms_es.json --out src/data/wiki_es --lang es
poetry run cli buildwiki --terms src/config/wikinews_terms_es.json --out src/data/wikinews_es --lang es --api_url https://es.wikinews.org/w/api.php
```

And build the splits, with the tweets annotated as in [Annotation](#annotation):

- `downloadreddit`: Reddit TL;DR, about 3 GB. `builddataset` downloads GoEmotions.
- `builddataset --annotations src/data/annotation/tweets.csv`: writes `train.csv`, `val.csv`, `test.csv` (columns `text, label, source, lang`) and `stats.json`. Half of each class is also translated to Spanish with a local model. The texts written in Spanish only go to `test_native_es.csv`, to measure false alarms.
- `buildsynthetic`: Spanish sale texts with slang and hard negatives, from the templates of `src/config/synthetic_slang_es.json`. They are only for training. There are no terrorism templates.
- `baseline`: TF-IDF and logistic regression, to find shortcuts in the dataset. It also runs the sentences of `src/config/probes.json`.

## Annotation

`exportannotation` writes a sample of the tweets in `src/data/annotation/tweets.csv`. Fill the column `label`:

| Label | Meaning | Class |
|---|---|---|
| `glorification` | The tweet glorifies jihadist terrorism | `terrorism` |
| `other` | Anything else: news, religion, conversation | `safe` |
| `unclear` | It cannot be decided | Dropped |

`exportfragments` splits the real files of `src/data/files` (text, HTML, `.docx`, and `.pdf` if `pdftotext` is installed) into fragments, in `src/data/annotation/fragments.csv`. Fill the column `label`, and `lang` (`en` or `es`) where it is empty:

| Label | Meaning |
|---|---|
| `safe` | None of the other classes |
| `terrorism` | Glorification of jihadist terrorism |
| `drugs` | Drug sale or trafficking |
| `weapons` | Illegal sale of firearms, ammunition or explosives |
| `unclear` | It cannot be decided. Dropped |

`agreement a.csv b.csv` gives Cohen's kappa between two annotators. `buildtestset` turns the annotated fragments into `src/data/test_real.csv`.

## Model

Two configurations of the same encoder:

- `src/config/config_finetune_v3.json`: classification head on `[CLS]`.
- `src/config/config_finetune_v4.json`: evidence layer, see below.

Both read `synthetic.csv`, which is not available. Take it out of `synthetic` in the config to train without it.

- `finetune --config <config>`: trains and saves the best epoch in `data/pt_models`.
- `testfinetuned --config <config>`: scores of the checkpoint on `test.csv`.
- `exportfinetuned --config <config>`: writes the quantized ONNX model, its tokenizer and its thresholds, calibrated on `val.csv`, in `app_demo/`. Create the folder `app_demo/vocab` first.
- `limits --config <config> [--test src/data/test_real.csv]`: size, accuracy and time per text of the ONNX model against the limits for the browser (`LIMITS` in `src/constants.py`).

## Evidence layer

`src/evidence.py` is a Bayesian network on the tokens of the encoder. Each token has a probability of being evidence of each illicit class, and a noisy-OR joins them:

`P(class) = 1 − (1 − leak) · ∏ₜ (1 − P(token t is evidence))`

The leak is the evidence that no token carries alone, and a sparse prior keeps the evidence in few tokens. With local evidence, a word is evidence only by itself and its context can only veto it, so removing a word removes its evidence. This gives the probability that each word is the cause of the class, and the probability of the class without it, with no more runs of the model.

## Demo

`app_demo/` needs these files, which `exportfinetuned` writes, for `v3` and `v4`:

- `app_demo/onnx/selectra_es_v3_int8.onnx`
- `app_demo/onnx/selectra_es_v3_int8_thresholds.json`
- `app_demo/vocab/tokenizer_selectra_es_v3.json`

```
python -m http.server 8000 --directory app_demo
```

Open http://localhost:8000/ilicitContentDetector.html. The page loads `onnxruntime-web` from jsDelivr.
