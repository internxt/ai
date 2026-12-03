# Illicit content detector (text)

Classifies a Spanish text as `safe`, `terrorism` (glorification of jihadist terrorism), `drugs` (drug sale or trafficking) or `weapons` (illegal sale of firearms, ammunition or explosives). The model is [SELECTRA small](https://huggingface.co/Recognai/selectra_small) fine-tuned and exported to ONNX, so it runs in the browser and the text is never sent to a server.

## Limitations

- It only works in Spanish. The dataset also has English texts, but the models are trained only on the Spanish ones.
- The datasets have sensitive material and are not in this repository. The models are not in it either.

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
