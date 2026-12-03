import os

LABELS = ["safe", "terrorism", "drugs", "weapons"]
LANGS = ["en", "es"]
SPLITS = ["train", "val", "test"]
LIMITS = {"size_mb": 20, "latency_ms": 100, "accuracy": 0.95}
WIKI_USER_AGENT = "IllicitContentDetector/0.1 (https://github.com/internxt/ai)"

AGORA_CATEGORIES = {"Drugs": "drugs", "Weapons": "weapons"}
AGORA_EXCLUDED = ["Fireworks", "Non-lethal", "Melee"]

ANNOTATION_LABELS = {"glorification": "terrorism", "other": "safe", "unclear": None}
FRAGMENT_LABELS = LABELS + ["unclear"]

SAFE_MIX = {
    "goemotions": 0.3,
    "tweets_other": 0.15,
    "reddit": 0.15,
    "wikinews": 0.15,
    "wiki_hard": 0.15,
    "wiki_general": 0.1,
}
DRUGS_MIX = {"agora_drugs": 0.8, "darknetmarkets": 0.2}

REDDIT_DRUGS = ["DarkNetMarkets", "SilkRoad"]
REDDIT_SAFE = ["islam", "arabs", "syriancivilwar", "pakistan", "lebanon", "exmuslim"]
REDDIT_NEWS = ["worldnews", "news"]
REDDIT_URL = "https://huggingface.co/datasets/webis/tldr-17/resolve/refs%2Fconvert%2Fparquet/default/partial-train/{:04d}.parquet"
REDDIT_SHARDS = 10
GOEMOTIONS_URL = "https://huggingface.co/datasets/google-research-datasets/go_emotions/resolve/main/raw/train-00000-of-00001.parquet"

TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-en-es"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "src", "data")
CONFIG_DIR = os.path.join(ROOT, "src", "config")
FILES_DIR = os.path.join(DATA_DIR, "files")
PROBES_PATH = os.path.join(CONFIG_DIR, "probes.json")
TRANSLATIONS_PATH = os.path.join(DATA_DIR, "translations_es.csv")
CHECKPOINT_DIR = os.path.join(ROOT, "data", "pt_models")
RUNS_DIR = os.path.join(ROOT, "data", "runs")
