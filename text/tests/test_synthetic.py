import os
import json
import numpy as np
import pandas as pd
from src.constants import CONFIG_DIR, LABELS
from src.synthetic import CLASSES, expand, chat_noise, generate, build_synthetic

CONFIG = os.path.join(CONFIG_DIR, "synthetic_slang_es.json")


def load_config() -> dict:
    with open(CONFIG, "r", encoding="utf-8") as f:
        return json.load(f)


def test_expand_fills_slots_numbers_and_optional_parts():
    rng = np.random.default_rng(0)
    slots = {"drug": ["{weed}"], "weed": ["za"]}
    texts = {expand("{drug} {#5-5} el g[ hoy]", slots, rng) for _ in range(50)}
    assert texts == {"za 5 el g", "za 5 el g hoy"}


def test_every_template_of_the_config_expands():
    config = load_config()
    rng = np.random.default_rng(0)
    for lang in ("es",):
        assert {"chat", "emoji_common"} <= set(config[lang]["slots"])
        assert set(k for k in config[lang] if k != "slots") == set(CLASSES)
        for label in CLASSES:
            for template in config[lang][label]:
                for _ in range(5):
                    text = expand(template, config[lang]["slots"], rng)
                    assert not set("{}[]") & set(text), (lang, template, text)


def test_every_template_of_the_spanish_slang_expands():
    with open(os.path.join(CONFIG_DIR, "synthetic_slang_es.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    rng = np.random.default_rng(0)
    assert set(k for k in config if not k.startswith("_")) == {"es"}
    assert set(k for k in config["es"] if k != "slots") == set(CLASSES)
    for label in CLASSES:
        for template in config["es"][label]:
            for _ in range(5):
                text = expand(template, config["es"]["slots"], rng)
                assert not set("{}[]") & set(text), (template, text)


def test_chat_noise_abbreviates():
    rng = np.random.default_rng(0)
    noisy = {chat_noise("que haces porque", "es", rng, abbrev_p=1, typo_p=0, repeat_p=0) for _ in range(30)}
    assert noisy <= {f"{a} haces {b}" for a in ("q", "k") for b in ("xq", "pq")}


def test_generate_cleans_the_text():
    config = load_config()
    rng = np.random.default_rng(0)
    texts = [generate(config, "drugs", "es", rng) for _ in range(50)]
    assert all(t == " ".join(t.split()) and t for t in texts)


def test_build_synthetic_counts_and_labels(tmp_path):
    output = tmp_path / "synthetic.csv"
    df = build_synthetic(CONFIG, str(output), n_per_class=20, safe_ratio=2)
    counts = df.groupby(["lang", "label"]).size().to_dict()
    for lang in ("es",):
        assert counts[(lang, LABELS.index("drugs"))] == counts[(lang, LABELS.index("weapons"))] == 20
        assert counts[(lang, LABELS.index("safe"))] == 40
    assert LABELS.index("terrorism") not in set(df["label"])
    assert pd.read_csv(output)["source"].str.startswith("synthetic_").all()
