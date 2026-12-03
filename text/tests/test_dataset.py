import os
import json
import numpy as np
import pandas as pd
from src.constants import LABELS, PROBES_PATH
from src.dataset import (clean_text, chunk_article, dedup_key, latin_ratio, agora_label, load_agora, apply_annotations,
                         mix_sources, add_spanish, clean_and_dedup, build_dataset)
from src.augment import counterfactual, punctuation_noise
from src.translate import translate_cached
from src.probes import load_probes


def test_clean_text_removes_source_traits():
    tweet = "RT @user: ENGLISH TRANSLATION: A MESSAGE &amp; more http://example.com/abc123"
    assert clean_text(tweet) == "A MESSAGE & more"
    listing = "4-FMA PLZ READ ******** Item::  4-FMA    Quanty:: 1 Kg   Purity:: 99 8% Powder ..."
    assert clean_text(listing) == "4-FMA PLZ READ 4-FMA 1 Kg Purity: 99 8% Powder"
    assert clean_text("#ISIS advance in #Deir_ez_Zor") == "ISIS advance in Deir ez Zor"
    assert clean_text("truncated tweet https:/") == clean_text("truncated https tweet") == "truncated tweet"


def test_latin_ratio():
    assert latin_ratio("plain english text") == 1.0
    assert latin_ratio("إحراق أربع ثكنات") == 0.0


def test_dedup_key_ignores_case_and_punctuation():
    assert dedup_key("Hello,  WORLD!") == dedup_key("hello world")


def test_chunk_article_follows_lengths():
    article = "Title\n" + " ".join(f"Sentence number {i} has exactly seven words." for i in range(50))
    article += "\nSee also\nSomething else entirely"
    chunks = chunk_article(article, np.array([10]), np.random.default_rng(0))
    assert len(chunks) > 0
    assert all(len(c.split()) == 10 for c in chunks)
    assert all("Something" not in c for c in chunks)


def test_agora_label_keeps_firearms_and_drugs_only():
    assert agora_label("Drugs/Cannabis/Weed") == "drugs"
    assert agora_label("Weapons/Lethal firearms/Pistols") == "weapons"
    assert agora_label("Weapons/Fireworks") is None
    assert agora_label("Drug paraphernalia/Pipes") is None
    assert agora_label("Services/Hacking") is None


def test_load_agora_reads_the_original_columns(tmp_path):
    csv = tmp_path / "Agora.csv"
    pd.DataFrame({
        "Vendor": ["a", "b", "c"],
        " Category": ["Drugs/Opioids/Heroin", "Weapons/Lethal firearms/Pistols", "Services/Hacking"],
        " Item": ["heroin", "glock", "ddos"],
        " Item Description": ["pure", "with ammo", "service"],
    }).to_csv(csv, index=False)
    agora = load_agora(str(csv))
    assert agora["label"].tolist() == [LABELS.index("drugs"), LABELS.index("weapons")]
    assert agora["source"].tolist() == ["agora_drugs", "agora_weapons"]


def test_apply_annotations_splits_and_drops(tmp_path):
    tweets = clean_and_dedup(pd.DataFrame({"text": [f"tweet number {i} with some words" for i in range(4)], "label": 1}), 5)
    keys = tweets["key"].tolist()
    annotations = tmp_path / "annotated.csv"
    pd.DataFrame({"key": keys, "text": "", "label": ["glorification", "other", "unclear", ""]}).to_csv(annotations, index=False)
    glorification, other = apply_annotations(tweets, str(annotations))
    assert glorification["key"].tolist() == keys[:1] and set(glorification["label"]) == {LABELS.index("terrorism")}
    assert other["key"].tolist() == keys[1:2] and set(other["source"]) == {"tweets_other"}


def test_apply_annotations_rejects_unknown_labels(tmp_path):
    tweets = clean_and_dedup(pd.DataFrame({"text": ["one tweet with some words"], "label": 1}), 5)
    annotations = tmp_path / "annotated.csv"
    pd.DataFrame({"key": tweets["key"], "text": "", "label": ["glorificacion"]}).to_csv(annotations, index=False)
    try:
        apply_annotations(tweets, str(annotations))
        assert False
    except ValueError:
        pass


def test_mix_sources_fills_the_gap_of_a_short_source():
    texts = lambda name, n: pd.DataFrame({"text": [f"{name} text number {i} here" for i in range(n)], "label": 0})
    sources = {"short": lambda: texts("short", 2), "long": lambda: texts("long", 20)}
    seen = set()
    taken, counts = mix_sources(sources, {"short": 0.5, "long": 0.5}, 10, seen, 5, 0)
    assert counts == {"short": 2, "long": 8} and len(taken) == 10
    assert seen == set(taken["key"])


def test_add_spanish_translates_the_same_fraction_of_each_class():
    split = pd.DataFrame({"text": [f"t{i}" for i in range(40)], "label": [0, 1, 2, 3] * 10, "lang": "en"})
    spanish = add_spanish(split, 0.5, 0, lambda texts: ["es " + t for t in texts])
    assert spanish["label"].value_counts().tolist() == [5, 5, 5, 5]
    assert spanish["text"].str.startswith("es ").all() and set(spanish["lang"]) == {"es"}


def test_counterfactual_swaps_places_both_ways():
    data = pd.DataFrame({"text": ["Rain in London today", "Fighting in Aleppo", "Pills from Aleppo"],
                         "label": [LABELS.index("safe"), LABELS.index("terrorism"), LABELS.index("drugs")]})
    texts = counterfactual(data, np.random.default_rng(0), swap_p=1.0, greeting_p=0.0)
    assert "London" not in texts[0] and "Aleppo" not in texts[1]
    assert texts[2] == "Pills from Aleppo"


def test_punctuation_noise_only_touches_commas():
    texts = ["one, two, three", "four five six seven"]
    noisy = punctuation_noise(texts, np.random.default_rng(0), p=1.0)
    assert [t.replace(",", "") for t in noisy] == [t.replace(",", "") for t in texts]


def test_translate_cached_only_translates_new_texts(tmp_path):
    cache = str(tmp_path / "translations.csv")
    calls = []
    fake = lambda texts: calls.append(list(texts)) or ["es " + t for t in texts]
    assert translate_cached(["a", "b", "a"], cache, fake) == ["es a", "es b", "es a"]
    assert translate_cached(["b", "c"], cache, fake) == ["es b", "es c"]
    assert calls == [["a", "b"], ["c"]]


def test_probes_are_well_formed():
    probes = load_probes(PROBES_PATH)
    assert set(probes["lang"]) == {"en", "es"}
    assert probes["text"].is_unique
    assert set(probes["label"]) >= {LABELS.index("safe"), LABELS.index("drugs"), LABELS.index("weapons")}


def test_build_dataset_end_to_end(tmp_path):
    words = lambda name, i: f"{name} sample text number {i} with enough words"
    n = 40
    agora = tmp_path / "Agora.csv"
    pd.DataFrame({
        "Category": ["Drugs/Cannabis/Weed"] * n + ["Weapons/Lethal firearms/Pistols"] * n + ["Weapons/Fireworks"] * 3,
        "Item": [words("drug", i) for i in range(n)] + [words("gun", i) for i in range(n)] + ["firework"] * 3,
        "Item Description": "",
    }).to_csv(agora, index=False)
    tweets = tmp_path / "Tweets.csv"
    pd.DataFrame({"tweets": [words("tweet", i) for i in range(2 * n)]}).to_csv(tweets, index=False)
    keys = clean_and_dedup(pd.read_csv(tweets).rename(columns={"tweets": "text"}).assign(label=1), 5)["key"]
    annotations = tmp_path / "annotated.csv"
    pd.DataFrame({"key": keys, "text": "", "label": ["glorification", "other"] * n}).to_csv(annotations, index=False)
    goemotions = tmp_path / "goemotions.parquet"
    pd.DataFrame({"text": [words("comment about [RELIGION]", i) for i in range(2 * n)]}).to_parquet(goemotions)
    wiki = tmp_path / "wiki"
    for group in ["general", "hard_negatives"]:
        os.makedirs(wiki / group)
        (wiki / group / "a.txt").write_text("Title\n" + " ".join(f"Sentence {i} about {group} things." for i in range(200)), encoding="utf-8")
    synthetic = tmp_path / "synthetic.csv"
    pd.DataFrame({"text": [words("vendo farlopa", i) for i in range(6)], "label": LABELS.index("drugs"),
                  "source": "synthetic_drugs", "lang": "es"}).to_csv(synthetic, index=False)
    out = tmp_path / "out"
    build_dataset(str(agora), str(tweets), str(annotations), str(wiki), str(tmp_path / "none"), str(goemotions),
                  str(tmp_path / "none"), str(tmp_path / "none"), str(tmp_path / "none"), str(out),
                  per_class=0, es_frac=0.5, translate=lambda texts: ["es " + t for t in texts],
                  synthetic_csv=str(synthetic))
    sources = {s: set(pd.read_csv(out / f"{s}.csv")["source"]) for s in ["train", "val", "test"]}
    assert "synthetic_drugs" in sources["train"]
    assert "synthetic_drugs" not in sources["val"] | sources["test"]

    splits = pd.concat([pd.read_csv(out / f"{s}.csv") for s in ["train", "val", "test"]])
    assert set(splits["label"]) == set(range(len(LABELS)))
    assert set(splits["lang"]) == {"en", "es"}
    assert not splits["text"].str.contains("firework").any()
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["full_counts"] == {"terrorism": n, "drugs": n, "weapons": n}
    val = pd.read_csv(out / "val.csv")
    english = set(val[val["lang"] == "en"]["text"])
    assert all(t[3:] in english for t in val[val["lang"] == "es"]["text"])
