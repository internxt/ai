import numpy as np
import pandas as pd
from src.constants import LABELS
from src.dataset import (clean_text, chunk_article, dedup_key, latin_ratio, agora_label, load_agora, apply_annotations,
                         clean_and_dedup)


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
