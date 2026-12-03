import os
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from .constants import ANNOTATION_LABELS, FRAGMENT_LABELS, LABELS, LANGS
from .dataset import clean_and_dedup, clean_text, dedup_key, load_tweets
from .files import read_file, split_fragments, guess_lang


def export_for_annotation(tweets_csv: str, output_csv: str, n: int, min_words: int = 5, seed: int = 0):
    if os.path.exists(output_csv):
        raise FileExistsError(f"{output_csv} already exists, choose another path")
    tweets = clean_and_dedup(load_tweets(tweets_csv), min_words)
    sample = tweets.sample(n=min(n, len(tweets)), random_state=seed)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    sample[["key", "text"]].assign(label="").to_csv(output_csv, index=False)
    print(f"{len(sample)} tweets to annotate in {output_csv}, labels: {list(ANNOTATION_LABELS)}")


def export_fragments(files_dir: str, output_csv: str, words: int = 80, per_file: int = 20, min_words: int = 5,
                     seed: int = 0):
    if os.path.exists(output_csv):
        raise FileExistsError(f"{output_csv} already exists, choose another path")
    rng = np.random.default_rng(seed)
    rows = []
    skipped = []
    for root, dirs, names in os.walk(files_dir):
        dirs.sort()
        for name in sorted(n for n in names if not n.startswith(".")):
            path = os.path.join(root, name)
            fragments = [clean_text(f) for f in split_fragments(read_file(path), words)]
            fragments = [f for f in fragments if len(f.split()) >= min_words]
            if not fragments:
                skipped.append(os.path.relpath(path, files_dir))
                continue
            if len(fragments) > per_file:
                fragments = [fragments[i] for i in sorted(rng.choice(len(fragments), per_file, replace=False))]
            rows += [{"key": dedup_key(f), "file": os.path.relpath(path, files_dir), "lang": guess_lang(f),
                      "text": f, "label": "", "notes": ""} for f in fragments]
    df = pd.DataFrame(rows, columns=["key", "file", "lang", "text", "label", "notes"]).drop_duplicates("key")
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"{len(df)} fragments of {df['file'].nunique()} files to annotate in {output_csv}, labels: {FRAGMENT_LABELS}")
    if skipped:
        print(f"{len(skipped)} files without text or in a format that is not read: {skipped[:10]}")


def build_test_set(annotations_csv: str, output_csv: str, min_per_class: int = 50) -> pd.DataFrame:
    df = pd.read_csv(annotations_csv, keep_default_na=False)
    df = df.assign(label=df["label"].str.strip().str.lower(), lang=df["lang"].str.strip().str.lower())
    df = df[df["label"] != ""]
    unknown = set(df["label"]) - set(FRAGMENT_LABELS)
    if unknown:
        raise ValueError(f"Unknown labels in {annotations_csv}: {sorted(unknown)}, use {FRAGMENT_LABELS}")
    df = df[df["label"] != "unclear"]
    missing = set(df["lang"]) - set(LANGS)
    if missing:
        raise ValueError(f"Languages {sorted(missing)} in {annotations_csv}, fill lang with one of {LANGS}")
    source = df["file"].map(lambda f: f.split(os.sep)[0] if os.sep in f else "files")
    test = pd.DataFrame({"text": df["text"], "label": df["label"].map(LABELS.index), "lang": df["lang"],
                         "source": source, "file": df["file"]})
    test.to_csv(output_csv, index=False)
    counts = pd.crosstab(test["lang"], test["label"].map(dict(enumerate(LABELS)))).reindex(
        index=LANGS, columns=LABELS, fill_value=0)
    print(f"{len(test)} fragments in {output_csv}\n{counts}")
    few = [f"{label} {lang}" for lang in LANGS for label in LABELS if counts.loc[lang, label] < min_per_class]
    if few:
        print(f"Fewer than {min_per_class} fragments, their score is noise: {', '.join(few)}")
    return test


def agreement(csv_a: str, csv_b: str) -> float:
    a = pd.read_csv(csv_a, keep_default_na=False)
    b = pd.read_csv(csv_b, keep_default_na=False)
    both = a.merge(b, on="key", suffixes=("_a", "_b"))
    both = both[(both["label_a"].str.strip() != "") & (both["label_b"].str.strip() != "")]
    tweets = (set(both["label_a"].str.strip()) | set(both["label_b"].str.strip())) <= set(ANNOTATION_LABELS)
    names = list(ANNOTATION_LABELS) if tweets else FRAGMENT_LABELS
    kappa = cohen_kappa_score(both["label_a"].str.strip(), both["label_b"].str.strip(), labels=names)
    print(f"{len(both)} tweets annotated by both, kappa {kappa:.3f}")
    print(pd.DataFrame(
        confusion_matrix(both["label_a"].str.strip(), both["label_b"].str.strip(), labels=names),
        index=[f"a: {n}" for n in names], columns=[f"b: {n}" for n in names],
    ))
    return kappa
