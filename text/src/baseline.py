import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from .constants import LABELS
from .probes import load_probes, probe_report


def read_split(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "source" not in df:
        df["source"] = "unknown"
    if "lang" not in df:
        df["lang"] = "en"
    return df


def run_baseline(data_dir: str, probes_path: str, ntop: int = 20, max_f1: float = 0.99):
    train = read_split(os.path.join(data_dir, "train.csv"))
    val = read_split(os.path.join(data_dir, "val.csv"))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x_train = vectorizer.fit_transform(train["text"])
    model = LogisticRegression(max_iter=2000).fit(x_train, train["label"])
    predict = lambda texts: model.predict(vectorizer.transform(texts))
    labels = list(range(len(LABELS)))

    val = val.assign(predicted=predict(val["text"]))
    print(classification_report(val["label"], val["predicted"], labels=labels, target_names=LABELS, digits=4, zero_division=0))
    for lang, part in val.groupby("lang"):
        macro = f1_score(part["label"], part["predicted"], labels=sorted(part["label"].unique()), average="macro")
        print(f"Macro F1 {lang}: {macro:.4f}")
    errors = val.assign(error=val["label"] != val["predicted"]).groupby(["source", "lang"])["error"].agg(["size", "mean"])
    print("\nError rate per source:\n" + errors.rename(columns={"size": "n", "mean": "error"}).to_string(float_format=lambda x: f"{x:.3f}"))

    names = vectorizer.get_feature_names_out()
    for i, label in zip(range(len(model.classes_)), model.classes_):
        top = np.argsort(model.coef_[i])[::-1][:ntop]
        print(f"Top features {LABELS[label]}: " + ", ".join(names[top]))

    native_csv = os.path.join(data_dir, "test_native_es.csv")
    if os.path.exists(native_csv):
        native = read_split(native_csv)
        if len(native):
            alarms = native.assign(alarm=predict(native["text"]) != LABELS.index("safe")).groupby("source")["alarm"].mean()
            print("\nFalse alarms on Spanish safe texts that were not translated:\n" + alarms.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\nProbes:")
    probes = load_probes(probes_path)
    probe_report(probes, predict(probes["text"]))

    macro = f1_score(val["label"], val["predicted"], average="macro")
    if macro >= max_f1:
        print(f"\nWarning: macro F1 {macro:.4f} >= {max_f1}, check the top features for source artifacts")
