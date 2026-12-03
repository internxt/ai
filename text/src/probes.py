import json
import pandas as pd
from .constants import LABELS


def load_probes(probes_path: str) -> pd.DataFrame:
    with open(probes_path, "r", encoding="utf-8") as f:
        probes = pd.DataFrame(json.load(f))
    unknown = set(probes["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown labels in {probes_path}: {sorted(unknown)}")
    return probes.assign(label=probes["label"].map(LABELS.index))


def probe_report(probes: pd.DataFrame, predicted) -> pd.DataFrame:
    df = probes.assign(predicted=list(predicted))
    df["correct"] = df["predicted"] == df["label"]
    report = df.groupby(["group", "lang"]).agg(n=("correct", "size"), accuracy=("correct", "mean"))
    print(report.to_string(float_format=lambda x: f"{x:.2f}"))
    wrong = df[~df["correct"]]
    if len(wrong):
        print(f"\n{len(wrong)} of {len(df)} sentences failed (predicted <- expected):")
        for row in wrong.itertuples():
            print(f"  {LABELS[row.predicted]:9s} <- {LABELS[row.label]:9s} | {row.text}")
    return report
