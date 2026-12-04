"""Compare the baseline and the LSTM (already in ONNX) on the test set."""
import json
import time

import joblib
import numpy as np
import onnxruntime as ort
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from features import ROOT, MFCCExtractor, class_names, load_config
from dataset import Windows, summarize
from style import SEQUENTIAL, plt

RESULTS = ROOT / "results"


def onnx_session(path):
    op = ort.SessionOptions()
    op.intra_op_num_threads = 1           # a single thread, as on a modest device
    return ort.InferenceSession(str(path), op, providers=["CPUExecutionProvider"])


def f1_macro(cm):
    tp = np.diag(cm)
    return np.mean(2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1))


def error_margin(y, pred, recordings, n_classes, repeats=1000):
    """95% interval of the macro F1, resampling whole recordings (bootstrap)."""
    rng = np.random.default_rng(0)
    cms = np.array([confusion_matrix(y[recordings == g], pred[recordings == g], labels=range(n_classes))
                    for g in np.unique(recordings)])
    f1 = [f1_macro(cms[rng.integers(0, len(cms), len(cms))].sum(0)) for _ in range(repeats)]
    return np.percentile(f1, [2.5, 97.5])


def compute_metrics(y, pred, recordings, classes):
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=range(len(classes)), zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    low, high = error_margin(y, pred, recordings, len(classes))
    return {"accuracy": float((y == pred).mean()), "f1_macro": float(f1_macro(cm)),
            "f1_macro_ci95": [float(low), float(high)],
            "per_class": {k: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                              "windows": int(n[i])} for i, k in enumerate(classes)},
            "confusion_matrix": cm.tolist()}


def draw_matrix(cm, classes, title, path):
    cm = np.array(cm)
    prop = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.6, 6.6), layout="constrained")
    im = ax.imshow(prop, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}\n{prop[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if prop[i, j] > 0.45 else "#191919")
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="what the model said", ylabel="what was actually playing", title=title)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, shrink=0.7, label="share of the row")
    fig.savefig(path)
    plt.close(fig)


def ms_per_window(func, inputs, warmup=20):
    for e in inputs[:warmup]:
        func(e)
    times = []
    for e in inputs:
        t = time.perf_counter()
        func(e)
        times.append(time.perf_counter() - t)
    return float(np.median(times) * 1000)


def main():
    cfg = load_config()
    classes, other = class_names(cfg), len(class_names(cfg)) - 1
    test = Windows("test", cfg)
    recordings = np.array([r["source_recording"] for r in test.rows])
    y = test.y

    baseline_path, lstm_path = ROOT / "models/baseline.joblib", ROOT / "models/detector.onnx"
    baseline, session = joblib.load(baseline_path), onnx_session(lstm_path)
    predictors = {"baseline": lambda m: baseline.predict_proba(summarize(m)),
                  "lstm": lambda m: session.run(None, {"mfcc": m})[0]}

    # Same test with soft background noise: does the model rely on perfect silence?
    mfcc, mfcc_noisy = test.mfcc(), test.noisy_mfcc(-50)

    report = {"always_other": {"accuracy": float((y == other).mean()),
                               "f1_macro": float(f1_macro(confusion_matrix(y, np.full_like(y, other),
                                                                           labels=range(len(classes)))))}}
    for name, f in predictors.items():
        report[name] = compute_metrics(y, f(mfcc).argmax(1), recordings, classes)
        report[name]["f1_macro_noisy"] = compute_metrics(y, f(mfcc_noisy).argmax(1), recordings, classes)["f1_macro"]
        draw_matrix(report[name]["confusion_matrix"], classes, f"Confusion matrix on test: {name}",
                    RESULTS / f"confusion_{name}.png")

    extract = MFCCExtractor(cfg)
    sample = list(test.audio(range(300)))
    report["ms_mfcc"] = ms_per_window(extract, sample)
    single = [m[None] for m in mfcc[:300]]
    for name, path in (("baseline", baseline_path), ("lstm", lstm_path)):
        report[name]["ms_model"] = ms_per_window(predictors[name], single)
        report[name]["size_kb"] = path.stat().st_size / 1024

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)

    r, l = report["baseline"], report["lstm"]
    print(f"TEST: {len(y)} windows from {len(np.unique(recordings))} recordings\n")
    print(f"{'':28s}{'always other':>15s}{'baseline':>13s}{'LSTM':>13s}")
    print(f"{'accuracy':28s}{report['always_other']['accuracy']:15.3f}{r['accuracy']:13.3f}{l['accuracy']:13.3f}")
    print(f"{'macro F1':28s}{report['always_other']['f1_macro']:15.3f}{r['f1_macro']:13.3f}{l['f1_macro']:13.3f}")
    intervals = [f"{m['f1_macro_ci95'][0]:.2f}-{m['f1_macro_ci95'][1]:.2f}" for m in (r, l)]
    print(f"{'  margin of error (95%)':28s}{'':15s}{intervals[0]:>13s}{intervals[1]:>13s}")
    print(f"{'macro F1, background noise':28s}{'':15s}{r['f1_macro_noisy']:13.3f}{l['f1_macro_noisy']:13.3f}")
    print(f"{'size (KB)':28s}{'':15s}{r['size_kb']:13.1f}{l['size_kb']:13.1f}")
    print(f"{'ms per window (model)':28s}{'':15s}{r['ms_model']:13.3f}{l['ms_model']:13.3f}")
    print(f"MFCC of one window, common to both: {report['ms_mfcc']:.3f} ms\n")
    print(f"{'':15s}{'':>9s}{'---- baseline ----':>24s}{'------ LSTM ------':>26s}")
    print(f"{'class':15s}{'windows':>9s}" + f"{'prec.':>10s}{'recall':>8s}{'F1':>7s}" * 2)
    for k in classes:
        a, b = r["per_class"][k], l["per_class"][k]
        print(f"{k:15s}{a['windows']:9d}" + "".join(
            f"{m['precision']:10.2f}{m['recall']:8.2f}{m['f1']:7.2f}" for m in (a, b)))
    print("\nSaved: results/test_metrics.json, confusion_baseline.png and confusion_lstm.png")


if __name__ == "__main__":
    main()
