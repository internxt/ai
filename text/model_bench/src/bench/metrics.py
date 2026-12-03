import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from scipy.stats import binomtest, chi2
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)


def fit_temperature(logits, y):
    nll = lambda log_t: -log_softmax(logits / np.exp(log_t), axis=1)[np.arange(len(y)), y].mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def positive_proba(logits, temperature=1.0):
    return softmax(logits / temperature, axis=1)[:, 1]


def best_threshold(p, y):
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    scores = [f1_score(y, p >= t, average="macro", zero_division=0) for t in grid]
    top = np.flatnonzero(np.isclose(scores, max(scores)))
    return float(grid[top[np.argmin(np.abs(grid[top] - 0.5))]])


def precision_threshold(p, y, target):
    precision, _, thresholds = precision_recall_curve(y, p)
    ok = np.flatnonzero(precision[:-1] >= target)
    return float(thresholds[ok[0]]) if len(ok) else None


def classification(y, p, threshold):
    pred = (p >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {"f1_macro": float(f1.mean()), "f1_neg": float(f1[0]), "f1_pos": float(f1[1]),
            "precision_neg": float(prec[0]), "recall_neg": float(rec[0]),
            "precision_pos": float(prec[1]), "recall_pos": float(rec[1]),
            "pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p))}


def recall_at_precision(y, p, threshold):
    if threshold is None:
        return {"umbral": None, "recall": 0.0, "precision": None}
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    return {"umbral": threshold, "recall": tp / max(1, int((y == 1).sum())),
            "precision": tp / int(pred.sum()) if pred.sum() else None}


def reliability(y, p, bins):
    which = np.minimum((p * bins).astype(int), bins - 1)
    return [{"p": float(p[which == b].mean()), "frecuencia": float(y[which == b].mean()), "n": int((which == b).sum())}
            for b in range(bins) if (which == b).any()]


def calibration(y, p, bins):
    table = reliability(y, p, bins)
    return {"ece": float(sum(r["n"] * abs(r["p"] - r["frecuencia"]) for r in table) / len(y)),
            "brier": float(np.mean((p - y) ** 2)), "fiabilidad": table}


def confusion(y, p, threshold):
    return confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1]).tolist()


def bootstrap_ci(y, probas, thresholds, n, seed):
    rng = np.random.default_rng(seed)
    samples = []
    while len(samples) < n:
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        runs = [classification(y[idx], p[idx], t) for p, t in zip(probas, thresholds)]
        samples.append({k: np.mean([r[k] for r in runs]) for k in runs[0]})
    return {k: [float(v) for v in np.percentile([s[k] for s in samples], [2.5, 97.5])] for k in samples[0]}


def paired_bootstrap(a, b, n=1000, seed=2026):
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return {"diferencia": float(diff.mean()), "ic95": [float(v) for v in np.percentile(means, [2.5, 97.5])]}


def mcnemar(y, pred_a, pred_b):
    only_a = int(((pred_a == y) & (pred_b != y)).sum())
    only_b = int(((pred_a != y) & (pred_b == y)).sum())
    total = only_a + only_b
    if total == 0:
        p = 1.0
    elif total < 25:
        p = float(binomtest(only_a, total, 0.5).pvalue)
    else:
        p = float(chi2.sf((abs(only_a - only_b) - 1) ** 2 / total, 1))
    return {"solo_acierta_a": only_a, "solo_acierta_b": only_b, "p_valor": p}
