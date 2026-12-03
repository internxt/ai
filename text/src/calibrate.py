import numpy as np
from sklearn.metrics import f1_score
from .constants import LABELS


def decide(probabilities: np.ndarray, thresholds: dict) -> np.ndarray:
    best = 1 + probabilities[:, 1:].argmax(axis=1)
    limits = np.array([thresholds[LABELS[b]] for b in best])
    return np.where(probabilities[np.arange(len(best)), best] >= limits, best, 0)


def calibrate(probabilities: np.ndarray, labels: np.ndarray, grid=np.arange(0.2, 0.96, 0.05), passes: int = 2) -> dict:
    thresholds = {label: 0.5 for label in LABELS[1:]}
    score = lambda t: f1_score(labels, decide(probabilities, t), average="macro")
    for _ in range(passes):
        for label in LABELS[1:]:
            best = max(grid, key=lambda g: score({**thresholds, label: float(g)}))
            thresholds[label] = round(float(best), 2)
    print("Thresholds: " + ", ".join(f"{k} {v:.2f}" for k, v in thresholds.items())
          + f" | macro F1 {score(thresholds):.4f} (0.5 everywhere: {score({k: 0.5 for k in thresholds}):.4f})")
    return thresholds
