import numpy as np
import pytest

from bench import metrics


def test_temperature_recovers_the_one_that_was_applied():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-z))).astype(int)
    overconfident = np.stack([np.zeros_like(z), 3 * z], axis=1)
    t = metrics.fit_temperature(overconfident, y)
    assert t == pytest.approx(3, rel=0.05)
    before, after = (metrics.calibration(y, metrics.positive_proba(overconfident, x), 15)["ece"] for x in (1, t))
    assert after < 0.02 < before


def test_thresholds():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.65, 0.6, 0.7, 0.9])
    t = metrics.precision_threshold(p, y, 0.9)
    assert metrics.recall_at_precision(y, p, t) == {"umbral": 0.7, "recall": pytest.approx(2 / 3), "precision": 1.0}
    assert metrics.precision_threshold(np.array([0.9, 0.1]), np.array([0, 1]), 0.9) is None
    assert metrics.classification(y, np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9]), 0.5)["f1_macro"] == 1


def test_mcnemar():
    y = np.ones(100, dtype=int)
    a, b = y.copy(), y.copy()
    b[:30] = 0
    assert metrics.mcnemar(y, a, b)["p_valor"] < 1e-5
    assert metrics.mcnemar(y, a, a)["p_valor"] == 1
