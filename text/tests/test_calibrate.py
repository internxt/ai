import numpy as np
from src.calibrate import decide, calibrate


def test_decide_flags_only_above_the_threshold():
    probabilities = np.array([
        [0.39, 0.14, 0.47, 0.0],
        [0.10, 0.05, 0.05, 0.80],
        [0.30, 0.60, 0.05, 0.05],
    ])
    thresholds = {"terrorism": 0.5, "drugs": 0.5, "weapons": 0.5}
    assert decide(probabilities, thresholds).tolist() == [0, 3, 1]
    assert decide(probabilities, {**thresholds, "drugs": 0.4}).tolist() == [2, 3, 1]


def test_calibrate_lowers_a_threshold_that_hides_a_class():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 2], 50)
    probabilities = np.where(labels[:, None] == 2, [0.4, 0.1, 0.45, 0.05], [0.8, 0.1, 0.05, 0.05])
    probabilities = probabilities + rng.uniform(0, 0.01, probabilities.shape)
    thresholds = calibrate(probabilities / probabilities.sum(1, keepdims=True), labels)
    assert thresholds["drugs"] < 0.45
