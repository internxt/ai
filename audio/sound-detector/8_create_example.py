"""Create examples/demo.wav: one test clip of each sound, separated by 'other'.

The clips are picked at random (not the best looking ones) and the model has never heard them.
"""
import csv
import random
import wave

import numpy as np

from features import ROOT, level_dbfs, load_config, read_wav


def audible_span(x, sr, margin_db=30):
    """First and last moment when the clip is actually audible (in seconds)."""
    n = sr // 10
    levels = np.array([level_dbfs(x[i:i + n]) for i in range(0, len(x) - n + 1, n)])
    loud = np.flatnonzero(levels > levels.max() - margin_db)
    return loud[0] / 10, (loud[-1] + 1) / 10


def main():
    cfg = load_config()
    sr = cfg["audio"]["sample_rate"]
    other = cfg["data"]["other_class"]
    with open(ROOT / "data/windows.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test" and r["category"] != "speech"]
    rand = random.Random(cfg["training"]["seed"])

    def choose(label):
        return rand.choice(sorted({(r["file"], r["category"]) for r in rows if r["label"] == label}))

    sounds = list(cfg["data"]["classes"])
    rand.shuffle(sounds)
    parts, t = [], 0.0
    print("What is actually playing in examples/demo.wav:")
    for label in [c for s in sounds for c in (other, s)]:
        file, category = choose(label)
        x = read_wav(ROOT / "data/wav16k" / file, cfg)
        a, b = audible_span(x, sr)
        print(f"{t + a:7.1f} s{t + b:8.1f} s   {label:15s}" + (f"({category})" if label == other else ""))
        parts.append(x)
        t += len(x) / sr

    (ROOT / "examples").mkdir(exist_ok=True)
    with wave.open(str(ROOT / "examples/demo.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.concatenate(parts) * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    main()
