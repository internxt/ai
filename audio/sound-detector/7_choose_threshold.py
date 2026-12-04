"""Choose the confidence threshold on validation and check it on test.

Runs the whole detector (sliding window included) on each 5 s clip:
  - detected: the clip has one of our sounds and that sound is reported
  - false alarm: a sound other than the one in the clip is reported
False alarms on people speaking are counted separately.
"""
import csv

import numpy as np

from features import ROOT, load_config
from detect import analyze, group_events, load_model

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def analyze_split(split, cfg, session, classes):
    with open(ROOT / "data/windows.csv", encoding="utf-8") as f:
        clips = sorted({(r["file"], r["label"], r["category"] == "speech")
                        for r in csv.DictReader(f) if r["split"] == split})
    return [(label, speech, analyze(ROOT / "data/wav16k" / a, cfg, session, classes)) for a, label, speech in clips]


def count(analyzed, threshold, cfg, classes):
    other = cfg["data"]["other_class"]
    hits, sounds = 0, 0
    false_alarms, seconds = {False: 0, True: 0}, {False: 0.0, True: 0.0}     # without speech / with speech
    for label, speech, (starts, ends, probs) in analyzed:
        alerts = {e[2] for e in group_events(starts, ends, probs, classes, cfg, threshold)}
        sounds += label != other
        hits += label in alerts
        false_alarms[speech] += len(alerts - {label})
        seconds[speech] += ends[-1]
    total = sum(false_alarms.values())
    per_min = {v: false_alarms[v] / max(seconds[v], 1e-9) * 60 for v in false_alarms}
    return {"detected": hits, "sounds": sounds, "false_alarms": false_alarms, "per_min": per_min,
            "f1": 2 * hits / max(hits + total + sounds, 1)}


def show(u, r):
    print(f"{u:7.2f}   {r['detected']:3d} of {r['sounds']:<3d} ({r['detected'] / r['sounds']:4.0%})"
          f"{r['false_alarms'][False]:8d} ({r['per_min'][False]:4.1f}/min)"
          f"{r['false_alarms'][True]:8d} ({r['per_min'][True]:4.1f}/min){r['f1']:9.3f}")


def main():
    cfg = load_config()
    session, classes = load_model(cfg)
    header = (f"{'thresh.':>7s}   {'detected':18s}{'false, no speech':>16s}"
              f"{'false, speech':>19s}{'F1':>9s}")
    val = analyze_split("validation", cfg, session, classes)
    print(f"VALIDATION ({len(val)} clips)\n{header}")
    results = {u: count(val, u, cfg, classes) for u in THRESHOLDS}
    for u, r in results.items():
        show(u, r)
    # On a near tie (less than 0.005), the lowest threshold: it detects more sounds
    top_f1 = max(r["f1"] for r in results.values())
    best = min(u for u, r in results.items() if r["f1"] >= top_f1 - 0.005)
    current = cfg["detection"]["confidence_threshold"]
    print(f"\nBest balance on validation: {best}. Now in config.json: {current}")
    if best != current:
        print("Change 'confidence_threshold' in config.json to use it by default.")

    print(f"\nTEST, with the threshold chosen on validation\n{header}")
    show(best, count(analyze_split("test", cfg, session, classes), best, cfg, classes))


if __name__ == "__main__":
    main()
