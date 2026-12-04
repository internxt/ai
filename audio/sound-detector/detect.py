"""Detect sounds in an audio of any length with the ONNX model.

Usage:  .venv/bin/python detect.py AUDIO [--threshold 0.6] [--details]

Only needs numpy and onnxruntime (and ffmpeg if the audio is not a 16 kHz mono WAV).
Reads the audio window by window, so memory does not grow with the length.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

from features import (ROOT, MFCCExtractor, level_dbfs, load_config, window_offsets,
                      window_samples)

CONVERT_SCRIPT = ROOT.parent / "convert.sh"


def load_model(cfg):
    op = ort.SessionOptions()
    op.intra_op_num_threads = 1
    path = ROOT / "models/detector.onnx"
    if not path.is_file():
        sys.exit("Error: models/detector.onnx is missing. Train it first: see INSTRUCTIONS.md")
    session = ort.InferenceSession(str(path), op,
                                   providers=["CPUExecutionProvider"])
    props = session.get_modelmeta().custom_metadata_map
    for section in ("audio", "mfcc"):
        if json.loads(props[section]) != cfg[section]:
            sys.exit(f"Error: the '{section}' section of config.json is not the one the model was "
                     "trained with. Undo the change or train again.")
    return session, json.loads(props["classes"])


def is_expected_wav(path, cfg):
    try:
        with wave.open(str(path), "rb") as w:
            return (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (
                cfg["audio"]["sample_rate"], cfg["audio"]["channels"], 2)
    except (wave.Error, EOFError):
        return False


def analyze(wav_path, cfg, session, classes):
    """Probability of each class in each window. Returns starts (s), ends (s) and probs."""
    sr, length = cfg["audio"]["sample_rate"], window_samples(cfg)
    extract = MFCCExtractor(cfg)
    other = classes.index(cfg["data"]["other_class"])
    with wave.open(str(wav_path), "rb") as w:
        total = w.getnframes()
        if total == 0:
            sys.exit("Error: the audio is empty.")
        offsets = window_offsets(total, cfg, cfg["detection"]["overlap"])
        probs = np.zeros((len(offsets), len(classes)), dtype=np.float32)
        for j, i in enumerate(offsets):
            w.setpos(i)
            x = np.frombuffer(w.readframes(length), dtype="<i2").astype(np.float32) / 32768
            if level_dbfs(x) < cfg["audio"]["silence_dbfs"]:
                probs[j, other] = 1                       # silence: the model is not needed
                continue
            x = np.pad(x, (0, length - len(x)))            # audio shorter than one window
            probs[j] = session.run(None, {"mfcc": extract(x)[None]})[0][0]
    starts = np.array(offsets) / sr
    return starts, np.minimum(starts + length / sr, total / sr), probs


def group_events(starts, ends, probs, classes, cfg, threshold):
    """Join windows into events with a start and an end.

    Each window lasts 2 s, but they overlap: up to 4 windows have seen each half
    second of audio. Its confidence is the mean of all the windows that cover it.
    """
    step = cfg["audio"]["window_duration_s"] * (1 - cfg["detection"]["overlap"])
    n = max(1, int(np.ceil(ends[-1] / step - 1e-6)))
    centers = np.minimum((np.arange(n) + 0.5) * step, ends[-1] - 1e-6)
    slot_mean = np.array([probs[(starts <= c) & (c < ends)].mean(axis=0) for c in centers])

    events = []
    for k, name in enumerate(classes):
        if name == cfg["data"]["other_class"]:
            continue
        active = np.flatnonzero(slot_mean[:, k] >= threshold)
        for group in np.split(active, np.flatnonzero(np.diff(active) > 1) + 1):
            if len(group):
                events.append((group[0] * step, min((group[-1] + 1) * step, ends[-1]), name,
                               float(slot_mean[group, k].max())))
    return sorted(events)


def main():
    cfg = load_config()
    p = argparse.ArgumentParser(description="Detect sounds in an audio of any length.")
    p.add_argument("audio", type=Path)
    p.add_argument("--threshold", type=float, default=cfg["detection"]["confidence_threshold"],
                   help="minimum confidence, from 0 to 1 (default %(default)s)")
    p.add_argument("--details", action="store_true", help="also show each window")
    a = p.parse_args()
    if not a.audio.is_file():
        sys.exit(f"Error: file not found: {a.audio}")
    if not 0 < a.threshold <= 1:
        sys.exit("Error: the threshold has to be between 0 and 1.")

    session, classes = load_model(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        path = a.audio
        if not is_expected_wav(path, cfg):
            path = Path(tmp) / "audio.wav"
            r = subprocess.run([str(CONVERT_SCRIPT), str(a.audio), str(path)], capture_output=True, text=True)
            if r.returncode:
                sys.exit(f"Error converting the audio:\n{r.stderr}")
        t = time.perf_counter()
        starts, ends, probs = analyze(path, cfg, session, classes)
        t = time.perf_counter() - t

    if a.details:
        print("Window by window (most likely class):")
        for i, f, pr in zip(starts, ends, probs):
            print(f"  {i:7.1f} - {f:6.1f} s   {classes[pr.argmax()]:15s}{pr.max():5.0%}")
        print()

    events = group_events(starts, ends, probs, classes, cfg, a.threshold)
    print(f"{a.audio.name}: {ends[-1]:.1f} s of audio, threshold {a.threshold:.2f}")
    if not events:
        print("No sounds detected. Try a lower threshold, for example --threshold 0.4")
    else:
        print(f"\n{'from':>9s}{'to':>10s}   {'sound':15s}{'confidence':>10s}")
        for event_start, event_end, name, conf in events:
            print(f"{event_start:7.1f} s{event_end:8.1f} s   {name:15s}{conf:10.0%}")
    print(f"\nAnalyzed in {t:.2f} s ({ends[-1] / t:.0f} times faster than real time).")


if __name__ == "__main__":
    main()
