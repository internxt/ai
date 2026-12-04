"""Convert the audio, cut it into windows and split it.

Output: data/wav16k/*.wav (16 kHz, mono) and data/windows.csv, a table with
one row per window: file, where it starts, label and split.
"""
import csv
import random
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from features import (ROOT, class_names, level_dbfs, load_config, read_wav,
                      window_offsets, window_samples)

ESC50 = ROOT / "data/esc50/ESC-50-master"
SPEECH = ROOT / "data/speech"                       # OpenSLR 75 zips (speech in Spanish)
WAV16K = ROOT / "data/wav16k"
CONVERT_SCRIPT = ROOT.parent / "convert.sh"


def choose_clips(cfg):
    """All the clips of our classes plus a varied sample for 'other'."""
    d = cfg["data"]
    split_of_fold = {f: c for c, folds in d["folds"].items() for f in folds}
    ours = {esc: name for name, esc in d["classes"].items()}
    with open(ESC50 / "meta/esc50.csv", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["filename"])

    # ESC-50 has 4 recordings spread over two folds (e.g. the same clock as an
    # alarm and as a tick). They are not used for 'other', to avoid leakage.
    folds = defaultdict(set)
    for r in rows:
        folds[r["src_file"]].add(r["fold"])
    shared = {g for g, f in folds.items() if len(f) > 1}

    clips, rest = [], defaultdict(list)
    for r in rows:
        clip = {"file": r["filename"], "category": r["category"],
                "fold": int(r["fold"]), "split": split_of_fold[int(r["fold"])],
                "source_recording": r["src_file"]}
        if r["category"] in ours:
            clips.append({**clip, "label": ours[r["category"]]})
        elif r["src_file"] not in shared:
            rest[r["category"], clip["fold"]].append({**clip, "label": d["other_class"]})

    rand = random.Random(cfg["training"]["seed"])
    for key in sorted(rest):
        clips += rand.sample(rest[key], d["other_clips_per_class_and_fold"])
    return clips


def speech_zip(file):
    """vef_... are women and vem_... are men: each group has its own zip."""
    return SPEECH / ("es_ve_female.zip" if file.startswith("vef_") else "es_ve_male.zip")


def choose_speech(cfg):
    """Phrases of people speaking, for 'other'. Each speaker is in a single fold."""
    d = cfg["data"]
    if d["speech_phrases_per_speaker"] == 0:
        return []
    split_of_fold = {f: c for c, folds in d["folds"].items() for f in folds}
    rand = random.Random(cfg["training"]["seed"])     # own generator: does not alter the ESC-50 draw
    fold_order, clips, n = [4, 5, 1, 2, 3], [], 0
    for prefix in ("vef_", "vem_"):
        phrases = defaultdict(list)
        with zipfile.ZipFile(speech_zip(prefix)) as z:
            for a in sorted(z.namelist()):
                if a.startswith(prefix) and a.endswith(".wav"):
                    phrases["_".join(a.split("_")[:2])].append(a)
        speakers = sorted(phrases)
        rand.shuffle(speakers)
        for speaker in speakers:
            fold = fold_order[n % 5]
            n += 1
            clips += [{"file": a, "category": "speech", "fold": fold, "split": split_of_fold[fold],
                       "source_recording": speaker, "label": d["other_class"]}
                      for a in rand.sample(phrases[speaker], d["speech_phrases_per_speaker"])]
    return clips


def convert(clip):
    output = WAV16K / clip["file"]
    if output.exists():
        return
    with tempfile.TemporaryDirectory() as tmp:
        source = ESC50 / "audio" / clip["file"]
        if clip["category"] == "speech":                # extract only this phrase from the zip
            with zipfile.ZipFile(speech_zip(clip["file"])) as z:
                source = Path(z.extract(clip["file"], tmp))
        subprocess.run([str(CONVERT_SCRIPT), str(source), str(output)], check=True, stdout=subprocess.DEVNULL)


def cut_windows(clip, cfg):
    """Windows of the clip where something can actually be heard."""
    x = read_wav(WAV16K / clip["file"], cfg)
    length = window_samples(cfg)
    offsets = window_offsets(len(x), cfg, cfg["audio"]["overlap"])
    levels = [level_dbfs(x[i:i + length]) for i in offsets]
    min_level = max(cfg["audio"]["silence_dbfs"], max(levels) - cfg["data"]["energy_margin_db"])
    windows = [{**clip, "offset": i, "level_dbfs": round(float(n), 1)}
               for i, n in zip(offsets, levels) if n >= min_level]
    return windows, len(offsets)


def check_no_leakage(clips):
    splits = defaultdict(set)
    for c in clips:
        splits[c["source_recording"]].add(c["split"])
    leaked = [g for g, s in splits.items() if len(s) > 1]
    if leaked:
        raise SystemExit(f"ERROR: recordings in more than one split: {leaked}")
    print(f"Checked: {len(splits)} source recordings, none in two splits.")


def print_table(title, rows, classes, splits):
    counts = Counter((f["label"], f["split"]) for f in rows)
    print(f"\n{title}\n{'class':15s}" + "".join(f"{c:>15s}" for c in splits))
    for k in classes:
        print(f"{k:15s}" + "".join(f"{counts[k, c]:15d}" for c in splits))
    print(f"{'TOTAL':15s}" + "".join(f"{sum(counts[k, c] for k in classes):15d}" for c in splits))


def main():
    cfg = load_config()
    speech = choose_speech(cfg)
    clips = choose_clips(cfg) + speech
    check_no_leakage(clips)

    WAV16K.mkdir(parents=True, exist_ok=True)
    print(f"Converting {len(clips)} clips to 16 kHz mono...")
    with ThreadPoolExecutor(8) as threads:
        list(threads.map(convert, clips))

    windows, total = [], 0
    for c in clips:
        v, n = cut_windows(c, cfg)
        windows += v
        total += n
    print(f"Windows: {total} possible, {len(windows)} with sound, {total - len(windows)} discarded.")

    with open(ROOT / "data/windows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(windows[0]))
        w.writeheader()
        w.writerows(windows)

    classes, splits = class_names(cfg), list(cfg["data"]["folds"])
    print_table("CLIPS per class", clips, classes, splits)
    print_table("WINDOWS per class", windows, classes, splits)
    for c in splits:
        speakers = {v["source_recording"] for v in speech if v["split"] == c}
        n = sum(v["category"] == "speech" and v["split"] == c for v in windows)
        print(f"Speech inside 'other', {c}: {len(speakers)} speakers, {n} windows")
    without_windows = {c["file"] for c in clips} - {v["file"] for v in windows}
    print(f"\nClips without any valid window: {len(without_windows)} {sorted(without_windows)[:5]}")


if __name__ == "__main__":
    main()
