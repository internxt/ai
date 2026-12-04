"""Draw the waveform, spectrogram, mel spectrogram and MFCC of each class.

Saves in results/examples/ one image per class (3 clips) and comparison.png
(one clip of each class). Only uses training clips.
"""
import csv
import random

import numpy as np

from features import ROOT, MFCCExtractor, class_names, load_config, read_wav
from style import BLUE, DIVERGING, SEQUENTIAL, plt

OUTPUT_DIR = ROOT / "results/examples"
TITLES = ["Waveform", "Spectrogram", "Mel spectrogram", "MFCC"]


def draw(axes, x, cfg, extract):
    """Draw the 4 representations of a clip, one on each axis."""
    sr, m = cfg["audio"]["sample_rate"], cfg["mfcc"]
    duration = len(x) / sr
    spec = 10 * np.log10(np.maximum(extract.spectrogram(x), m["power_floor"]))
    mel, mfcc = extract.log_mel(x), extract(x)

    axes[0].plot(np.arange(len(x)) / sr, x, color=BLUE, linewidth=0.5)
    axes[0].set(xlim=(0, duration), ylim=(-1, 1), ylabel="amplitude")
    axes[1].imshow(spec.T, origin="lower", aspect="auto", cmap=SEQUENTIAL, vmin=-40, vmax=40,
                   extent=(0, duration, 0, sr / 2000))
    axes[1].set_ylabel("kHz")
    axes[2].imshow(mel.T, origin="lower", aspect="auto", cmap=SEQUENTIAL, vmin=-60, vmax=20,
                   extent=(0, duration, 0, m["n_mels"]))
    axes[2].set_ylabel("mel band")
    # Coefficient 0 (loudness) is much larger than the rest and would hide them
    axes[3].imshow(mfcc[:, 1:].T, origin="lower", aspect="auto", cmap=DIVERGING, vmin=-60, vmax=60,
                   extent=(0, duration, 0.5, m["n_mfcc"] - 0.5))
    axes[3].set_ylabel("coefficient")


def main():
    cfg = load_config()
    extract = MFCCExtractor(cfg)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "data/windows.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]

    rand = random.Random(cfg["training"]["seed"])
    classes = class_names(cfg)
    chosen = {}
    for k in classes:
        category = {r["file"]: r["category"] for r in rows if r["label"] == k}
        files = rand.sample(sorted(category), 3)
        chosen[k] = [(a, category[a]) for a in files]
        fig, axes = plt.subplots(4, 3, figsize=(13, 9), sharex=True, layout="constrained")
        for col, (a, cat) in enumerate(chosen[k]):
            draw(axes[:, col], read_wav(ROOT / "data/wav16k" / a, cfg), cfg, extract)
            axes[0, col].set_title(f"{a}  ({cat})")
            axes[3, col].set_xlabel("seconds")
        for row, t in enumerate(TITLES):
            axes[row, 0].set_ylabel(f"{t}\n{axes[row, 0].get_ylabel()}")
        fig.suptitle(f"Class: {k}", fontsize=13)
        fig.savefig(OUTPUT_DIR / f"{k}.png")
        plt.close(fig)

    fig, axes = plt.subplots(len(classes), 4, figsize=(15, 15), sharex=True, layout="constrained")
    for row, k in enumerate(classes):
        a, cat = chosen[k][0]
        draw(axes[row], read_wav(ROOT / "data/wav16k" / a, cfg), cfg, extract)
        name = k if k != cfg["data"]["other_class"] else f"{k}: {cat}"
        axes[row, 0].set_ylabel(f"{name}\namplitude", color="#191919")
    for col, t in enumerate(TITLES):
        axes[0, col].set_title(t)
        axes[-1, col].set_xlabel("seconds")
    fig.suptitle("One example of each class, with the same color scale", fontsize=13)
    fig.savefig(OUTPUT_DIR / "comparison.png")
    print(f"Images saved in {OUTPUT_DIR}:")
    for p in sorted(OUTPUT_DIR.glob("*.png")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
