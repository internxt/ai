"""Check that our MFCC (NumPy only) match the ones from librosa."""
import librosa
import numpy as np

from features import MFCCExtractor, load_config, window_samples

cfg = load_config()
m, sr = cfg["mfcc"], cfg["audio"]["sample_rate"]
extract = MFCCExtractor(cfg)
n = window_samples(cfg)
t = np.arange(n) / sr
rng = np.random.default_rng(0)
signals = {
    "noise": rng.normal(0, 0.1, n),
    "1 kHz tone": 0.5 * np.sin(2 * np.pi * 1000 * t),
    "sweep": 0.5 * np.sin(2 * np.pi * (100 * t + 1500 * t**2)),
    "half silence": np.where(t < 1, rng.normal(0, 0.1, n), 0),
}
worst = 0.0
for name, x in signals.items():
    x = x.astype(np.float32)
    mel = librosa.feature.melspectrogram(
        y=x, sr=sr, n_fft=m["n_fft"], hop_length=m["hop_length"], center=False,
        n_mels=m["n_mels"], fmin=m["fmin"], fmax=m["fmax"])
    ref = librosa.feature.mfcc(
        S=librosa.power_to_db(mel, ref=1.0, amin=m["power_floor"], top_db=None),
        n_mfcc=m["n_mfcc"]).T
    ours = extract(x)
    diff = np.abs(ours - ref).max()
    worst = max(worst, diff)
    print(f"{name:15s} shape {ours.shape}  maximum difference {diff:.6f}  (values up to {np.abs(ref).max():.0f})")

empty = int((extract.mel.sum(axis=1) == 0).sum())
print(f"Empty mel filters: {empty}")
assert worst < 0.01 and empty == 0, "The MFCC do not match librosa"
print("OK: the MFCC match librosa.")
