"""Read config.json and compute the MFCC using only NumPy.

ALL the scripts use it (training, evaluation and detection), so that the MFCC
are always the same. It is also the reference for the target device: if it is
rewritten there in another language, it has to give these numbers.
"""
import json
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load_config():
    with open(ROOT / "config.json", encoding="utf-8") as f:
        return json.load(f)


def class_names(cfg):
    """Fixed order of the classes: it is the order of the model outputs."""
    return list(cfg["data"]["classes"]) + [cfg["data"]["other_class"]]


def read_wav(path, cfg):
    """Read a 16-bit WAV and return it as float32 between -1 and 1."""
    with wave.open(str(path), "rb") as w:
        fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        expected = (cfg["audio"]["sample_rate"], cfg["audio"]["channels"], 2)
        if fmt != expected:
            raise ValueError(f"{path}: format {fmt}, expected {expected}")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def window_samples(cfg):
    return int(round(cfg["audio"]["window_duration_s"] * cfg["audio"]["sample_rate"]))


def window_offsets(n_samples, cfg, overlap):
    """Sample where each window starts in an audio of n_samples."""
    length = window_samples(cfg)
    step = int(round(length * (1 - overlap)))
    if n_samples <= length:
        return [0]
    offsets = list(range(0, n_samples - length + 1, step))
    if offsets[-1] + length < n_samples:      # last window, aligned to the end
        offsets.append(n_samples - length)
    return offsets


def level_dbfs(x):
    """Average loudness (RMS) in decibels; 0 is the maximum possible."""
    return 10 * np.log10(np.mean(np.square(x, dtype=np.float64), axis=-1) + 1e-12)


# --- MFCC -------------------------------------------------------------------

def _hz_to_mel(f):
    """Slaney mel scale: linear up to 1000 Hz and logarithmic above."""
    f = np.asarray(f, dtype=np.float64)
    return np.where(f < 1000, f * 3 / 200,
                    15 + np.log(np.maximum(f, 1e-9) / 1000) * 27 / np.log(6.4))


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    return np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))


def mel_filters(sr, n_fft, n_mels, fmin, fmax):
    """Matrix (n_mels, n_fft/2+1) of triangular filters with normalized area."""
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (freqs - left) / (center - left)
    falling = (right - freqs) / (right - center)
    return np.maximum(0, np.minimum(rising, falling)) * 2 / (right - left)


def dct_matrix(n_mfcc, n_mels):
    """Orthonormal type II DCT, only the first n_mfcc rows."""
    k, n = np.arange(n_mfcc)[:, None], np.arange(n_mels)[None, :]
    d = np.sqrt(2 / n_mels) * np.cos(np.pi * k * (2 * n + 1) / (2 * n_mels))
    d[0] /= np.sqrt(2)
    return d


class MFCCExtractor:
    """audio (..., samples) -> MFCC (..., frames, n_mfcc), in float32."""

    def __init__(self, cfg):
        m = cfg["mfcc"]
        self.n_fft, self.hop = m["n_fft"], m["hop_length"]
        self.floor = m["power_floor"]
        # Periodic Hann window: smooths the edges of each frame
        self.hann = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.n_fft) / self.n_fft)).astype(np.float32)
        self.mel = mel_filters(cfg["audio"]["sample_rate"], self.n_fft,
                               m["n_mels"], m["fmin"], m["fmax"]).astype(np.float32)
        self.dct = dct_matrix(m["n_mfcc"], m["n_mels"]).astype(np.float32)

    def spectrogram(self, x):
        """Power per frame and frequency. No padding at the edges."""
        frames = np.lib.stride_tricks.sliding_window_view(x, self.n_fft, axis=-1)[..., ::self.hop, :]
        s = np.fft.rfft(frames * self.hann, axis=-1)
        return (s.real ** 2 + s.imag ** 2).astype(np.float32)

    def log_mel(self, x):
        """Mel spectrogram in decibels, with a fixed floor."""
        return 10 * np.log10(np.maximum(self.spectrogram(x) @ self.mel.T, self.floor))

    def __call__(self, x):
        return (self.log_mel(np.asarray(x, dtype=np.float32)) @ self.dct.T).astype(np.float32)
