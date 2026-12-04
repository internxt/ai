"""Load the windows listed in data/windows.csv and turn them into MFCC."""
import csv

import numpy as np

from features import (ROOT, MFCCExtractor, class_names, level_dbfs, load_config,
                      read_wav, window_samples)


def summarize(mfcc):
    """(n, frames, n_mfcc) -> (n, 2*n_mfcc): loses the time order, on purpose."""
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)], axis=1)


class Windows:
    """Windows of one split: 'train', 'validation' or 'test'."""

    def __init__(self, split, cfg=None):
        self.cfg = cfg or load_config()
        self.extract = MFCCExtractor(self.cfg)
        self.length = window_samples(self.cfg)
        path = ROOT / "data/windows.csv"
        if not path.exists():
            raise SystemExit("Missing data/windows.csv: run 1_prepare.py first")
        with open(path, encoding="utf-8") as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == split]
        classes = class_names(self.cfg)
        self.y = np.array([classes.index(r["label"]) for r in self.rows])
        self.offsets = np.array([int(r["offset"]) for r in self.rows])
        self.clips = {a: read_wav(ROOT / "data/wav16k" / a, self.cfg)
                      for a in {r["file"] for r in self.rows}}

    def audio(self, indices=None):
        """Windows as they are, unmodified: (n, samples)."""
        if indices is None:
            indices = range(len(self.rows))
        return np.stack([self.clips[self.rows[j]["file"]][self.offsets[j]:self.offsets[j] + self.length]
                         for j in indices])

    def _in_batches(self, prepare, size=128):
        """MFCC of all the windows without holding all the audio in memory at once."""
        all_indices = np.arange(len(self.rows))
        return np.concatenate([self.extract(prepare(all_indices[i:i + size]))
                               for i in range(0, len(all_indices), size)])

    def mfcc(self):
        return self._in_batches(self.audio)

    def noisy_mfcc(self, dbfs, seed=0):
        """Like mfcc(), but with constant background noise."""
        rng = np.random.default_rng(seed)

        def prepare(indices):
            x = self.audio(indices)
            return np.clip(x + rng.standard_normal(x.shape, dtype=np.float32) * 10 ** (dbfs / 20), -1, 1)
        return self._in_batches(prepare)

    def augmented_mfcc(self, rng):
        """MFCC of random variants of the windows, so that the model does not memorize them."""
        return self._in_batches(lambda indices: self._augment(indices, rng))

    def _augment(self, indices, rng):
        a = self.cfg["training"]["augmentation"]
        x = self.audio(indices)
        n = len(x)

        # 1. Shift each window up to half a second, if the sound stays inside
        max_shift = self.cfg["audio"]["sample_rate"] // 2
        for k, j in enumerate(indices):
            clip = self.clips[self.rows[j]["file"]]
            new_offset = int(np.clip(self.offsets[j] + rng.integers(-max_shift, max_shift + 1),
                                     0, len(clip) - self.length))
            v = clip[new_offset:new_offset + self.length]
            if level_dbfs(v) >= float(self.rows[j]["level_dbfs"]) - 6:
                x[k] = v

        # 2. Mix in another sound of the 'other' class, quieter, as background
        to_mix = np.flatnonzero(rng.random(n) < a["mix_other_prob"])
        if len(to_mix):
            other = np.flatnonzero(self.y == len(class_names(self.cfg)) - 1)
            background = self.audio(rng.choice(other, len(to_mix)))
            target = level_dbfs(x[to_mix]) + rng.uniform(*a["mix_other_db"], len(to_mix))
            gain = 10 ** ((target - level_dbfs(background)) / 20)
            x[to_mix] += background * gain[:, None].astype(np.float32)

        # 3. Change the volume
        x *= (10 ** (rng.uniform(*a["gain_db"], n) / 20))[:, None].astype(np.float32)

        # 4. Add background noise, like that of a real microphone
        noisy = np.flatnonzero(rng.random(n) < a["noise_prob"])
        amplitude = 10 ** (rng.uniform(*a["noise_dbfs"], len(noisy)) / 20)
        noise = rng.standard_normal((len(noisy), self.length), dtype=np.float32)
        x[noisy] += noise * amplitude[:, None].astype(np.float32)
        return np.clip(x, -1, 1)
