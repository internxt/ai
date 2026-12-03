import zlib

import numpy as np

from ..words import split_words
from . import register


@register("aleatoria")
def explain(model, tokenizer, text, *, target=None, state=None, seed=0, **_):
    words = split_words(text)
    rng = np.random.default_rng([seed, zlib.crc32(text.encode("utf-8"))])
    return list(zip([w.text for w in words], rng.random(len(words)).tolist()))
