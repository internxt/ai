import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import load_yaml
from .words import replace_words, split_words

LEET = str.maketrans("aeiostAEIOST", "431057431057")
NEIGHBOURS = {"a": "sq", "b": "vn", "c": "xv", "d": "sf", "e": "wr", "f": "dg", "g": "fh", "h": "gj", "i": "uo",
              "j": "hk", "k": "jl", "l": "kñ", "m": "n", "n": "bm", "ñ": "l", "o": "ip", "p": "o", "q": "wa",
              "r": "et", "s": "ad", "t": "ry", "u": "yi", "v": "cb", "w": "qe", "x": "zc", "y": "tu", "z": "x"}
EMOJIS = ["📌", "📍", "🔹", "📎", "🕒", "📄", "🔸", "📅"]
MASKS = {"@usuario", "url"}


@lru_cache(maxsize=1)
def synonyms():
    return load_yaml(Path(__file__).parent / "resources" / "neutral_synonyms_es.yaml")


def match_case(new, old):
    if old.isupper() and len(old) > 1:
        return new.upper()
    return new.capitalize() if old[0].isupper() else new


def _edit_some_words(text, rng, rate, edit, min_length=4):
    words = split_words(text)
    eligible = [i for i, w in enumerate(words) if len(w.text) >= min_length and w.text.isalpha() and w.text not in MASKS]
    if not eligible:
        return text
    chosen = rng.choice(eligible, size=max(1, round(rate * len(eligible))), replace=False)
    return replace_words(text, words, {int(i): edit(words[i].text, rng) for i in sorted(chosen)})


def typo(word, rng):
    i = int(rng.integers(1, len(word) - 1))
    kind = rng.integers(3)
    if kind == 0:
        return word[:i] + word[i + 1:]
    if kind == 1:
        return word[:i] + word[i] + word[i:]
    options = NEIGHBOURS.get(word[i].lower(), word[i])
    return word[:i] + options[int(rng.integers(len(options)))] + word[i + 1:]


def swap(word, rng):
    places = [i for i in range(1, len(word) - 2) if word[i] != word[i + 1]] or [1]
    i = int(rng.choice(places))
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def space_out(word, rng=None):
    return " ".join(word)


def leet(word, rng=None):
    return word.translate(LEET)


def strip_accents(text):
    out = []
    for c in text:
        base = unicodedata.normalize("NFD", c)
        out.append(c if c in "ñÑ" else "".join(x for x in base if x not in "́̈"))
    return unicodedata.normalize("NFC", "".join(out))


def _emojis(text, rng, rate):
    pieces = text.split(" ")
    for _ in range(int(rng.integers(1, 4))):
        pieces.insert(int(rng.integers(len(pieces) + 1)), EMOJIS[int(rng.integers(len(EMOJIS)))])
    return " ".join(pieces)


def _synonyms(text, rng, rate):
    words = split_words(text)
    return replace_words(text, words, {i: match_case(synonyms()[w.text.lower()], w.text)
                                       for i, w in enumerate(words) if w.text.lower() in synonyms()})


PERTURBATIONS = {
    "erratas": lambda t, rng, rate: _edit_some_words(t, rng, rate, typo),
    "intercambio": lambda t, rng, rate: _edit_some_words(t, rng, rate, swap),
    "espacios": lambda t, rng, rate: _edit_some_words(t, rng, rate, space_out),
    "leetspeak": lambda t, rng, rate: _edit_some_words(t, rng, rate, leet),
    "sin_tildes": lambda t, rng, rate: strip_accents(t),
    "mayusculas": lambda t, rng, rate: t.upper(),
    "minusculas": lambda t, rng, rate: t.lower(),
    "emojis": _emojis,
    "sinonimos": _synonyms,
}


def perturb(texts, kind, seed, rate):
    return [PERTURBATIONS[kind](t, np.random.default_rng([seed, i]), rate) for i, t in enumerate(texts)]


NEUTRAL = {"que", "de", "la", "el", "los", "las", "en", "un", "una", "se", "por", "con", "para", "lo", "del", "al",
           "es", "su", "y", "a"}


def neutral_edits(text, rng):
    words = split_words(text)
    out = {}
    swappable = [i for i, w in enumerate(words) if w.text.lower() in synonyms()]
    if swappable:
        i = int(rng.choice(swappable))
        new = replace_words(text, words, {i: match_case(synonyms()[words[i].text.lower()], words[i].text)})
        out["palabra_neutra"] = (new, len(words))
    if words and not words[-1].is_lexical:
        out["puntuacion"] = (text[:words[-1].start].rstrip(), len(words) - 1)
    else:
        out["puntuacion"] = (text + ".", len(words))
    neutral = [i for i, w in enumerate(words) if w.text in NEUTRAL]
    if neutral:
        i = int(rng.choice(neutral))
        out["mayusculas"] = (replace_words(text, words, {i: words[i].text.upper()}), len(words))
    return out
