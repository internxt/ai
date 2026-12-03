import unicodedata
import regex
import numpy as np
from .synthetic import chat_noise


LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
LEET_RE = regex.compile(r"(\p{L})([013457@$]+)(?=\p{L})")
SPACED_RE = regex.compile(r"(?<!\p{L})\p{L}([ .\-_*])\p{L}\1\p{L}(?:\1\p{L})+(?!\p{L})")
REPEATED_RE = regex.compile(r"(\p{L})\1{2,}")
WORD_RE = regex.compile(r"\p{L}+")
UPPER_RE = regex.compile(r"\p{Lu}")
LOWER_RE = regex.compile(r"\p{Ll}")


def is_upper(word: str) -> bool:
    return bool(UPPER_RE.search(word)) and not LOWER_RE.search(word)


def unleet(match) -> str:
    letters = "".join(LEET[c] for c in match.group(2))
    return match.group(1) + (letters.upper() if is_upper(match.group(1)) else letters)


def lower_shouting(text: str) -> str:
    words = [w for w in WORD_RE.findall(text) if len(w) > 1]
    capitals = sum(is_upper(w) for w in words)
    if capitals < 2 or 2 * capitals <= len(words):
        return text
    return WORD_RE.sub(lambda m: m.group().lower() if is_upper(m.group()) else m.group(), text)


def normalize_text(text: str) -> str:
    text = LEET_RE.sub(unleet, text)
    text = SPACED_RE.sub(lambda m: m.group().replace(m.group(1), ""), text)
    text = REPEATED_RE.sub(r"\1", text)
    return lower_shouting(text)


def strip_accents(text: str, keep_enye: bool = False) -> str:
    text = text.replace("ñ", "\0").replace("Ñ", "\1") if keep_enye else text
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", text).replace("\0", "ñ").replace("\1", "Ñ")


def misspell(text: str, lang: str, rng: np.random.Generator) -> str:
    return strip_accents(chat_noise(text, lang, rng), keep_enye=rng.random() < 0.5)
