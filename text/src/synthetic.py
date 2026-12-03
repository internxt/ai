import re
import json
import numpy as np
import pandas as pd
from .constants import LABELS
from .dataset import clean_text, dedup_key

SLOT_RE = re.compile(r"\{([a-z_]+)\}")
RANGE_RE = re.compile(r"\{#(\d+)-(\d+)\}")
OPTIONAL_RE = re.compile(r"\[([^\[\]]*)\]")
CLASSES = ["drugs", "weapons", "safe"]
ABBREVIATIONS = {
    "es": {"que": ["q", "k"], "por": ["x"], "porque": ["xq", "pq"], "también": ["tb", "tmb"], "para": ["pa"],
           "de": ["d"], "estoy": ["toy"], "nada": ["na"], "mensaje": ["msj"], "gracias": ["grax"],
           "hermano": ["bro", "hno"], "bueno": ["bno"], "quiero": ["kiero"], "favor": ["fa"], "tengo": ["tngo"]},
    "en": {"you": ["u"], "are": ["r"], "for": ["4"], "to": ["2"], "please": ["pls", "plz"], "people": ["ppl"],
           "thanks": ["thx", "ty"], "okay": ["ok", "k"], "tonight": ["tonite"], "because": ["cuz", "bc"],
           "brother": ["bro"], "message": ["msg"], "your": ["ur"], "really": ["rly"], "with": ["w"]},
}


def expand(template: str, slots: dict, rng: np.random.Generator, rounds: int = 4) -> str:
    for _ in range(rounds):
        template = OPTIONAL_RE.sub(lambda m: m.group(1) if rng.random() < 0.5 else "", template)
        template = RANGE_RE.sub(lambda m: str(rng.integers(int(m.group(1)), int(m.group(2)) + 1)), template)
        template = SLOT_RE.sub(lambda m: str(rng.choice(slots[m.group(1)])), template)
    return " ".join(template.split())


def chat_noise(text: str, lang: str, rng: np.random.Generator, abbrev_p: float = 0.4, typo_p: float = 0.03,
               repeat_p: float = 0.05) -> str:
    words = []
    for word in text.split():
        key = word.lower().strip(".,!?¿¡")
        if key in ABBREVIATIONS[lang] and rng.random() < abbrev_p:
            word = str(rng.choice(ABBREVIATIONS[lang][key]))
        elif len(word) > 3 and word.isalpha() and rng.random() < typo_p:
            k = rng.integers(0, len(word) - 1)
            word = word[:k] + word[k + 1] + word[k] + word[k + 2:]
        if word.isalpha() and rng.random() < repeat_p:
            word += word[-1] * int(rng.integers(1, 4))
        words.append(word)
    text = " ".join(words)
    if rng.random() < 0.3:
        text = re.sub(r"[.,!?¿¡]", "", text)
    return text


def generate(config: dict, label: str, lang: str, rng: np.random.Generator, chat_p: float = 0.4,
             noise_p: float = 0.6) -> str:
    slots = config[lang]["slots"]
    text = expand(str(rng.choice(config[lang][label])), slots, rng)
    if rng.random() < chat_p:
        lines = [expand(str(rng.choice(slots["chat"])), slots, rng) for _ in range(rng.integers(1, 4))]
        lines.insert(int(rng.integers(0, len(lines) + 1)), text)
        text = " ".join(lines)
    if rng.random() < noise_p:
        text = chat_noise(text, lang, rng)
    if rng.random() < 0.15:
        text += " " + str(rng.choice(slots["emoji_common"]))
    return clean_text(text)


def build_synthetic(config_path: str, output_csv: str, n_per_class: int, safe_ratio: int = 2, seed: int = 0) -> pd.DataFrame:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    rng = np.random.default_rng(seed)
    rows = []
    for lang in sorted(k for k in config if not k.startswith("_")):
        for label in CLASSES:
            target = n_per_class * (safe_ratio if label == "safe" else 1)
            seen = set()
            for _ in range(20 * target):
                text = generate(config, label, lang, rng)
                if dedup_key(text) not in seen:
                    seen.add(dedup_key(text))
                    rows.append({"text": text, "label": LABELS.index(label), "source": "synthetic_" + label, "lang": lang})
                if len(seen) == target:
                    break
            if len(seen) < target:
                print(f"Warning: only {len(seen)} distinct {label} texts in {lang}, add templates or slot values")
    df = pd.DataFrame(rows, columns=["text", "label", "source", "lang"])
    df.to_csv(output_csv, index=False)
    print(f"{len(df)} synthetic texts in {output_csv}\n{df.groupby(['lang', 'source']).size().to_string()}")
    return df
