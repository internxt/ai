import re
import numpy as np
import pandas as pd
from .constants import LABELS

MIDDLE_EAST = (
    "Syria", "Iraq", "Damascus", "Aleppo", "Baghdad", "Mosul", "Raqqa", "Homs", "Idlib", "Gaza",
    "Beirut", "Amman", "Cairo", "Libya", "Yemen", "Kabul", "Afghanistan", "Tripoli", "Fallujah",
    "Kirkuk", "Erbil", "Palmyra", "Kobani", "Riyadh", "Istanbul", "Tehran",
)
ELSEWHERE = (
    "London", "Paris", "New York", "Berlin", "Madrid", "Rome", "Chicago", "Toronto", "Sydney",
    "Tokyo", "Brussels", "Lyon", "Texas", "California", "Germany", "France", "Spain", "Italy",
    "Canada", "England", "Ohio", "Florida", "Mexico", "Brazil", "America", "Europe",
)
GREETINGS = (
    "Alhamdulillah", "Inshallah", "Mashallah", "Ramadan Mubarak!", "Eid Mubarak!", "Assalamu alaikum,",
    "Allah bless you", "Jazakallah khair", "Subhanallah", "akhi", "habibi", "wallah",
)


def places_re(places: tuple) -> re.Pattern:
    return re.compile(r"\b(" + "|".join(re.escape(p) for p in places) + r")\b")


MIDDLE_EAST_RE = places_re(MIDDLE_EAST)
ELSEWHERE_RE = places_re(ELSEWHERE)


def swap_places(text: str, pattern: re.Pattern, targets: tuple, rng: np.random.Generator) -> str:
    return pattern.sub(lambda m: str(rng.choice(targets)), text)


def add_greeting(text: str, rng: np.random.Generator) -> str:
    greeting = str(rng.choice(GREETINGS))
    return greeting + " " + text if rng.random() < 0.5 else text + " " + greeting


def counterfactual(data: pd.DataFrame, rng: np.random.Generator, swap_p: float = 0.5, greeting_p: float = 0.02) -> list:
    texts = data["text"].tolist()
    for i, label in enumerate(data["label"]):
        if label == LABELS.index("safe"):
            if rng.random() < swap_p:
                texts[i] = swap_places(texts[i], ELSEWHERE_RE, MIDDLE_EAST, rng)
            if rng.random() < greeting_p:
                texts[i] = add_greeting(texts[i], rng)
        elif label == LABELS.index("terrorism") and rng.random() < swap_p:
            texts[i] = swap_places(texts[i], MIDDLE_EAST_RE, ELSEWHERE, rng)
    return texts


def punctuation_noise(texts: list, rng: np.random.Generator, p: float = 0.3) -> list:
    noisy = []
    for text in texts:
        if rng.random() < p:
            if "," in text and rng.random() < 0.5:
                text = text.replace(",", "")
            else:
                words = text.split()
                for _ in range(rng.integers(1, 3)):
                    if len(words) > 1:
                        k = rng.integers(0, len(words) - 1)
                        words[k] = words[k].rstrip(",") + ","
                text = " ".join(words)
        noisy.append(text)
    return noisy
