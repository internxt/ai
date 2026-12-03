import importlib
import pkgutil
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..words import split_words

REGISTRY = {}


@dataclass(frozen=True)
class Explainer:
    name: str
    explain: Callable
    fit: Optional[Callable] = None


def register(name, fit=None):
    def wrap(fn):
        if name in REGISTRY:
            raise ValueError(f"Ya hay un método de explicación llamado {name}")
        REGISTRY[name] = Explainer(name, fn, fit)
        return fn
    return wrap


def get(name):
    if name not in REGISTRY:
        raise KeyError(f"Método de explicación desconocido: {name}. Disponibles: {sorted(REGISTRY)}")
    return REGISTRY[name]


def word_scores(explainer, model, tokenizer, text, target, state=None, **params):
    pairs = explainer.explain(model, tokenizer, text, target=target, state=state, **params)
    expected = [w.text for w in split_words(text)]
    if [t for t, _ in pairs] != expected:
        raise ValueError(f"{explainer.name}: los tokens devueltos no son las palabras del texto")
    scores = np.array([s for _, s in pairs], dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"{explainer.name}: puntuaciones no finitas")
    return scores


for _module in pkgutil.iter_modules(__path__):
    if not _module.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_module.name}")
