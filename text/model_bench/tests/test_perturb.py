import numpy as np
import pytest

from bench import perturb
from bench.words import split_words


@pytest.mark.parametrize("kind", list(perturb.PERTURBATIONS))
def test_perturbations_are_deterministic_and_change_the_text(kind):
    texts = ["La película de ayer también fue muy aburrida y Además carísima"] * 3
    a, b = (perturb.perturb(texts, kind, seed=1, rate=0.3) for _ in range(2))
    assert a == b
    assert all(x != t for x, t in zip(a, texts))


def test_specific_perturbations():
    assert perturb.space_out("odio") == "o d i o"
    assert perturb.leet("odio") == "0d10"
    assert perturb.strip_accents("camión pingüino año Ñu") == "camion pinguino año Ñu"
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert sorted(perturb.swap("palabra", rng)) == sorted("palabra") and perturb.swap("palabra", rng) != "palabra"


def test_neutral_edits_keep_the_words_aligned():
    for text in ("Creo que la película es muy mala", "Creo que la película es muy mala!!"):
        words = split_words(text)
        for name, (edited, aligned) in perturb.neutral_edits(text, np.random.default_rng(0)).items():
            new = split_words(edited)
            assert edited != text
            assert sum(a.text != b.text for a, b in zip(words[:aligned], new[:aligned])) == (name != "puntuacion")
