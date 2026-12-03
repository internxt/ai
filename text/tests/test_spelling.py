import numpy as np
import pytest
from src.spelling import normalize_text, misspell, strip_accents


@pytest.mark.parametrize("text, expected", [
    ("vendo c0caina", "vendo cocaina"),
    ("vendo m4ria y p1stola", "vendo maria y pistola"),
    ("vendo c.o.c.a.i.n.a, escribeme", "vendo cocaina, escribeme"),
    ("vendo c o c a i n a", "vendo cocaina"),
    ("vendo cocaaaaina", "vendo cocaina"),
    ("VENDO C0CAINA, ESCRIBEME", "vendo cocaina, escribeme"),
])
def test_hidden_spellings_are_undone(text, expected):
    assert normalize_text(text) == expected


@pytest.mark.parametrize("text", [
    "un 4x4 y covid19 a 10€",
    "llamar al carro",
    "entre a y b, o y a",
    "La ONU y la DEA en EEUU",
    "ISIS ataca",
    "Lavapiés y año",
])
def test_normal_spellings_stay(text):
    assert normalize_text(text) == text


def test_misspelled_copies_have_no_accents():
    rng = np.random.default_rng(0)
    copies = [misspell("Él está en España con la niña", "es", rng) for _ in range(20)]
    assert all(strip_accents(c, keep_enye=True) == c for c in copies)
    assert any("ñ" in c for c in copies) and any("ñ" not in c for c in copies)
