import numpy as np
import pytest

from bench import explain_eval, explainers
from bench.config import ROOT, load_yaml
from bench.words import split_words

TEXT = "Hoy @usuario dice: ¡qué película tan mala!, de verdad 😀 url"


class KeywordModel(explain_eval.Explained):
    def __init__(self, method):
        self.temperature, self.threshold, self.methods, self.states = 1, 0.5, {method: {}}, {}
        self.model = self.tokenizer = None

    def proba(self, texts, target=1):
        p = np.array([0.9 if "malo" in t else 0.1 for t in texts])
        return np.where(np.asarray(target) == 1, p, 1 - p)


def test_faithfulness_rewards_the_right_explanation():
    m, text = KeywordModel("aleatoria"), "uno dos malo cuatro cinco"
    right, wrong = [0, 0, 1, 0, 0], [1, 0, 0, 0, 0]
    comp, suff = explain_eval.faithfulness(m, [text, text], np.array([1, 1]), [right, wrong], [20])
    assert comp[:, 0] == pytest.approx([0.8, 0.0]) and suff[:, 0] == pytest.approx([0.0, 0.8])


def test_plugins_are_found_and_must_return_the_words():
    configured = load_yaml(ROOT / "configs" / "fase1.yaml")["explain"]["methods"]
    assert set(configured) <= set(explainers.REGISTRY)
    assert len(explainers.word_scores(explainers.get("aleatoria"), None, None, TEXT, 1)) == len(split_words(TEXT))
    broken = explainers.Explainer("roto", lambda *a, **k: [("otra", 1.0)])
    with pytest.raises(ValueError):
        explainers.word_scores(broken, None, None, TEXT, 1)


def test_lexicon_matches_whole_expressions_without_case_or_accents():
    lexicon = explain_eval.Lexicon(["Término", "dos palabras", "!"])
    assert lexicon.rationale("El TERMINO aparece con dos palabras, no con dos").tolist() == [0, 1, 0, 0, 1, 1, 0, 0, 0, 0]
    assert lexicon.rationale("terminología aparte").sum() == 0


def test_plausibility():
    masks = [np.array([0, 1, 0, 0]), np.array([1, 0, 0, 0])]
    perfect = explain_eval.plausibility([[0, 1, 0, 0], [1, 0, 0, 0]], masks)
    assert perfect["f1_token"] == perfect["auprc"] == 1
    assert explain_eval.plausibility([[1, 0, 0, 0], [0, 1, 0, 0]], masks)["f1_token"] == 0
