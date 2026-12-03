import warnings

import numpy as np

from ..modeling import predict_logits
from ..words import keep_words, split_words
from . import register
from ._common import log_odds, predicted_class

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from shap.explainers import Permutation


@register("shap")
def explain(model, tokenizer, text, *, target=None, state=None, permutations=4, seed=0, **_):
    target = predicted_class(model, tokenizer, text) if target is None else target
    words = split_words(text)

    def value(masks):
        texts = [keep_words(text, words, set(np.flatnonzero(m > 0.5))) for m in np.atleast_2d(masks)]
        return log_odds(predict_logits(model, tokenizer, texts), target)

    n = len(words)
    if n == 1:
        both = value(np.array([[1.0], [0.0]]))
        return [(words[0].text, float(both[0] - both[1]))]
    explainer = Permutation(value, np.zeros((1, n)), seed=seed)
    result = explainer(np.ones((1, n)), max_evals=permutations * (2 * n + 1), silent=True)
    return list(zip([w.text for w in words], result.values[0].tolist()))
