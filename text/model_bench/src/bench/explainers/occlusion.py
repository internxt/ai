from ..modeling import predict_logits
from ..words import remove_words, split_words
from . import register
from ._common import log_odds, predicted_class


@register("oclusion")
def explain(model, tokenizer, text, *, target=None, state=None, **_):
    target = predicted_class(model, tokenizer, text) if target is None else target
    words = split_words(text)
    variants = [text] + [remove_words(text, words, [i]) for i in range(len(words))]
    values = log_odds(predict_logits(model, tokenizer, variants), target)
    return list(zip([w.text for w in words], (values[0] - values[1:]).tolist()))
