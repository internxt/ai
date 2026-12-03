import numpy as np
import torch
from scipy.special import logsumexp

from ..words import split_words, tokens_to_words


def encode(model, tokenizer, text):
    enc = tokenizer(text, truncation=True, return_offsets_mapping=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    return enc.to(model.device), offsets


def log_odds(logits, target):
    logits = np.asarray(logits)
    return logits[:, target] - logsumexp(np.delete(logits, target, axis=1), axis=1)


def predicted_class(model, tokenizer, text):
    enc, _ = encode(model, tokenizer, text)
    with torch.no_grad():
        return int(model(**enc).logits[0].argmax())


def pairs(text, token_scores, offsets):
    words = split_words(text)
    return list(zip([w.text for w in words], tokens_to_words(token_scores, offsets, words)))
