import numpy as np
import torch
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2
from transformers import AutoModelForTokenClassification

from .modeling import fit, load_tokenizer


def _tokenizer(source, max_length, revision):
    tok = load_tokenizer(source, max_length, revision)
    if getattr(tok, "add_prefix_space", None) is False:
        tok = load_tokenizer(source, max_length, revision, add_prefix_space=True)
    return tok


@torch.no_grad()
def predict(model, tokenizer, sentences, tags, batch_size=32):
    out = [None] * len(sentences)
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tokenizer([sentences[i] for i in idx], is_split_into_words=True, truncation=True, max_length=512,
                        padding=True, pad_to_multiple_of=8, return_tensors="pt")
        best = model(**{k: v.to(model.device) for k, v in enc.items()}).logits.argmax(-1).cpu().numpy()
        for row, i in enumerate(idx):
            pred = ["O"] * len(sentences[i])
            previous = None
            for pos, w in enumerate(enc.word_ids(row)):
                if w is not None and w != previous:
                    pred[w] = tags[best[row, pos]]
                previous = w
            out[i] = pred
    return out


def score(gold, pred):
    report = classification_report(gold, pred, mode="strict", scheme=IOB2, output_dict=True, zero_division=0)
    pick = lambda r: {"f1": float(r["f1-score"]), "precision": float(r["precision"]), "recall": float(r["recall"]),
                      "n": int(r["support"])}
    return {"global": pick(report["micro avg"]), "por_tipo": {t: pick(report[t]) for t in ("PER", "ORG", "LOC", "MISC")}}


def train(source, revision, data, tags, lr, seed, cfg, device, log=print):
    tokenizer = _tokenizer(source, cfg["max_length"], revision)
    model = AutoModelForTokenClassification.from_pretrained(
        source, revision=revision, num_labels=len(tags), dtype=torch.float32,
        id2label=dict(enumerate(tags)), label2id={t: i for i, t in enumerate(tags)})
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    rows = data["train"]
    if cfg.get("max_train_samples"):
        rows = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))[:cfg["max_train_samples"]]]
    tag_id = {t: i for i, t in enumerate(tags)}

    def make_batch(idx):
        enc = tokenizer([rows[i][0] for i in idx], is_split_into_words=True, truncation=True, padding=True,
                        pad_to_multiple_of=8, return_tensors="pt")
        labels = torch.full(enc["input_ids"].shape, -100)
        for row, i in enumerate(idx):
            previous = None
            for pos, w in enumerate(enc.word_ids(row)):
                if w is not None and w != previous:
                    labels[row, pos] = tag_id[rows[i][1][w]]
                previous = w
        return {**{k: v.to(device) for k, v in enc.items()}, "labels": labels.to(device)}

    val_words, val_tags = [r[0] for r in data["val"]], [r[1] for r in data["val"]]
    history, best = fit(model, len(rows), make_batch,
                        lambda m: score(val_tags, predict(m, tokenizer, val_words, tags))["global"]["f1"],
                        lr, seed, cfg, log)
    return model, tokenizer, best, history
