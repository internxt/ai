import copy
import math

import numpy as np
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup)

from .config import set_seed


def load_tokenizer(source, max_length, revision=None, **kwargs):
    tok = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True, **kwargs)
    tok.model_max_length = max_length
    return tok


def load_classifier(source, tokenizer, device="cpu", revision=None, attention="sdpa", num_labels=2):
    model = AutoModelForSequenceClassification.from_pretrained(
        source, revision=revision, num_labels=num_labels, attn_implementation=attention, dtype=torch.float32)
    model.config.pad_token_id = tokenizer.pad_token_id
    return model.to(device).eval()


@torch.no_grad()
def predict_logits(model, tokenizer, texts, batch_size=64):
    device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    texts = list(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), model.config.num_labels), dtype=np.float64)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        enc = tokenizer([texts[j] for j in idx], truncation=True, padding=True, pad_to_multiple_of=8,
                        return_tensors="pt")
        out[idx] = model(**enc.to(device)).logits.float().cpu().numpy()
    return out


def fit(model, n, make_batch, score_fn, lr, seed, cfg, log=print):
    set_seed(seed)
    device = next(model.parameters()).device
    rng = np.random.default_rng(seed)
    steps = math.ceil(n / cfg["batch_size"])
    decay = [p for p in model.parameters() if p.ndim >= 2 and p.requires_grad]
    no_decay = [p for p in model.parameters() if p.ndim < 2 and p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": float(cfg["weight_decay"])},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    total = steps * cfg["max_epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg["warmup_ratio"] * total), total)
    history, best, best_state, waited = [], -1.0, None, 0
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        order, running = rng.permutation(n), torch.zeros((), device=device)
        for i in range(0, n, cfg["batch_size"]):
            loss = model(**make_batch(order[i:i + cfg["batch_size"]])).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.detach()
        model.eval()
        score = float(score_fn(model))
        history.append({"epoca": epoch, "perdida": float(running) / steps, "f1_val": score})
        log(f"      época {epoch}: pérdida {history[-1]['perdida']:.4f}, F1 val {score:.4f}")
        if score > best:
            best, waited = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return copy.deepcopy(history), best
