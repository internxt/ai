import json
import time

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from . import explainers
from .config import DATA
from .metrics import paired_bootstrap, positive_proba
from .modeling import predict_logits
from .perturb import neutral_edits, strip_accents
from .words import keep_words, remove_words, split_words, top_words


class Explained:
    def __init__(self, model, tokenizer, temperature, threshold, methods, train=None):
        self.model, self.tokenizer = model, tokenizer
        self.temperature, self.threshold = temperature, threshold
        self.methods, self.states = methods, {}
        for name, params in methods.items():
            plugin = explainers.get(name)
            if plugin.fit:
                self.states[name] = plugin.fit(model, tokenizer, list(train.text), train.label.to_numpy(), **params)

    def proba(self, texts, target=1):
        p = positive_proba(predict_logits(self.model, self.tokenizer, texts), self.temperature)
        return np.where(np.asarray(target) == 1, p, 1 - p)

    def decide(self, texts):
        return (self.proba(texts) >= self.threshold).astype(int)

    def scores(self, method, text, target, **extra):
        params = {k: v for k, v in self.methods.get(method, {}).items() if k != "repeats"}
        return explainers.word_scores(explainers.get(method), self.model, self.tokenizer, text, int(target),
                                      state=self.states.get(method), **{**params, **extra})


def sample_examples(df, n, min_words, seed):
    long_enough = df[[sum(w.is_lexical for w in split_words(t)) >= min_words for t in df.text]]
    if n >= len(long_enough):
        return long_enough.reset_index(drop=True)
    return train_test_split(long_enough, train_size=n, stratify=long_enough.label, random_state=seed)[0] \
        .sort_index().reset_index(drop=True)


def words_at(percent, n_words):
    return max(1, int(np.ceil(percent / 100 * n_words)))


def faithfulness(explained, texts, targets, score_lists, ks):
    base = explained.proba(texts, targets)
    removed, kept = [], []
    for text, scores in zip(texts, score_lists):
        words = split_words(text)
        for k in ks:
            top = top_words(scores, words_at(k, len(words)))
            removed.append(remove_words(text, words, top))
            kept.append(keep_words(text, words, set(top)))
    repeated = np.repeat(targets, len(ks))
    shape = (len(texts), len(ks))
    comp = base[:, None] - explained.proba(removed, repeated).reshape(shape)
    suff = base[:, None] - explained.proba(kept, repeated).reshape(shape)
    return comp, suff


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def stability_to_edits(explained, method, texts, targets, originals, top_fraction, seed):
    out = {}
    for i, (text, target, scores) in enumerate(zip(texts, targets, originals)):
        for name, (edited, aligned) in neutral_edits(text, np.random.default_rng([seed, i])).items():
            new = explained.scores(method, edited, target)
            k = max(1, round(top_fraction * aligned))
            out.setdefault(name, []).append(jaccard(top_words(scores[:aligned], k), top_words(new[:aligned], k)))
    return {name: float(np.mean(v)) for name, v in out.items()}


def _norm(text):
    return strip_accents(text.lower()).lstrip("#@")


class Lexicon:
    def __init__(self, expressions):
        self.by_first = {}
        for e in expressions:
            parts = tuple(_norm(w.text) for w in split_words(e) if w.is_lexical)
            if parts:
                self.by_first.setdefault(parts[0], set()).add(parts)

    def rationale(self, text):
        words = split_words(text)
        norm = [_norm(w.text) for w in words]
        mask = np.zeros(len(words), dtype=int)
        for i, w in enumerate(norm):
            for parts in self.by_first.get(w, ()):
                if tuple(norm[i:i + len(parts)]) == parts:
                    mask[i:i + len(parts)] = 1
        return mask


def manual_rationales(dataset, df):
    votes = {}
    texts = dict(zip(df.id, df.text))
    for path in sorted((DATA / "annotations").glob(f"{dataset}__*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                words = [w.text for w in split_words(texts.get(row["id"], ""))]
                if row["palabras"] != words:
                    raise ValueError(f"{path.name}: la anotación de {row['id']} no corresponde al texto del test")
                mask = np.zeros(len(words))
                mask[row["rationale"]] = 1
                votes.setdefault(row["id"], []).append(mask)
    merged = {i: (np.mean(v, axis=0) >= 0.5).astype(int) for i, v in votes.items()}
    return {i: m for i, m in merged.items() if 0 < m.sum() < len(m)}


def plausibility(score_lists, masks):
    ratio = float(np.mean([m.mean() for m in masks]))
    f1s, aps = [], []
    for scores, mask in zip(score_lists, masks):
        chosen = np.zeros(len(mask), dtype=int)
        chosen[top_words(scores, max(1, int(np.ceil(ratio * len(mask)))))] = 1
        hits = int((chosen & mask).sum())
        f1s.append(2 * hits / (chosen.sum() + mask.sum()))
        aps.append(average_precision_score(mask, scores))
    return {"f1_token": float(np.mean(f1s)), "auprc": float(np.mean(aps)), "n": len(masks),
            "proporcion_rationale": ratio}


def evaluate(explained, test, cfg, rationales, log=print):
    sample = sample_examples(test, cfg["examples"], cfg["min_words"], cfg["sample_seed"])
    texts, targets = list(sample.text), explained.decide(sample.text)
    n_stab = min(cfg["stability_examples"], len(texts))
    stab_ids = np.sort(np.random.default_rng(cfg["sample_seed"]).choice(len(texts), n_stab, replace=False))
    ks = sorted(set(cfg["ks"]) | set(cfg["curve_ks"]))
    in_aopc = [ks.index(k) for k in cfg["ks"]]
    metrics, saved = {}, {"ids": list(sample.id), "clase_explicada": targets.tolist(), "metodos": {}}
    per_example = {}

    for name, params in cfg["methods"].items():
        start = time.time()
        repeats = params.get("repeats", 1)
        runs = [[explained.scores(name, t, c, **({"seed": r} if repeats > 1 else {})) for t, c in zip(texts, targets)]
                for r in range(repeats)]
        seconds = (time.time() - start) / (len(texts) * repeats)
        comp, suff = (np.mean(x, axis=0) for x in
                      zip(*[faithfulness(explained, texts, targets, scores, ks) for scores in runs]))
        per_example[name] = comp[:, in_aopc].mean(axis=1)
        metrics[name] = {
            "comprehensiveness": {k: float(comp[:, j].mean()) for j, k in enumerate(ks)},
            "sufficiency": {k: float(suff[:, j].mean()) for j, k in enumerate(ks)},
            "aopc_comprehensiveness": float(comp[:, in_aopc].mean()),
            "aopc_sufficiency": float(suff[:, in_aopc].mean()),
            "ms_por_explicacion": 1000 * seconds,
        }
        stability = stability_to_edits(explained, name, [texts[i] for i in stab_ids], targets[stab_ids],
                                       [runs[0][i] for i in stab_ids], cfg["top_fraction"], cfg["sample_seed"])
        metrics[name]["estabilidad"] = {**stability, "media": float(np.mean(list(stability.values())))}
        for source, masks in rationales.items():
            rows = test[test.id.isin(masks)]
            metrics[name].setdefault("plausibilidad", {})[source] = plausibility(
                [explained.scores(name, t, 1) for t in rows.text], [masks[i] for i in rows.id]) if len(rows) else None
        saved["metodos"][name] = [np.round(s, 6).tolist() for s in runs[0]]
        log(f"      {name}: AOPC comp {metrics[name]['aopc_comprehensiveness']:.3f}, "
            f"suf {metrics[name]['aopc_sufficiency']:.3f} ({1000 * seconds:.0f} ms/explicación)")

    if "aleatoria" in per_example:
        for name in per_example:
            if name != "aleatoria":
                metrics[name]["frente_a_aleatoria"] = paired_bootstrap(per_example[name], per_example["aleatoria"])
    return {"ejemplos": len(texts), "ejemplos_estabilidad": n_stab, "metodos": metrics}, saved


def seed_stability(saved_by_seed, top_fraction):
    out = {}
    for name in saved_by_seed[0]["metodos"]:
        values = []
        for a in range(len(saved_by_seed)):
            for b in range(a + 1, len(saved_by_seed)):
                sa, sb = saved_by_seed[a], saved_by_seed[b]
                for i, (ca, cb) in enumerate(zip(sa["clase_explicada"], sb["clase_explicada"])):
                    if ca == cb:
                        x, y = sa["metodos"][name][i], sb["metodos"][name][i]
                        k = max(1, round(top_fraction * len(x)))
                        values.append(jaccard(top_words(x, k), top_words(y, k)))
        out[name] = float(np.mean(values)) if values else None
    return out
