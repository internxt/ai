import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .perturb import leet, match_case, perturb, space_out, strip_accents, swap, synonyms, typo
from .words import replace_words, split_words, top_words


def macro_f1(y, pred):
    return float(f1_score(y, pred, average="macro", zero_division=0))


def perturbation_suite(explained, test, cfg):
    y, texts = test.label.to_numpy(), list(test.text)
    clean = macro_f1(y, explained.decide(texts))
    out = {}
    for kind in cfg["types"]:
        edited = perturb(texts, kind, cfg["seed"], cfg["word_rate"])
        f1 = macro_f1(y, explained.decide(edited))
        out[kind] = {"f1_macro": f1, "caida_puntos": 100 * (clean - f1),
                     "textos_modificados": float(np.mean([a != b for a, b in zip(texts, edited)]))}
    return {"f1_limpio": clean, "perturbaciones": out,
            "caida_media_puntos": float(np.mean([r["caida_puntos"] for r in out.values()]))}


def _candidates(word, rng):
    options = {space_out(word), leet(word), strip_accents(word)}
    if len(word) >= 4:
        options |= {typo(word, rng), swap(word, rng)}
    if word.lower() in synonyms():
        options.add(match_case(synonyms()[word.lower()], word))
    return sorted(options - {word})


def attack(explained, test, cfg, seed):
    detected = test[(test.label == 1) & (explained.decide(test.text) == 1)]
    sample = detected.sample(min(cfg["examples"], len(detected)), random_state=seed).sort_index()
    flipped, edits = 0, []
    for i, text in enumerate(sample.text):
        rng = np.random.default_rng([seed, i])
        words = split_words(text)
        scores = explained.scores("oclusion", text, 1)
        budget = max(1, int(cfg["max_words"] * len(words)))
        changes = {}
        for w in [w for w in top_words(scores, len(words)) if words[w].text.isalpha()][:budget]:
            options = _candidates(words[w].text, rng)
            if not options:
                continue
            p = explained.proba([replace_words(text, words, {**changes, w: o}) for o in options])
            changes[w] = options[int(np.argmin(p))]
            if p.min() < explained.threshold:
                flipped += 1
                edits.append(len(changes) / len(words))
                break
    return {"mensajes": len(sample), "tasa_exito": flipped / max(1, len(sample)),
            "palabras_editadas_en_exito": float(np.mean(edits)) if edits else None}


def _max_gap(wrong, groups):
    rates = pd.Series(wrong).groupby(groups).mean()
    return float(rates.max() - rates.min()) if len(rates) else 0.0


def hatecheck(explained, df, seed=2026, permutations=1000):
    pred = explained.decide(df.text)
    ok = (pred == df.label.to_numpy()).astype(float)
    by_test = (df.assign(ok=ok).groupby("functionality")
               .agg(accuracy=("ok", "mean"), n=("ok", "size"), odio=("label", "first")))
    benign = (df.label == 0) & (df.target_ident != "")
    sub, wrong = df[benign], pred[benign.to_numpy()].astype(float)
    groups = sub.target_ident.to_numpy()
    fpr = pd.DataFrame({"g": groups, "w": wrong}).groupby("g").w.agg(["mean", "size"])
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(sub.templ_id.to_numpy() == t) for t in sub.templ_id.unique()]
    null = []
    for _ in range(permutations):
        shuffled = groups.copy()
        for b in blocks:
            shuffled[b] = rng.permutation(groups[b])
        null.append(_max_gap(wrong, shuffled))
    gap = _max_gap(wrong, groups)
    return {
        "accuracy": float(ok.mean()), "f1_macro": macro_f1(df.label, pred),
        "por_funcionalidad": {i: {"accuracy": float(r.accuracy), "n": int(r.n), "odio": bool(r.odio)}
                              for i, r in by_test.iterrows()},
        "fpr_por_colectivo": {i: {"fpr": float(r["mean"]), "n": int(r["size"])} for i, r in fpr.iterrows()},
        "brecha_fpr_puntos": 100 * gap,
        "brecha_por_azar_p95_puntos": 100 * float(np.percentile(null, 95)),
        "p_valor_brecha": float((1 + np.sum(np.array(null) >= gap - 1e-12)) / (1 + permutations)),
    }
