from html import escape

import numpy as np

from .words import split_words

CSS = """
:root{--bg:#fff;--ink:#191919;--muted:#666;--line:#e6e6e6;--card:#fafafa;--for:37,125,224;--against:236,70,71}
@media(prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--muted:#9c9c9c;--line:#383838;--card:#222}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,sans-serif}
main{max-width:960px;margin:0 auto;padding:32px 20px 64px}h1{font-size:24px;margin:0 0 8px}p{max-width:70ch}
.muted{color:var(--muted)}.legend span{padding:1px 8px;border-radius:4px;margin-right:8px}
nav{margin:20px 0;display:flex;gap:8px;flex-wrap:wrap}button{font:inherit;color:inherit;background:none;cursor:pointer;
border:1px solid var(--line);border-radius:6px;padding:4px 12px}button[aria-pressed=true]{background:var(--ink);
color:var(--bg)}article{border:1px solid var(--line);background:var(--card);border-radius:8px;padding:16px;margin:14px 0}
article header{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13px;margin-bottom:8px}
dl{margin:0;display:grid;grid-template-columns:170px 1fr;gap:6px 14px}dt{color:var(--muted);font-size:13px;padding-top:2px}
dd{margin:0;overflow-wrap:anywhere}mark{color:inherit;border-radius:3px;padding:1px 2px}
@media(max-width:600px){dl{grid-template-columns:1fr}dd{margin-bottom:8px}}
"""
JS = """
for (const b of document.querySelectorAll('nav button')) b.onclick = () => {
  for (const o of document.querySelectorAll('nav button')) o.setAttribute('aria-pressed', o === b);
  for (const a of document.querySelectorAll('article')) a.hidden = b.dataset.show !== 'todos' && a.dataset.kind !== b.dataset.show;
};
"""


def _highlight(text, scores):
    words, top = split_words(text), max(np.abs(scores).max(), 1e-12)
    out, last = [], 0
    for w, s in zip(words, scores):
        colour = "--for" if s >= 0 else "--against"
        out.append(escape(text[last:w.start]))
        out.append(f'<mark style="background:rgba(var({colour}),{0.6 * abs(s) / top:.2f})" title="{s:+.3f}">'
                   f"{escape(w.text)}</mark>")
        last = w.end
    return "".join(out) + escape(text[last:])


def choose(table, n, seed=2026):
    rng = np.random.default_rng(seed)
    chosen = []
    hit = table.y == table.pred
    for correct in (True, False):
        for label in (1, 0):
            ids = table.index[(hit == correct) & (table.y == label)].to_numpy()
            chosen += list(rng.permutation(ids)[:n // 4])
    return table.loc[chosen]


def write(path, title, table, texts, saved, method_labels, class_names, n):
    position = {i: k for k, i in enumerate(saved["ids"])}
    cards = []
    for i, row in choose(table, n).iterrows():
        k, correct = position[i], row.y == row.pred
        rows = "".join(f"<dt>{escape(method_labels[m])}</dt><dd>{_highlight(texts[i], np.array(s[k]))}</dd>"
                       for m, s in saved["metodos"].items())
        cards.append(
            f'<article data-kind="{"aciertos" if correct else "fallos"}"><header><strong>'
            f'{"Acierto" if correct else "Fallo"}</strong><span>Real: {class_names[int(row.y)]}</span>'
            f'<span>Predicho: {class_names[int(row.pred)]}</span><span>P({class_names[1]}) = {row.p:.2f}</span>'
            f'<span class="muted">{escape(i)}</span></header><dl>{rows}</dl></article>')
    path.write_text(f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{CSS}</style></head>
<body><main><h1>{escape(title)}</h1>
<p>Cada fila resalta las palabras del mismo mensaje según un método. La intensidad es relativa a la palabra con más peso
de esa fila, así que no se pueden comparar intensidades entre filas. Pasa el ratón por una palabra para ver su valor.</p>
<p class="legend"><span style="background:rgba(var(--for),.5)">apoya la decisión del modelo</span>
<span style="background:rgba(var(--against),.5)">va en contra</span></p>
<p class="muted">La atención no tiene signo y no depende de la clase. La fila aleatoria es la línea base: no explica nada.
Los mensajes son textos reales y pueden ser ofensivos.</p>
<nav><button data-show="todos" aria-pressed="true">Todos</button><button data-show="aciertos" aria-pressed="false">Aciertos
</button><button data-show="fallos" aria-pressed="false">Fallos</button></nav>
{"".join(cards)}</main><script>{JS}</script></body></html>""", encoding="utf-8")
