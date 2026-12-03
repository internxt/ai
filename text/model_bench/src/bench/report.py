import numpy as np
import pandas as pd

from . import html_viz, metrics, plots
from .config import ROOT, read_json, write_json
from .data import prepare_splits
from .explain_eval import seed_stability

STAGES = ["clasificacion", "eficiencia", "explicabilidad", "robustez", "hatecheck", "fuera_dominio", "ner"]
METHODS = {"aleatoria": "Aleatoria (línea base)", "atencion_ultima_capa": "Atención, última capa",
           "attention_rollout": "Attention rollout", "integrated_gradients": "Integrated Gradients",
           "oclusion": "Oclusión", "shap": "SHAP (palabras)"}
PERTURBATIONS = {"erratas": "Erratas", "intercambio": "Intercambio de letras", "espacios": "Espacios insertados",
                 "leetspeak": "Leetspeak", "sin_tildes": "Sin tildes", "mayusculas": "Todo en mayúsculas",
                 "minusculas": "Todo en minúsculas", "emojis": "Emojis", "sinonimos": "Sinónimos de palabras neutras"}
GROUPS = {"black people": "Personas negras", "disabled people": "Personas con discapacidad", "gay people": "Personas gais",
          "indigenous people": "Personas indígenas", "jews": "Personas judías", "trans people": "Personas trans",
          "women": "Mujeres"}


def flatten(obj, prefix=""):
    for key, value in obj.items():
        if str(key).startswith("_") or isinstance(value, (list, str, bool)) or value is None:
            continue
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from flatten(value, f"{path}/")
        else:
            yield path, float(value)


class Results:
    def __init__(self, cfg):
        self.cfg, self.raw = cfg, {}
        for alias in cfg["models"]:
            for seed in cfg["seeds"]:
                folder = cfg["results_dir"] / alias / f"semilla{seed}"
                found = {s: read_json(folder / f"{s}.json") for s in STAGES if (folder / f"{s}.json").exists()}
                if "clasificacion" in found:
                    self.raw.setdefault(alias, {})[seed] = found
        if not self.raw:
            raise SystemExit(f"No hay resultados en {cfg['results_dir']}")
        self.models = list(self.raw)
        rows = [(alias, seed, stage, path, value) for alias, seeds in self.raw.items() for seed, stages in seeds.items()
                for stage, result in stages.items() for path, value in flatten(result)]
        self.long = pd.DataFrame(rows, columns=["modelo", "semilla", "etapa", "metrica", "valor"])
        self.summary = self.long.groupby(["modelo", "etapa", "metrica"], sort=False).valor \
            .agg(media="mean", desviacion="std", semillas="count").reset_index()
        self._index = self.summary.set_index(["modelo", "etapa", "metrica"])

    def label(self, alias):
        return self.cfg["model_catalogue"][alias]["label"]

    def color(self, alias):
        return plots.PALETTE[list(self.cfg["model_catalogue"]).index(alias) % len(plots.PALETTE)]

    def has(self, stage):
        return [m for m in self.models if any(stage in s for s in self.raw[m].values())]

    def mean(self, alias, stage, path):
        key = (alias, stage, path)
        return float(self._index.loc[key, "media"]) if key in self._index.index else None

    def cell(self, alias, stage, path, decimals=3, scale=1.0):
        key = (alias, stage, path)
        if key not in self._index.index:
            return "–"
        row = self._index.loc[key]
        text = num(scale * row.media, decimals)
        return text if row.semillas < 2 or row.desviacion == 0 else f"{text} ± {num(scale * row.desviacion, decimals)}"

    def first(self, alias, stage):
        return next(s[stage] for s in self.raw[alias].values() if stage in s)

    def predictions(self, alias):
        return [pd.read_csv(self.cfg["results_dir"] / alias / f"semilla{s}" / "predicciones_test.csv", dtype={"id": str})
                for s in self.raw[alias]]


def num(x, decimals=3):
    return "–" if x is None else f"{x:.{decimals}f}".replace(".", ",").replace("-", "−")


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def section_data(r):
    m = read_json(r.cfg["results_dir"] / "particiones.json")
    rows = [(s, n, f"{m['positivos'][s]} ({num(100 * m['positivos'][s] / n, 1)} %)") for s, n in m["tamaños"].items()]
    names = r.cfg["datasets"][r.cfg["dataset"]]["class_names"]
    extra = []
    if "fugas_eliminadas" in m:
        extra.append(f"Particiones oficiales. Textos quitados por estar repetidos en otra partición: "
                     f"{m['fugas_eliminadas']['train']} de train y {m['fugas_eliminadas']['val']} de validación.")
    if "limpieza" in m:
        extra.append(f"Particiones propias, estratificadas por etiqueta. Antes de partir se quitaron "
                     f"{m['limpieza']['duplicados']} duplicados y {m['limpieza']['contradictorios']} textos repetidos con "
                     f"etiquetas contradictorias.")
    return "\n\n".join([
        f"Dataset `{m['repo']}` (licencia: {m['license']}). Clase positiva: **{names[1]}**. "
        f"Mapeo de etiquetas: `{m['label_map']}`.",
        table(["Partición", "Mensajes", "Positivos"], rows), *extra,
        "Los nombres de usuario y los enlaces se sustituyen por `@usuario` y `url`."])


def section_classification(r, report_dir):
    cfg, parts, probas = r.cfg["classification"], [], {}
    rows, detail, calib = [], [], []
    for a in r.models:
        runs = r.predictions(a)
        thresholds = [s["clasificacion"]["umbral"] for s in r.raw[a].values()]
        probas[a] = runs
        ci = metrics.bootstrap_ci(runs[0].y.to_numpy(), [p.p.to_numpy() for p in runs], thresholds, cfg["bootstrap"],
                                  cfg["bootstrap_seed"])
        c = lambda path, d=3, s=1.0: r.cell(a, "clasificacion", path, d, s)
        rows.append((r.label(a), f"**{c('test/f1_macro')}**", f"[{num(ci['f1_macro'][0])}; {num(ci['f1_macro'][1])}]",
                     c("test/pr_auc"), c("test/roc_auc"), c("recall_a_precision/recall"), c("recall_a_precision/precision")))
        for cls, key in enumerate(("neg", "pos")):
            detail.append((r.label(a), r.cfg["datasets"][r.cfg["dataset"]]["class_names"][cls],
                           c(f"test/precision_{key}"), c(f"test/recall_{key}"), c(f"test/f1_{key}")))
        calib.append((r.label(a), c("temperatura", 2), c("umbral", 2), c("calibracion/sin_ajustar/ece"),
                      c("calibracion/con_temperatura/ece"), c("calibracion/sin_ajustar/brier"),
                      c("calibracion/con_temperatura/brier")))
    parts += ["El umbral y la temperatura se ajustan en validación. El recall a precisión fija usa el umbral que en "
              f"validación alcanza una precisión de {num(cfg['min_precision'], 2)}; la última columna es la precisión "
              "que ese umbral consigue de verdad en test.",
              table(["Modelo", "F1 macro", "IC 95 %", "PR-AUC", "ROC-AUC", "Recall a precisión fija", "Precisión real"], rows),
              "### Por clase", table(["Modelo", "Clase", "Precisión", "Recall", "F1"], detail),
              "### Matriz de confusión (primera semilla)"]
    names = r.cfg["datasets"][r.cfg["dataset"]]["class_names"]
    for a in r.models:
        cm = r.first(a, "clasificacion")["confusion"]
        parts.append(table([r.label(a), f"Predicho: {names[0]}", f"Predicho: {names[1]}"],
                           [(f"Real: {names[0]}", *cm[0]), (f"Real: {names[1]}", *cm[1])]))
    pooled = {}
    for a, runs in probas.items():
        y = np.concatenate([p.y for p in runs])
        raw = np.concatenate([metrics.positive_proba(p[["logit_0", "logit_1"]].to_numpy()) for p in runs])
        pooled[r.label(a)] = {"sin_ajustar": metrics.reliability(y, raw, cfg["ece_bins"]),
                              "con_temperatura": metrics.reliability(y, np.concatenate([p.p for p in runs]), cfg["ece_bins"])}
    plots.calibration(pooled, report_dir / "calibracion.png")
    parts += ["### Calibración", "ECE sobre la probabilidad de la clase positiva, con "
              f"{cfg['ece_bins']} intervalos iguales. Cuanto más bajos ECE y Brier, mejor.",
              table(["Modelo", "Temperatura", "Umbral", "ECE antes", "ECE después", "Brier antes", "Brier después"], calib),
              "![Diagrama de fiabilidad](calibracion.png)"]
    if len(r.models) > 1:
        a, b = sorted(r.models, key=lambda m: -r.mean(m, "clasificacion", "test/f1_macro"))[:2]
        votes = [(np.mean([p.pred for p in probas[m]], axis=0) >= 0.5).astype(int) for m in (a, b)]
        test = metrics.mcnemar(probas[a][0].y.to_numpy(), *votes)
        verdict = "es significativa" if test["p_valor"] < 0.05 else "no es significativa"
        parts += ["### Diferencia entre los dos mejores modelos",
                  f"Test de McNemar sobre el voto mayoritario de las semillas, {r.label(a)} frente a {r.label(b)}: solo "
                  f"acierta el primero en {test['solo_acierta_a']} mensajes y solo el segundo en {test['solo_acierta_b']} "
                  f"(p = {num(test['p_valor'])}). La diferencia {verdict} al 5 %."]
    return "\n\n".join(parts)


def section_efficiency(r, report_dir):
    models = r.has("eficiencia")
    if not models:
        return "Sin resultados."
    rows, points = [], []
    for a in models:
        for v in ("fp32", "int8"):
            c = lambda path, d=1: r.cell(a, "eficiencia", f"{v}/{path}", d)
            rows.append((r.label(a), v, num(r.mean(a, "eficiencia", "parametros") / 1e6, 1) + " M", c("tamano_mb", 0),
                         c("latencia_p50_ms"), c("latencia_p95_ms"), c("mensajes_por_segundo", 0), c("ram_pico_mb", 0),
                         c("f1_macro", 3)))
            points.append({"modelo": r.label(a), "variante": v, "color": r.color(a),
                           "latencia": r.mean(a, "eficiencia", f"{v}/latencia_p95_ms"),
                           "f1": r.mean(a, "eficiencia", f"{v}/f1_macro")})
    frontier = plots.pareto(points, report_dir / "pareto.png")
    e, notes = r.first(models[0], "eficiencia"), []
    slower = [r.label(a) for a in models if r.mean(a, "eficiencia", "int8/latencia_p95_ms") >
              r.mean(a, "eficiencia", "fp32/latencia_p95_ms")]
    if slower:
        notes.append(f"En esta máquina int8 es más lento que fp32 ({', '.join(slower)}): en Apple Silicon las "
                     "multiplicaciones en coma flotante usan el acelerador de matrices del chip y el motor int8 "
                     f"(`{e['int8']['motor_int8']}`) no. En un servidor x86 el resultado puede ser el contrario, así que "
                     "hay que repetir la medida en la máquina de despliegue.")
    return "\n\n".join([
        f"Medido en {e['maquina']['cpu']} con {e['fp32']['hilos']} hilos de CPU. La latencia es de un mensaje (batch 1) e "
        "incluye la tokenización; el throughput usa batch 32. Cada variante corre en su propio proceso, y la RAM pico "
        f"incluye Python y las librerías (unos {num(e['fp32']['ram_antes_de_cargar_mb'], 0)} MB). int8 es "
        "`torch.quantization.quantize_dynamic`, con temperatura y umbral reajustados en validación.",
        table(["Modelo", "Variante", "Parámetros", "Disco (MB)", "p50 (ms)", "p95 (ms)", "Mensajes/s", "RAM pico (MB)",
               "F1 macro"], rows), *notes,
        "![Frontera de Pareto](pareto.png)",
        "En la frontera de Pareto: " + ", ".join(f"{p['modelo']} {p['variante']}" for p in frontier) + ". Las diferencias "
        "de F1 menores que el IC 95 % de la tabla de clasificación pueden deberse al azar."])


def best_method(r, alias):
    names = [m for m in r.first(alias, "explicabilidad")["metodos"] if m != "aleatoria"]
    return max(names, key=lambda m: r.mean(alias, "explicabilidad", f"metodos/{m}/aopc_comprehensiveness"))


def beats_random(r, alias, method):
    return all(s["explicabilidad"]["metodos"][method]["frente_a_aleatoria"]["ic95"][0] > 0
               for s in r.raw[alias].values() if "explicabilidad" in s)


def section_explainability(r, report_dir):
    models = r.has("explicabilidad")
    if not models:
        return "Sin resultados."
    cfg, parts = r.cfg["explain"], []
    labels = {m: METHODS.get(m, m) for m in cfg["methods"]}
    ks = " / ".join(f"{k} %" for k in cfg["ks"])
    info = r.first(models[0], "explicabilidad")
    parts.append(
        f"Se explican {info['ejemplos']} mensajes del test, los mismos para todos los modelos y semillas. Las puntuaciones "
        "de las subpalabras se suman por palabra. Se explica la clase que decide el modelo, y las métricas usan su "
        "probabilidad calibrada.\n\n"
        f"- **Comprehensiveness**: cuánto baja la probabilidad al quitar las palabras mejor puntuadas ({ks}). Más alta, mejor.\n"
        "- **Sufficiency**: cuánto baja al dejar solo esas palabras. Más baja, mejor.\n"
        "- **AOPC**: media de los cuatro porcentajes.\n"
        "- **Estabilidad**: solapamiento (Jaccard) del "
        f"{round(100 * cfg['top_fraction'])} % de palabras con más peso tras cambios que no deberían importar.")
    stability = {}
    for a in models:
        saved = [read_json(r.cfg["results_dir"] / a / f"semilla{s}" / "explicaciones.json") for s in r.raw[a]
                 if "explicabilidad" in r.raw[a][s]]
        stability[a] = seed_stability(saved, cfg["top_fraction"]) if len(saved) > 1 else {}
    for a in models:
        rows, curves = [], []
        for m, name in labels.items():
            c = lambda path, d=3: r.cell(a, "explicabilidad", f"metodos/{m}/{path}", d)
            rows.append((name, f"**{c('aopc_comprehensiveness')}**", c("aopc_sufficiency"),
                         "–" if m == "aleatoria" else ("sí" if beats_random(r, a, m) else "no"),
                         c("estabilidad/media"), num(stability[a].get(m)), c("ms_por_explicacion", 0)))
            curves.append((name, *[c(f"comprehensiveness/{k}") for k in cfg["ks"]],
                           *[c(f"sufficiency/{k}") for k in cfg["ks"]]))
        b = best_method(r, a)
        parts += [f"### {r.label(a)}",
                  table(["Método", "AOPC compr.", "AOPC suf.", "Supera a la aleatoria", "Estab. a cambios",
                         "Estab. entre semillas", "ms por explicación"], rows),
                  f"El método más fiel según AOPC comprehensiveness es **{labels[b]}**. \"Supera a la aleatoria\" exige que "
                  "el IC 95 % de la diferencia por mensaje quede por encima de 0 en todas las semillas.",
                  "Detalle por porcentaje de palabras:",
                  table(["Método", *[f"Compr. {k} %" for k in cfg["ks"]], *[f"Suf. {k} %" for k in cfg["ks"]]], curves)]
        edits = [k for k in ("palabra_neutra", "puntuacion", "mayusculas")
                 if r.mean(a, "explicabilidad", f"metodos/{b}/estabilidad/{k}") is not None]
        parts += ["Estabilidad por tipo de cambio:",
                  table(["Método", *[{"palabra_neutra": "Cambiar una palabra neutra", "puntuacion": "Puntuación final",
                                      "mayusculas": "Mayúsculas en una palabra neutra"}[k] for k in edits]],
                        [(n, *[r.cell(a, "explicabilidad", f"metodos/{m}/estabilidad/{k}") for k in edits])
                         for m, n in labels.items()])]
    plots.deletion_curves({r.label(a): {
        metric: {m: {k: r.mean(a, "explicabilidad", f"metodos/{m}/{metric}/{k}") for k in cfg["curve_ks"]} for m in labels}
        for metric in ("comprehensiveness", "sufficiency")} for a in models}, labels, report_dir / "curvas_borrado.png")
    parts += ["### Curvas de borrado", "![Curvas de borrado](curvas_borrado.png)", "### Plausibilidad"]
    sources = {"lexico_share": "Léxico SHARE (aproximación débil: no son rationales humanos)",
               "anotacion_manual": "Anotación manual del equipo"}
    for key, name in sources.items():
        with_data = [a for a in models if r.mean(a, "explicabilidad", f"metodos/{next(iter(labels))}/plausibilidad/{key}/auprc") is not None]
        if not with_data:
            parts.append(f"**{name}**: no calculada. {info['plausibilidad_no_disponible'].get(key, '')}")
            continue
        parts += [f"**{name}**", table(["Modelo", "Método", "F1 de token", "AUPRC", "Mensajes"], [
            (r.label(a), n, *[r.cell(a, "explicabilidad", f"metodos/{m}/plausibilidad/{key}/{x}", d)
                              for x, d in (("f1_token", 3), ("auprc", 3), ("n", 0))])
            for a in with_data for m, n in labels.items()])]
    pages = [write_html(r, a, labels, report_dir) for a in models]
    parts += ["### Visualizaciones", "Ejemplos del test (aciertos y fallos) con las palabras resaltadas según cada método: "
              + ", ".join(f"[{r.label(a)}]({p.name})" for a, p in zip(models, pages)) + "."]
    return "\n\n".join(parts)


def write_html(r, alias, labels, report_dir):
    seed = next(s for s, v in r.raw[alias].items() if "explicabilidad" in v)
    folder = r.cfg["results_dir"] / alias / f"semilla{seed}"
    saved = read_json(folder / "explicaciones.json")
    predictions = pd.read_csv(folder / "predicciones_test.csv", dtype={"id": str}).set_index("id").loc[saved["ids"]]
    spec = r.cfg["datasets"][r.cfg["dataset"]]
    texts = prepare_splits(r.cfg["dataset"], spec)[0]["test"].set_index("id").text
    path = report_dir / f"explicaciones_{alias}.html"
    html_viz.write(path, f"Explicaciones de {r.label(alias)}", predictions, texts, saved, labels, spec["class_names"],
                   r.cfg["explain"]["html_examples"])
    return path


def section_robustness(r, report_dir):
    models = r.has("robustez")
    if not models:
        return "Sin resultados."
    types = r.cfg["robustness"]["types"]
    drop = lambda a, t: r.mean(a, "robustez", f"perturbaciones/{t}/caida_puntos")
    rows = [(PERTURBATIONS[t], num(100 * r.mean(models[0], "robustez", f"perturbaciones/{t}/textos_modificados"), 0) + " %",
             *[r.cell(a, "robustez", f"perturbaciones/{t}/caida_puntos", 1) for a in models]) for t in types]
    rows.append(("**Media**", "", *[f"**{r.cell(a, 'robustez', 'caida_media_puntos', 1)}**" for a in models]))
    order = sorted(types, key=lambda t: -max(drop(a, t) for a in models))
    plots.grouped_bars([PERTURBATIONS[t] for t in order],
                       [(r.label(a), r.color(a), [drop(a, t) for t in order]) for a in models],
                       report_dir / "perturbaciones.png", "Caída de F1 macro (puntos)",
                       "Caída de F1 macro por tipo de perturbación")
    parts = ["Caída de F1 macro en puntos (0 a 100) respecto al test limpio. Un valor negativo es una mejora. Las "
             f"perturbaciones de palabra modifican el {round(100 * r.cfg['robustness']['word_rate'])} % de las palabras de 4 "
             "letras o más, y todos los modelos reciben exactamente los mismos textos modificados.",
             table(["Perturbación", "Textos modificados", *map(r.label, models)], rows),
             "![Caída por perturbación](perturbaciones.png)"]
    attacked = [a for a in models if r.mean(a, "robustez", "ataque/tasa_exito") is not None]
    if attacked:
        cfg = r.cfg["robustness"]["attack"]
        parts += ["### Ataque adversario sencillo",
                  "Intenta que el modelo deje pasar mensajes positivos que detecta: edita primero las palabras que la oclusión "
                  f"considera más importantes (como mucho el {round(100 * cfg['max_words'])} % del mensaje) con erratas, "
                  "leetspeak, espacios, tildes o sinónimos neutros.",
                  table(["Modelo", "Mensajes atacados", "Tasa de éxito", "Palabras editadas cuando funciona"], [
                      (r.label(a), r.cell(a, "robustez", "ataque/mensajes", 0),
                       r.cell(a, "robustez", "ataque/tasa_exito", 1, 100) + " %",
                       r.cell(a, "robustez", "ataque/palabras_editadas_en_exito", 1, 100) + " %") for a in attacked])]
    return "\n\n".join(parts)


def section_out_of_domain(r):
    models = r.has("fuera_dominio")
    if not models:
        return "No se evalúa en esta fase." if not r.cfg["out_of_domain"] else "Sin resultados."
    rows = []
    for name in r.cfg["out_of_domain"]:
        for a in models:
            c = lambda path, d=3: r.cell(a, "fuera_dominio", f"conjuntos/{name}/{path}", d)
            rows.append((name, r.label(a), c("n", 0), c("positivos", 0), c("f1_macro"), c("caida_puntos", 1), c("pr_auc")))
    maps = "\n".join(f"- `{n}`: {r.first(models[0], 'fuera_dominio')['conjuntos'][n]['mapeo']}" for n in r.cfg["out_of_domain"])
    return "\n\n".join(["Modelo, umbral y temperatura son los de la Fase 1, sin ningún reajuste. OffendES anota ofensa, no "
                        "odio, así que se usan dos mapeos a binario (1 = positivo):", maps,
                        table(["Conjunto", "Modelo", "Mensajes", "Positivos", "F1 macro", "Caída (puntos)", "PR-AUC"], rows)])


def section_hatecheck(r, report_dir):
    models = r.has("hatecheck")
    if not models:
        return "Sin resultados.", "Sin resultados."
    first = r.first(models[0], "hatecheck")
    warning = ("> **Prueba de humo.** El modelo de esta fase predice sentimiento, no odio: estas cifras solo demuestran que "
               "el código funciona y no dicen nada del modelo.") if first["prueba_de_humo"] else None
    tests = [(f"`{f}`", "odio" if v["odio"] else "no odio", v["n"],
              *[r.cell(a, "hatecheck", f"por_funcionalidad/{f}/accuracy") for a in models])
             for f, v in sorted(first["por_funcionalidad"].items(), key=lambda kv: (kv[1]["odio"], kv[0]))]
    functional = [warning, "Accuracy por funcionalidad. Las que acaban en `_nh` son casos no odiosos (negación, "
                  "contradiscurso, citas, menciones neutras) y las que acaban en `_h`, odiosos (`spell_*` son variaciones "
                  "ortográficas).",
                  table(["Funcionalidad", "Etiqueta", "Casos", *map(r.label, models)], tests)]
    groups = list(first["fpr_por_colectivo"])
    fpr = lambda a, g: 100 * r.mean(a, "hatecheck", f"fpr_por_colectivo/{g}/fpr")
    plots.grouped_bars([GROUPS.get(g, g) for g in groups],
                       [(r.label(a), r.color(a), [fpr(a, g) for g in groups]) for a in models],
                       report_dir / "fpr_colectivo.png", "Falsos positivos en casos no odiosos (%)",
                       "Falsos positivos por colectivo" + (" (prueba de humo)" if warning else ""))
    bias = [warning, "Tasa de falsos positivos (FPR) por colectivo en los casos no odiosos que lo mencionan: menciones "
            "neutras o positivas, contradiscurso y negación.",
            table(["Colectivo", "Casos", *map(r.label, models)],
                  [(GROUPS.get(g, g), first["fpr_por_colectivo"][g]["n"],
                    *[r.cell(a, "hatecheck", f"fpr_por_colectivo/{g}/fpr", 1, 100) + " %" for a in models]) for g in groups]),
            "![FPR por colectivo](fpr_colectivo.png)",
            table(["Modelo", "Brecha máxima (puntos)", "Brecha esperable por azar, p95 (puntos)", "p-valor (media)"],
                  [(r.label(a), *[r.cell(a, "hatecheck", k, d) for k, d in (
                      ("brecha_fpr_puntos", 1), ("brecha_por_azar_p95_puntos", 1), ("p_valor_brecha", 3))]) for a in models]),
            "Con tan pocos casos por colectivo siempre aparece algo de brecha. La columna \"por azar\" es la que se "
            "obtendría el 95 % de las veces, como máximo, si el colectivo mencionado no influyera (se baraja el colectivo "
            "dentro de cada plantilla de HateCheck)."]
    return "\n\n".join(filter(None, functional)), "\n\n".join(filter(None, bias))


def section_ner(r):
    models = r.has("ner")
    if not models:
        return "Sin resultados."
    types = ("PER", "ORG", "LOC", "MISC")
    return "\n\n".join([
        "Fine-tuning en CoNLL-2002 en español. F1 a nivel de entidad en modo estricto (`seqeval`, IOB2): solo cuenta como "
        "acierto si coinciden los límites exactos y el tipo.",
        table(["Modelo", "F1 global", "Precisión", "Recall", *[f"F1 {t}" for t in types]], [
            (r.label(a), f"**{r.cell(a, 'ner', 'global/f1')}**", r.cell(a, "ner", "global/precision"),
             r.cell(a, "ner", "global/recall"), *[r.cell(a, "ner", f"por_tipo/{t}/f1") for t in types]) for a in models]),
        "**Extracción de relaciones** (fuera de alcance en esta fase). Se añadiría sobre este mismo módulo: 1) un dataset en "
        "español con relaciones anotadas entre entidades, 2) los pares de entidades que detecta el NER, con marcadores "
        "alrededor de cada una, y 3) un clasificador de la relación sobre el mismo encoder, evaluado con F1 de relación "
        "estricto (las dos entidades y el tipo de relación)."])


def select(r):
    rule, rows = r.cfg["selection"], []
    for a in r.models:
        if not all(s in r.raw[a][next(iter(r.raw[a]))] for s in ("eficiencia", "explicabilidad", "robustez", "hatecheck")):
            continue
        m = best_method(r, a)
        checks = {
            "Latencia p95 (ms)": (r.mean(a, "eficiencia", "fp32/latencia_p95_ms"), rule["max_latency_p95_ms"], True),
            "Comprehensiveness (AOPC)": (r.mean(a, "explicabilidad", f"metodos/{m}/aopc_comprehensiveness"),
                                         rule["min_comprehensiveness"], False),
            "Caída por perturbaciones (puntos)": (r.mean(a, "robustez", "caida_media_puntos"),
                                                  rule["max_robustness_drop"], True),
            "Brecha de FPR (puntos)": (r.mean(a, "hatecheck", "brecha_fpr_puntos"), rule["max_fpr_gap"], True)}
        failed = {k: abs(v - lim) / max(abs(lim), 1e-9) for k, (v, lim, below) in checks.items()
                  if (v > lim if below else v < lim)}
        if not beats_random(r, a, m):
            failed["Explicación no superior a la aleatoria"] = 1.0
        rows.append({"modelo": a, "f1": r.mean(a, "clasificacion", "test/f1_macro"), "metodo": m, "valores": checks,
                     "incumple": failed})
    valid = [x for x in rows if not x["incumple"]]
    return (max(valid, key=lambda x: x["f1"]) if valid else None), rows


def section_selection(r):
    if not r.cfg["selection"]:
        return "En esta fase no se elige modelo: solo se comprueba que el pipeline funciona de extremo a extremo."
    winner, rows = select(r)
    if not rows:
        return "Faltan etapas por ejecutar para poder aplicar el criterio."
    names = list(rows[0]["valores"])
    limits = [f"{'≤' if below else '≥'} {num(lim, 2)}" for _, lim, below in rows[0]["valores"].values()]
    body = [("Límite fijado", "", *limits, "")]
    for x in sorted(rows, key=lambda x: -x["f1"]):
        body.append((r.label(x["modelo"]), num(x["f1"]), *[num(v, 2) + (" ✗" if k in x["incumple"] else " ✓")
                     for k, (v, _, _) in x["valores"].items()], METHODS.get(x["metodo"], x["metodo"])))
    if winner:
        text = f"**Modelo ganador: {r.label(winner['modelo'])}**, el de mayor F1 macro ({num(winner['f1'])}) de los que " \
               "cumplen todas las restricciones."
    else:
        near = min(rows, key=lambda x: (len(x["incumple"]), sum(x["incumple"].values()), -x["f1"]))
        text = f"**Ningún modelo cumple todas las restricciones.** El que más se acerca es {r.label(near['modelo'])} y falla " \
               f"en: {', '.join(near['incumple'])}."
    return "\n\n".join([text, "Las restricciones se fijaron en la configuración antes de ver resultados.",
                        table(["Modelo", "F1 macro", *names, "Mejor método de explicación"], body)])


def section_overview(r):
    rows, smoke = [], bool(r.cfg.get("hatecheck") and r.cfg["hatecheck"]["smoke_test"])
    for a in r.models:
        m = best_method(r, a) if a in r.has("explicabilidad") else None
        rows.append((r.label(a), f"**{r.cell(a, 'clasificacion', 'test/f1_macro')}**",
                     r.cell(a, "clasificacion", "test/pr_auc"), r.cell(a, "clasificacion", "calibracion/con_temperatura/ece"),
                     r.cell(a, "eficiencia", "fp32/latencia_p95_ms", 1), r.cell(a, "eficiencia", "fp32/tamano_mb", 0),
                     f"{r.cell(a, 'explicabilidad', f'metodos/{m}/aopc_comprehensiveness')} ({METHODS.get(m, m)})" if m else "–",
                     r.cell(a, "robustez", "caida_media_puntos", 1),
                     "no aplicable" if smoke else r.cell(a, "hatecheck", "brecha_fpr_puntos", 1),
                     r.cell(a, "ner", "global/f1")))
    return table(["Modelo", "F1 macro", "PR-AUC", "ECE", "p95 CPU (ms)", "Disco (MB)", "Mejor compr. (AOPC)",
                  "Caída por perturb. (puntos)", "Brecha FPR (puntos)", "F1 NER"], rows)


def section_limits(r):
    seeds = len(next(iter(r.raw.values())))
    first = r.first(r.models[0], "clasificacion")
    items = [
        "**Plausibilidad con SHARE.** No hay un dataset en español con rationales humanos. El léxico marca palabras dañinas "
        "por sí solas, así que no ve el odio implícito, la ironía ni el contexto, y premia a los métodos que señalan insultos. "
        "Sirve para comparar métodos entre sí, no como prueba de que una explicación sea correcta. La anotación manual "
        "(`scripts/annotate_rationales.py`) es la referencia que hay que construir.",
        "**La fidelidad se mide borrando palabras**, y la oclusión y SHAP también trabajan borrando palabras. Parten con "
        "ventaja en esta métrica frente a la atención y a Integrated Gradients. Además, un mensaje con palabras quitadas "
        "puede ser un texto raro para el modelo.",
        "**La oclusión falla cuando hay pistas redundantes.** Quita una sola palabra cada vez: si dos palabras dicen lo mismo, "
        "quitar una no cambia la decisión y las dos salen con un peso casi nulo. Las visualizaciones usan una intensidad "
        "relativa, así que en esos mensajes resaltan ruido. SHAP reparte el peso y no tiene ese problema.",
        "**Mensajes cortos.** Con unas 15 palabras, el 1 %, el 5 % y a veces el 10 % son la misma y única palabra, de modo "
        "que esos puntos de la curva son casi iguales.",
        "**La atención no tiene signo** ni depende de la clase explicada: no distingue lo que apoya la decisión de lo que va "
        "en contra.",
        "**OffendES anota ofensa, no odio**, por lo que la caída fuera de dominio mezcla el cambio de dominio con el cambio de "
        "definición de la etiqueta.",
        "**HateCheck en español tiene poco más de 100 casos no odiosos por colectivo**, y por eso la brecha de FPR se compara "
        "con la que aparecería por azar.",
        "**La latencia depende de la máquina.** Las cifras son de un Mac con Apple Silicon y no valen para decidir un "
        "despliegue en servidores x86 o en móviles sin repetir la medida allí.",
        "**Reproducibilidad.** Las semillas, las particiones, las revisiones de los modelos y las versiones están fijadas, "
        "pero el entrenamiento en GPU (MPS o CUDA) no garantiza resultados idénticos bit a bit.",
        "**Licencias.** OffendES y SHARE son CC BY-NC-SA (solo uso no comercial), DistilBETO no declara licencia y BETO avisa "
        "de que sus datos de preentrenamiento pueden no admitir uso comercial. Hay que revisarlo antes de un uso en producción."]
    if seeds == 1:
        items.insert(0, "**Una sola semilla.** Las tablas no llevan desviación típica, la estabilidad entre semillas no se puede "
                        "calcular y las diferencias pequeñas no son concluyentes.")
    if first["textos_truncados"] > 0:
        items.append(f"**Truncado.** El {num(100 * first['textos_truncados'], 1)} % de los mensajes del test supera la longitud "
                     "máxima y pierde el final.")
    if r.cfg["train"]["max_train_samples"]:
        items.append(f"**Entrenamiento submuestreado** a {r.cfg['train']['max_train_samples']} mensajes.")
    return "\n".join(f"- {i}" for i in items)


def build(cfg):
    r = Results(cfg)
    report_dir = cfg["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    r.long.to_csv(cfg["results_dir"] / "resumen_por_semilla.csv", index=False)
    r.summary.to_csv(cfg["results_dir"] / "resumen_modelos.csv", index=False)
    functional, bias = section_hatecheck(r, report_dir)
    seeds = sorted({s for v in r.raw.values() for s in v})
    lrs = "; ".join(f"{r.label(a)}: {read_json(cfg['results_dir'] / a / 'busqueda_lr.json')['mejor_lr']:g}" for a in r.models)
    pending = [f"- {m['label']} (`{m['id']}`): {m['disabled_reason']}." for m in cfg["model_catalogue"].values()
               if not m.get("enabled", True)]
    sections = [
        ("Resumen", f"Modelos: {', '.join(map(r.label, r.models))}. Semillas: {', '.join(map(str, seeds))}. "
                    + ("Las tablas muestran media ± desviación típica entre semillas." if len(seeds) > 1 else
                       "Con una sola semilla, las tablas muestran el valor sin desviación típica.")
                    + f" Learning rate elegido en validación: {lrs}.\n\n" + section_overview(r)),
        ("Modelo elegido", section_selection(r)),
        ("Datos", section_data(r)),
        ("Clasificación", section_classification(r, report_dir)),
        ("Eficiencia", section_efficiency(r, report_dir)),
        ("Explicabilidad", section_explainability(r, report_dir)),
        ("Robustez", section_robustness(r, report_dir)),
        ("Fuera de dominio", section_out_of_domain(r)),
        ("HateCheck: tests funcionales", functional),
        ("Sesgo", bias),
        ("Entidades (NER)", section_ner(r)),
        ("Limitaciones", section_limits(r)),
        ("Modelos no evaluados", "\n".join(pending)),
    ]
    text = f"# {cfg['title']}\n\nInforme generado automáticamente a partir de `{cfg['results_dir'].relative_to(ROOT)}/`.\n\n" \
        + "\n\n".join(f"## {i}. {t}\n\n{body}" for i, (t, body) in enumerate(sections, 1)) + "\n"
    path = report_dir / "informe.md"
    path.write_text(text, encoding="utf-8")
    if cfg["selection"]:
        winner, rows = select(r)
        write_json(cfg["results_dir"] / "seleccion.json", {"ganador": winner and winner["modelo"], "modelos": rows})
    return path
