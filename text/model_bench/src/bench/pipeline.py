import platform
import shutil
import subprocess
import time
from functools import lru_cache
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from . import efficiency, explain_eval, metrics, ner, robustness
from .config import RUNS, fingerprint, pick_device, read_json, write_json
from .data import DatasetUnavailable, load_lexicon, load_ner, prepare_splits, subsample
from .modeling import fit, load_classifier, load_tokenizer, predict_logits

STAGES = ["entrenamiento", "clasificacion", "eficiencia", "explicabilidad", "robustez", "hatecheck", "fuera_dominio",
          "ner"]


class Phase:
    def __init__(self, cfg, stages=None, force=False, log=print):
        self.cfg, self.force, self.log = cfg, force, log
        self.stages = stages or STAGES
        self.device = pick_device(cfg["device"])
        self.results = cfg["results_dir"]
        self.splits, self.manifest = prepare_splits(cfg["dataset"], cfg["datasets"][cfg["dataset"]])
        self.train_df = subsample(self.splits["train"], cfg["train"]["max_train_samples"], seed=0)
        self.base_key = [self.manifest["signature"], cfg["train"]]

    def folder(self, alias, seed):
        return self.results / alias / f"semilla{seed}"

    def stage(self, name, alias, seed, key, compute):
        path = self.folder(alias, seed) / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        mark = fingerprint(self.model_key(alias), self.base_key, seed, key)
        if path.exists() and not self.force:
            saved = read_json(path)
            if saved.get("_huella") == mark:
                return saved
        self.log(f"   [{alias} · semilla {seed}] {name}")
        start = time.time()
        result = compute()
        result.update(_huella=mark, _segundos=round(time.time() - start, 1), _dispositivo=str(self.device))
        write_json(path, result)
        return result

    def model_key(self, alias):
        m = self.cfg["model_catalogue"][alias]
        return [m["id"], m.get("revision")]

    def train_classifier(self, alias, lr, seed):
        spec, cfg = self.cfg["model_catalogue"][alias], self.cfg["train"]
        folder = RUNS / self.cfg["name"] / alias / f"lr{lr:g}_semilla{seed}"
        mark = fingerprint(self.model_key(alias), self.base_key, lr, seed)
        record = folder / "entrenamiento.json"
        if record.exists() and not self.force and read_json(record)["_huella"] == mark:
            return folder, read_json(record)
        self.log(f"   [{alias}] entrenando con lr={lr:g}, semilla {seed}")
        start = time.time()
        torch.manual_seed(seed)
        tokenizer = load_tokenizer(spec["id"], cfg["max_length"], spec.get("revision"))
        model = load_classifier(spec["id"], tokenizer, self.device, spec.get("revision"))
        texts, y = list(self.train_df.text), torch.tensor(self.train_df.label.to_numpy())
        val_texts, val_y = list(self.splits["val"].text), self.splits["val"].label.to_numpy()

        def make_batch(idx):
            enc = tokenizer([texts[i] for i in idx], truncation=True, padding=True, pad_to_multiple_of=8,
                            return_tensors="pt")
            return {**enc.to(self.device), "labels": y[idx].to(self.device)}

        history, best = fit(
            model, len(texts), make_batch,
            lambda m: robustness.macro_f1(val_y, predict_logits(m, tokenizer, val_texts).argmax(1)), lr, seed, cfg,
            self.log)
        model.save_pretrained(folder)
        tokenizer.save_pretrained(folder)
        result = {"lr": lr, "semilla": seed, "f1_val": best, "historial": history, "_huella": mark,
                  "ejemplos": len(texts), "_segundos": round(time.time() - start, 1)}
        write_json(record, result)
        return folder, result

    def search_lr(self, alias):
        cfg = self.cfg["train"]
        path = self.results / alias / "busqueda_lr.json"
        mark = fingerprint(self.model_key(alias), self.base_key)
        if path.exists() and not self.force and read_json(path)["_huella"] == mark:
            return read_json(path)["mejor_lr"]
        runs = [(float(lr), *self.train_classifier(alias, float(lr), cfg["search_seed"])) for lr in cfg["lr_grid"]]
        best_lr = max(runs, key=lambda r: r[2]["f1_val"])[0]
        for lr, folder, _ in runs:
            if lr != best_lr:
                shutil.rmtree(folder)
        write_json(path, {"mejor_lr": best_lr, "pruebas": [r for _, _, r in runs], "_huella": mark})
        return best_lr

    def classification(self, checkpoint, alias, seed):
        cfg = self.cfg["classification"]
        tokenizer = load_tokenizer(checkpoint, self.cfg["train"]["max_length"])
        model = load_classifier(checkpoint, tokenizer, self.device)
        val, test = self.splits["val"], self.splits["test"]
        logits = {s: predict_logits(model, tokenizer, d.text) for s, d in (("val", val), ("test", test))}
        result, test_table = self.score_logits(logits["val"], logits["test"])
        length = [len(tokenizer(t).input_ids) for t in test.text]
        result["textos_truncados"] = float(np.mean(np.array(length) > self.cfg["train"]["max_length"]))
        result["ic95"] = metrics.bootstrap_ci(test.label.to_numpy(), [test_table["p"].to_numpy()],
                                              [result["umbral"]], cfg["bootstrap"], cfg["bootstrap_seed"])
        test_table.insert(0, "id", test.id.values)
        test_table.to_csv(self.folder(alias, seed) / "predicciones_test.csv", index=False, float_format="%.6f")
        return result

    def score_logits(self, logits_val, logits_test):
        cfg = self.cfg["classification"]
        y_val, y = self.splits["val"].label.to_numpy(), self.splits["test"].label.to_numpy()
        temperature = metrics.fit_temperature(logits_val, y_val)
        p_val, p = metrics.positive_proba(logits_val, temperature), metrics.positive_proba(logits_test, temperature)
        threshold = metrics.best_threshold(p_val, y_val)
        strict = metrics.precision_threshold(p_val, y_val, cfg["min_precision"])
        raw = metrics.positive_proba(logits_test)
        result = {
            "temperatura": temperature, "umbral": threshold,
            "val": metrics.classification(y_val, p_val, threshold),
            "test": metrics.classification(y, p, threshold),
            "test_umbral_0.5": metrics.classification(y, p, 0.5),
            "recall_a_precision": metrics.recall_at_precision(y, p, strict),
            "confusion": metrics.confusion(y, p, threshold),
            "calibracion": {"sin_ajustar": metrics.calibration(y, raw, cfg["ece_bins"]),
                            "con_temperatura": metrics.calibration(y, p, cfg["ece_bins"])},
        }
        table = pd.DataFrame({"y": y, "logit_0": logits_test[:, 0], "logit_1": logits_test[:, 1], "p": p,
                              "pred": (p >= threshold).astype(int)})
        return result, table

    def efficiency(self, checkpoint):
        tokenizer = load_tokenizer(checkpoint, self.cfg["train"]["max_length"])
        parameters = sum(p.numel() for p in load_classifier(checkpoint, tokenizer).parameters())
        raw = efficiency.measure(checkpoint, self.splits["val"], self.splits["test"],
                                 {**self.cfg["efficiency"], "max_length": self.cfg["train"]["max_length"]})
        out = {"parametros": parameters, "maquina": machine()}
        for variant, r in raw.items():
            scored, _ = self.score_logits(np.array(r.pop("logits_val")), np.array(r.pop("logits_test")))
            out[variant] = {**r, "f1_macro": scored["test"]["f1_macro"]}
        return out

    def explained(self, checkpoint, classification):
        tokenizer = load_tokenizer(checkpoint, self.cfg["train"]["max_length"])
        model = load_classifier(checkpoint, tokenizer, self.device, attention="eager")
        return explain_eval.Explained(model, tokenizer, classification["temperatura"], classification["umbral"],
                                      self.cfg["explain"]["methods"], self.train_df)

    def rationales(self):
        cfg, out, missing = self.cfg["explain"], {}, {}
        positives = self.splits["test"][self.splits["test"].label == 1]
        if cfg["lexicon"]:
            try:
                lexicon = explain_eval.Lexicon(load_lexicon(self.cfg["datasets"][cfg["lexicon"]]))
                masks = {i: lexicon.rationale(t) for i, t in zip(positives.id, positives.text)}
                masks = {i: m for i, m in masks.items() if 0 < m.sum() < len(m)}
                keep = sorted(masks)
                if len(keep) > cfg["examples"]:
                    keep = np.random.default_rng(cfg["sample_seed"]).choice(keep, cfg["examples"], replace=False)
                out["lexico_share"] = {str(i): masks[i] for i in keep}
            except DatasetUnavailable as e:
                missing["lexico_share"] = str(e)
        else:
            missing["lexico_share"] = "No se aplica en esta fase (explain.lexicon es null)"
        manual = explain_eval.manual_rationales(self.cfg["dataset"], positives)
        if manual:
            out["anotacion_manual"] = manual
        else:
            missing["anotacion_manual"] = "Todavía no hay ficheros de anotación en data/annotations/"
        return out, missing

    def explainability(self, explained, alias, seed):
        rationales, missing = self.rationales()
        result, saved = explain_eval.evaluate(explained, self.splits["test"], self.cfg["explain"], rationales, self.log)
        result["plausibilidad_no_disponible"] = missing
        write_json(self.folder(alias, seed) / "explicaciones.json", saved)
        return result

    def robustness(self, explained, seed):
        cfg = self.cfg["robustness"]
        result = robustness.perturbation_suite(explained, self.splits["test"], cfg)
        if cfg.get("attack"):
            result["ataque"] = robustness.attack(explained, self.splits["test"], cfg["attack"], cfg["seed"])
        return result

    def out_of_domain(self, explained, in_domain_f1):
        out = {}
        own = set(self.train_df.text.str.lower())
        for name in self.cfg["out_of_domain"]:
            splits, manifest = prepare_splits(name, self.cfg["datasets"][name])
            df = splits["test"]
            seen = df.text.str.lower().isin(own)
            df = df[~seen]
            y, p = df.label.to_numpy(), explained.proba(df.text)
            scores = metrics.classification(y, p, explained.threshold)
            out[name] = {**scores, "n": len(df), "positivos": int(y.sum()), "vistos_en_train": int(seen.sum()),
                         "caida_puntos": 100 * (in_domain_f1 - scores["f1_macro"]), "mapeo": manifest["label_map"]}
        return {"conjuntos": out}

    def ner(self, alias, seed):
        cfg, spec = self.cfg["ner"], self.cfg["model_catalogue"][alias]
        data_spec = self.cfg["datasets"][cfg["dataset"]]
        data, tags = load_ner(data_spec), data_spec["tags"]
        search_path = self.results / alias / "busqueda_lr_ner.json"
        mark = fingerprint(self.model_key(alias), cfg, data_spec)

        def run(lr, s):
            self.log(f"   [{alias}] NER con lr={lr:g}, semilla {s}")
            torch.manual_seed(s)
            return ner.train(spec["id"], spec.get("revision"), data, tags, lr, s, cfg, self.device, self.log)

        grid = [float(x) for x in cfg["lr_grid"]]
        if len(grid) == 1:
            lr = grid[0]
        elif search_path.exists() and not self.force and read_json(search_path)["_huella"] == mark:
            lr = read_json(search_path)["mejor_lr"]
        else:
            scores = {x: run(x, cfg["search_seed"])[2] for x in grid}
            lr = max(scores, key=scores.get)
            write_json(search_path, {"mejor_lr": lr, "f1_val": scores, "_huella": mark})
        model, tokenizer, val_f1, history = run(lr, seed)
        pred = ner.predict(model, tokenizer, [w for w, _ in data["test"]], tags)
        return {"lr": lr, "f1_val": val_f1, "historial": history, **ner.score([t for _, t in data["test"]], pred)}

    def run_all(self):
        cfg = self.cfg
        write_json(self.results / "particiones.json", self.manifest)
        self.log(f"{cfg['title']}\nDispositivo: {self.device} · particiones {self.manifest['tamaños']}")
        for alias in cfg["models"]:
            needs_classifier = set(self.stages) - {"ner"}
            if needs_classifier:
                lr = self.search_lr(alias)
            for seed in cfg["seeds"]:
                if needs_classifier:
                    checkpoint, _ = self.train_classifier(alias, lr, seed)
                    self.evaluate(alias, seed, checkpoint)
                if "ner" in self.stages:
                    self.stage("ner", alias, seed, cfg["ner"], lambda: self.ner(alias, seed))
                if self.device.type == "mps":
                    torch.mps.empty_cache()

    def evaluate(self, alias, seed, checkpoint):
        cfg = self.cfg
        if not set(self.stages) & set(STAGES[1:-1]):
            return
        base = self.stage("clasificacion", alias, seed, cfg["classification"],
                          lambda: self.classification(checkpoint, alias, seed))
        key = [cfg["classification"], cfg["explain"]["methods"]]
        if "eficiencia" in self.stages:
            self.stage("eficiencia", alias, seed, [cfg["classification"], cfg["efficiency"]],
                       lambda: self.efficiency(checkpoint))

        @lru_cache(maxsize=1)
        def explained():
            return self.explained(checkpoint, base)

        if "explicabilidad" in self.stages:
            notes = sorted(p.name + str(p.stat().st_mtime)
                           for p in (explain_eval.DATA / "annotations").glob(f"{cfg['dataset']}__*.jsonl"))
            self.stage("explicabilidad", alias, seed, [key, cfg["explain"], notes],
                       lambda: self.explainability(explained(), alias, seed))
        if "robustez" in self.stages:
            self.stage("robustez", alias, seed, [key, cfg["robustness"]], lambda: self.robustness(explained(), seed))
        if "hatecheck" in self.stages and cfg.get("hatecheck"):
            name = cfg["hatecheck"]["dataset"]
            spec = cfg["datasets"][name]
            self.stage("hatecheck", alias, seed, [key, cfg["hatecheck"], spec], lambda: {
                "prueba_de_humo": cfg["hatecheck"]["smoke_test"],
                **robustness.hatecheck(explained(), prepare_splits(name, spec)[0]["test"])})
        if "fuera_dominio" in self.stages and cfg["out_of_domain"]:
            specs = [cfg["datasets"][n] for n in cfg["out_of_domain"]]
            self.stage("fuera_dominio", alias, seed, [key, specs],
                       lambda: self.out_of_domain(explained(), base["test"]["f1_macro"]))


def machine():
    chip = platform.processor()
    if platform.system() == "Darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return {"cpu": chip, "sistema": f"{platform.system()} {platform.machine()}", "python": platform.python_version(),
            **{lib: version(lib) for lib in ("torch", "transformers", "captum", "shap", "scikit-learn")}}
