import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from transformers import AutoConfig

from bench.config import load_config, read_json


def cost(spec):
    c = AutoConfig.from_pretrained(spec["id"], revision=spec.get("revision"))
    return c.num_hidden_layers * c.hidden_size ** 2


parser = argparse.ArgumentParser(
    description="Estima cuánto tarda una fase a partir de los tiempos medidos en otra ya terminada en este ordenador.")
parser.add_argument("--from", dest="source", required=True)
parser.add_argument("--config", required=True)
parser.add_argument("--train", type=int, required=True, help="mensajes de entrenamiento")
parser.add_argument("--test", type=int, required=True, help="mensajes de test")
args = parser.parse_args()

cfg = load_config(args.config)
source = Path(args.source)
alias = next(p.name for p in source.iterdir() if (p / "busqueda_lr.json").exists())
runs = read_json(source / alias / "busqueda_lr.json")["pruebas"]
per_example = sum(r["_segundos"] for r in runs) / sum(len(r["historial"]) * r["ejemplos"] for r in runs)
folder = next((source / alias).glob("semilla*"))
seconds = {p.stem: read_json(p)["_segundos"] for p in folder.glob("*.json") if "_segundos" in read_json(p)}
old_test = read_json(source / "particiones.json")["tamaños"]["test"]
ner = read_json(folder / "ner.json")
ner_epoch = seconds["ner"] / len(ner["historial"])
reference = cost(cfg["model_catalogue"][alias])

t, seeds, lrs = cfg["train"], len(cfg["seeds"]), len(cfg["train"]["lr_grid"])
n = min(args.train, t["max_train_samples"] or args.train)
total = 0
for a in cfg["models"]:
    k = cost(cfg["model_catalogue"][a]) / reference
    trainings = lrs + seeds - 1
    train = k * per_example * n * t["max_epochs"] * trainings
    scale = args.test / old_test
    evaluation = k * seeds * (seconds["explicabilidad"] + seconds["hatecheck"] + scale * (
        seconds["clasificacion"] + seconds["eficiencia"] + seconds["robustez"]))
    ner_runs = (len(cfg["ner"]["lr_grid"]) if len(cfg["ner"]["lr_grid"]) > 1 else 0) + seeds
    ner_time = k * ner_epoch * cfg["ner"]["max_epochs"] * ner_runs
    total += train + evaluation + ner_time
    print(f"{cfg['model_catalogue'][a]['label']}: entrenar {train / 3600:.1f} h ({trainings} entrenamientos de hasta "
          f"{t['max_epochs']} épocas), evaluar {evaluation / 3600:.1f} h, NER {ner_time / 3600:.1f} h")
print(f"Total aproximado, como máximo: {total / 3600:.1f} h")
