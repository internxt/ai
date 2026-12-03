import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RUNS = ROOT / "runs"


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_config(path, models=None, seeds=None):
    cfg = load_yaml(path)
    cfg["models"] = list(models or cfg["models"])
    cfg["seeds"] = [int(s) for s in (seeds or cfg["seeds"])]
    catalogue = load_yaml(ROOT / "configs" / "models.yaml")
    cfg["datasets"] = load_yaml(ROOT / "configs" / "datasets.yaml")
    cfg["model_catalogue"] = catalogue
    for alias in cfg["models"]:
        if alias not in catalogue:
            raise SystemExit(f"Modelo desconocido: {alias}. Disponibles en configs/models.yaml: {sorted(catalogue)}")
        if not catalogue[alias].get("enabled", True):
            raise SystemExit(f"El modelo {alias} está desactivado: {catalogue[alias].get('disabled_reason')}")
    cfg["results_dir"] = ROOT / cfg["results_dir"]
    cfg["report_dir"] = ROOT / cfg["report_dir"]
    return cfg


def fingerprint(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_to_json), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _to_json(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
