import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huggingface_hub import HfApi

from bench.config import ROOT, load_yaml, write_json
from bench.data import DatasetUnavailable, load_lexicon, load_ner, load_raw

report = {}
for name, spec in load_yaml(ROOT / "configs" / "datasets.yaml").items():
    entry = {"repo": spec["repo"], "licencia": spec["license"]}
    try:
        entry["acceso_restringido"] = bool(HfApi().dataset_info(spec["repo"]).gated)
        if spec.get("kind") == "lexicon":
            lexicon = load_lexicon(spec)
            entry["detalle"] = f"{len(lexicon)} expresiones, {sum(' ' in e for e in lexicon)} de varias palabras"
        elif spec.get("kind") == "ner":
            entry["detalle"] = "; ".join(f"{s}: {len(r)} frases, {sum(t.startswith('B-') for _, ts in r for t in ts)} "
                                         "entidades" for s, r in load_ner(spec).items())
        else:
            entry["detalle"] = "; ".join(f"{s}: {len(d)} textos, {d.label.mean():.1%} positivos"
                                         for s, d in load_raw(name, spec).items())
        entry["estado"] = "OK"
    except DatasetUnavailable as e:
        entry.update(estado="SIN ACCESO", detalle=str(e))
    except Exception as e:
        entry.update(estado="ERROR", detalle=f"{type(e).__name__}: {e}")
    report[name] = entry
    print(f"[{entry['estado']}] {name} ({spec['repo']})\n    licencia: {entry['licencia']}\n    {entry['detalle']}")
write_json(ROOT / "results" / "datasets_check.json", report)
