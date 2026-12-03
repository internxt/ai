import argparse
import logging
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=FutureWarning)

from transformers import logging as hf_logging

hf_logging.set_verbosity_error()
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

from bench.config import load_config
from bench.data import DatasetUnavailable
from bench.pipeline import STAGES, Phase
from bench.report import build

parser = argparse.ArgumentParser(
    description="Ejecuta una fase completa: datos, entrenamiento, evaluaciones e informe.")
parser.add_argument("--config", required=True)
parser.add_argument("--models", nargs="+", help="solo estos modelos (alias de configs/models.yaml)")
parser.add_argument("--seeds", nargs="+", type=int)
parser.add_argument("--stages", nargs="+", choices=STAGES, help="solo estas etapas")
parser.add_argument("--force", action="store_true", help="repite lo que ya esté calculado")
parser.add_argument("--report-only", action="store_true", help="solo rehace el informe con los resultados guardados")
args = parser.parse_args()

full = load_config(args.config)
if full["selection"] and None in full["selection"].values():
    pending = [k for k, v in full["selection"].items() if v is None]
    sys.exit(f"El criterio de selección tiene que estar fijado antes de ver resultados. Faltan en {args.config}: "
             f"{', '.join(pending)}")
start = time.time()
if not args.report_only:
    try:
        Phase(load_config(args.config, args.models, args.seeds), args.stages, args.force).run_all()
    except DatasetUnavailable as e:
        sys.exit(f"Dataset no disponible: {e}")
print(f"Informe: {build(full)}\nTiempo total: {(time.time() - start) / 60:.1f} min")
