import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

from .config import ROOT, read_json, write_json


def _peak_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10


def _run(args):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "TOKENIZERS_PARALLELISM": "false"}
    done = subprocess.run([sys.executable, "-m", "bench.efficiency", *map(str, args)], env=env, text=True,
                          capture_output=True)
    if done.returncode:
        raise RuntimeError(f"La medida de eficiencia ha fallado:\n{done.stderr[-3000:]}")


def measure(checkpoint, val, test, cfg):
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_json(tmp / "job.json", {**cfg, "val": list(val.text), "test": list(test.text),
                                      "int8_path": str(tmp / "int8.pt")})
        _run([checkpoint, "quantize", tmp / "job.json", tmp / "unused.json"])
        for variant in ("fp32", "int8"):
            _run([checkpoint, variant, tmp / "job.json", tmp / f"{variant}.json"])
            out[variant] = read_json(tmp / f"{variant}.json")
        out["int8"]["tamano_mb"] = (tmp / "int8.pt").stat().st_size / 1e6
    out["fp32"]["tamano_mb"] = (Path(checkpoint) / "model.safetensors").stat().st_size / 1e6
    return out


def main(checkpoint, variant, job_path, out_path):
    import numpy as np
    import torch

    from .modeling import load_classifier, load_tokenizer, predict_logits

    warnings.filterwarnings("ignore")
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    torch.set_num_threads(job["cpu_threads"])
    engines = torch.backends.quantized.supported_engines
    torch.backends.quantized.engine = "x86" if "x86" in engines else "qnnpack"
    tokenizer = load_tokenizer(checkpoint, job["max_length"])

    if variant == "quantize":
        model = load_classifier(checkpoint, tokenizer)
        torch.save(torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8), job["int8_path"])
        return

    before = _peak_mb()
    if variant == "int8":
        model = torch.load(job["int8_path"], weights_only=False)
    else:
        model = load_classifier(checkpoint, tokenizer)
    texts = job["test"]

    with torch.no_grad():
        times = []
        for i in range(job["warmup_messages"] + job["latency_messages"]):
            start = time.perf_counter()
            model(**tokenizer(texts[i % len(texts)], truncation=True, return_tensors="pt")).logits
            times.append(1000 * (time.perf_counter() - start))
    times = times[job["warmup_messages"]:]
    batch = [texts[i % len(texts)] for i in range(job["throughput_messages"])]
    start = time.perf_counter()
    predict_logits(model, tokenizer, batch, batch_size=job["throughput_batch"])
    throughput = len(batch) / (time.perf_counter() - start)
    result = {"latencia_p50_ms": float(np.percentile(times, 50)), "latencia_p95_ms": float(np.percentile(times, 95)),
              "mensajes_por_segundo": throughput, "ram_pico_mb": _peak_mb(), "ram_antes_de_cargar_mb": before,
              "hilos": job["cpu_threads"], "motor_int8": torch.backends.quantized.engine if variant == "int8" else None}
    result["logits_val"] = predict_logits(model, tokenizer, job["val"], 32).tolist()
    result["logits_test"] = predict_logits(model, tokenizer, texts, 32).tolist()
    write_json(out_path, result)


if __name__ == "__main__":
    main(*sys.argv[1:])
