import os
import time
import numpy as np
import pandas as pd
import onnxruntime as ort
from sklearn.metrics import accuracy_score
from .constants import LIMITS


def cpu_latency(onnx_file: str, feeds: list, warmup: int = 10) -> np.ndarray:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(onnx_file, options, providers=["CPUExecutionProvider"])
    for feed in feeds[:warmup]:
        session.run(None, feed)
    times = []
    for feed in feeds:
        start = time.perf_counter()
        session.run(None, feed)
        times.append(1000 * (time.perf_counter() - start))
    return np.array(times)


def limits_report(onnx_file: str, test: pd.DataFrame, predicted: np.ndarray, times: np.ndarray):
    size = os.path.getsize(onnx_file) / 2**20
    accuracy = accuracy_score(test["label"], predicted)
    p95 = float(np.percentile(times, 95))
    rows = [
        ("Size", f"{size:.1f} MB", f"< {LIMITS['size_mb']} MB", size < LIMITS["size_mb"]),
        ("Accuracy", f"{accuracy:.4f}", f">= {LIMITS['accuracy']}", accuracy >= LIMITS["accuracy"]),
        ("Time per text (CPU, p95)", f"{p95:.1f} ms", f"< {LIMITS['latency_ms']} ms", p95 < LIMITS["latency_ms"]),
    ]
    print(f"{onnx_file} on {len(test)} texts")
    for name, value, limit, ok in rows:
        print(f"  {name:<26}{value:>10}   {limit:<10}{'ok' if ok else 'FAILS'}")
    by_lang = [(lang, accuracy_score(part["label"], predicted[(test["lang"] == lang).to_numpy()]))
               for lang, part in test.groupby("lang")]
    print("  Accuracy per language: " + " | ".join(f"{lang} {score:.4f}" for lang, score in by_lang))
    print("  The time is a lower bound: the browser runs WebAssembly, which is slower")
