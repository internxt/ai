import os
import numpy as np
import torch as to
from torch import nn
from tqdm import tqdm


def length_batches(texts: list, batch_size: int) -> list:
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    return [order[start:start + batch_size] for start in range(0, len(order), batch_size)]


def encode(tokenizer, texts: list, prefix: str, length: int, tensors: str = "pt"):
    return tokenizer([prefix + str(t) for t in texts], padding=True, truncation=True, max_length=length,
                     return_tensors=tensors)


def quantize_encoder_onnx(output_file: str) -> str:
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantized = os.path.splitext(output_file)[0] + "_int8.onnx"
    quantize_dynamic(output_file, quantized, per_channel=True, weight_type=QuantType.QInt8)
    return quantized


def encoder_onnx_probabilities(onnx_file: str, tokenizer, texts: list, prefix: str, length: int,
                               batch_size: int = 64) -> np.ndarray:
    import onnxruntime as ort
    session = ort.InferenceSession(onnx_file, providers=["CPUExecutionProvider"])
    batches = length_batches(texts, batch_size)
    outputs = []
    for batch in tqdm(batches, leave=False):
        inputs = encode(tokenizer, [texts[i] for i in batch], prefix, length, "np")
        feed = {name: inputs[name].astype(np.int64) for name in ("input_ids", "attention_mask")}
        outputs.append(session.run(None, feed)[0])
    logits = np.empty_like(np.concatenate(outputs))
    logits[np.concatenate(batches)] = np.concatenate(outputs)
    exps = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exps / exps.sum(axis=1, keepdims=True)


def check_encoder_onnx(model: nn.Module, tokenizer, onnx_file: str, texts: list, prefix: str, length: int):
    probabilities = encoder_onnx_probabilities(onnx_file, tokenizer, texts, prefix, length)
    inputs = encode(tokenizer, texts, prefix, length)
    with to.no_grad():
        expected = to.softmax(model.cpu().eval()(inputs["input_ids"], inputs["attention_mask"]), dim=1).numpy()
    agree = int((probabilities.argmax(axis=1) == expected.argmax(axis=1)).sum())
    size = os.path.getsize(onnx_file) / 2**20
    print(f"ONNX: {onnx_file} ({size:.1f} MB) | same prediction {agree}/{len(texts)} | "
          f"max abs diff of the probabilities {np.abs(probabilities - expected).max():.2e}")
