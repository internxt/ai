"""Export the LSTM to ONNX and check that it matches PyTorch."""
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

from features import ROOT, class_names, load_config
from dataset import Windows
from model import WithProbabilities, create_model

TOLERANCE = 1e-4


def main():
    cfg = load_config()
    classes = class_names(cfg)
    network = create_model(cfg, len(classes))
    network.load_state_dict(torch.load(ROOT / "models/lstm.pt", weights_only=True))
    model = WithProbabilities(network).eval()

    val = Windows("validation", cfg)
    mfcc = val.mfcc()
    path = ROOT / "models/detector.onnx"
    torch.onnx.export(model, (torch.from_numpy(mfcc[:1]),), str(path), dynamo=False,
                      opset_version=17, input_names=["mfcc"], output_names=["probabilities"],
                      dynamic_axes={"mfcc": {0: "batch"}, "probabilities": {0: "batch"}})

    # The model carries its classes and the parameters it was trained with:
    # detect.py compares them with config.json to warn if someone changes them.
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {
        "classes": json.dumps(classes),
        "mfcc": json.dumps(cfg["mfcc"]),
        "audio": json.dumps(cfg["audio"]),
    })
    onnx.checker.check_model(graph)
    onnx.save(graph, path)

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        p_torch = model(torch.from_numpy(mfcc)).numpy()
    p_onnx = session.run(None, {"mfcc": mfcc})[0]
    one_by_one = np.concatenate([session.run(None, {"mfcc": m[None]})[0] for m in mfcc])

    diff = max(np.abs(p_torch - p_onnx).max(), np.abs(p_torch - one_by_one).max())
    same = (p_torch.argmax(1) == p_onnx.argmax(1)).mean()
    print(f"Windows compared: {len(mfcc)} (all together and one by one)")
    print(f"Maximum difference between probabilities: {diff:.2e}")
    print(f"Same class chosen: {same:.1%}")
    print(f"Size: {path.stat().st_size / 1024:.1f} KB  ->  {path}")
    if diff > TOLERANCE or same < 1:
        raise SystemExit("ERROR: the ONNX model does not give the same results as PyTorch")
    print("OK: ONNX and PyTorch give the same results.")


if __name__ == "__main__":
    main()
