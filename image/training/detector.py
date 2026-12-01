"""Object detection with YOLOS-tiny, a Vision Transformer detector trained on COCO (80 everyday objects).

The Bayesian network (fit_bayes_net.py) uses what it finds as evidence: people, balls, bats, vehicles,
animals... Nothing is trained here: the detector comes already trained, as ONNX.

Download it into app_demo/models/ (yolos_tiny.onnx + yolos_tiny.json) with:
    python training/detector.py

Detector.detect does the same preprocessing and postprocessing as app_demo/js/detect.js.
"""

import json
import urllib.request

import numpy as np
import onnxruntime as ort
from PIL import Image

from common import DEMO_MODELS_DIR

# ONNX export of hustvl/yolos-tiny (Apache-2.0), pinned to a commit so the file never changes under us
REPO = "Xenova/yolos-tiny"
REVISION = "4c9a10a995f309a4183e74e0f5e9963418e7462d"
# Full-precision weights (26 MB). The 8-bit version (9.7 MB) rounds differently in the browser's
# WebAssembly than here, so detections near the threshold differed; with these they match
ONNX_FILE = "onnx/model.onnx"
ONNX_PATH = DEMO_MODELS_DIR / "yolos_tiny.onnx"
CONFIG_PATH = DEMO_MODELS_DIR / "yolos_tiny.json"

# The shorter side is resized to this. The model was trained at 512, but 384 finds the same objects in
# our images in half the time; the longer side is capped so panoramas don't get slow
SHORTEST_EDGE = 384
LONGEST_EDGE = 640
THRESHOLD = 0.5  # minimum score of a detection
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def download():
    """Fetch the ONNX file and write the config the browser and Detector read."""
    base = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
    DEMO_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{base}/{ONNX_FILE}") as r:
        ONNX_PATH.write_bytes(r.read())
    with urllib.request.urlopen(f"{base}/config.json") as r:
        id2label = json.load(r)["id2label"]
    with open(CONFIG_PATH, "w") as f:
        json.dump({
            "source": f"{REPO}@{REVISION[:7]} {ONNX_FILE} (hustvl/yolos-tiny, Apache-2.0)",
            "input_name": "pixel_values",
            "logits_name": "logits",     # [1, 100, classes + 1]: one candidate object per detection token
            "boxes_name": "pred_boxes",  # [1, 100, 4]: center x, center y, width, height, relative to the image
            "shortest_edge": SHORTEST_EDGE,
            "longest_edge": LONGEST_EDGE,
            "mean": MEAN,
            "std": STD,
            "threshold": THRESHOLD,
            # COCO categories by index; "N/A" are unused ids. The model has one more output: "no object"
            "labels": [id2label[str(i)] for i in range(len(id2label))],
        }, f, indent=2)
    print(f"Downloaded {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1024**2:.1f} MB), wrote {CONFIG_PATH}")


def input_size(width, height, config):
    """Size the image is resized to: shorter side = shortest_edge, longer side at most longest_edge."""
    scale = min(config["shortest_edge"] / min(width, height), config["longest_edge"] / max(width, height))
    return round(width * scale), round(height * scale)


class Detector:
    def __init__(self):
        if not ONNX_PATH.exists():
            raise FileNotFoundError(f"{ONNX_PATH} not found: run python training/detector.py first")
        self.config = json.loads(CONFIG_PATH.read_text())
        self.session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

    def detect(self, img):
        """Objects in a PIL image: [{"label", "score", "box": [x0, y0, x1, y1] in the image's pixels}]."""
        config = self.config
        img = img.convert("RGB")
        width, height = img.size
        x = np.asarray(img.resize(input_size(width, height, config), Image.BILINEAR), dtype=np.float32) / 255
        x = (x - np.array(config["mean"], dtype=np.float32)) / np.array(config["std"], dtype=np.float32)
        logits, boxes = self.session.run([config["logits_name"], config["boxes_name"]],
                                         {config["input_name"]: x.transpose(2, 0, 1)[None]})

        # One candidate per detection token: softmax over the classes + "no object" (the last one)
        probs = np.exp(logits[0] - logits[0].max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        scores, classes = probs[:, :-1].max(axis=-1), probs[:, :-1].argmax(axis=-1)
        objects = []
        for i in np.flatnonzero(scores >= config["threshold"]):
            label = config["labels"][classes[i]]
            if label == "N/A":
                continue
            cx, cy, w, h = boxes[0, i]  # center and size, relative to the image
            objects.append({
                "label": label,
                "score": float(scores[i]),
                "box": [float((cx - w / 2) * width), float((cy - h / 2) * height),
                        float((cx + w / 2) * width), float((cy + h / 2) * height)],
            })
        return sorted(objects, key=lambda o: -o["score"])


if __name__ == "__main__":
    download()
