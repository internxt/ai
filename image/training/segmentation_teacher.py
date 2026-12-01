"""Teacher for the segmentation head: DETR panoptic (COCO, 133 classes), run only here in Python.

There are no hand-made masks for our images, so a model that already segments labels them, and
fit_segmentation.py teaches our own ViT to reproduce that from its patch tokens. The teacher is far too
heavy for the browser (164 MB); the ViT then segments in the same run that classifies, almost for free.

    python training/segmentation_teacher.py     # downloads the teacher and labels every image

Writes runs/segmentation_labels.npz: one label map per image over the whole image stretched to a square,
exactly what the ViT sees, with 8 x 8 cells per ViT patch.
"""

import json
import urllib.request
from collections import defaultdict

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import datasets

from common import DATA_DIR, RUNS_DIR

# ONNX export of facebook/detr-resnet-50-panoptic (Apache-2.0), pinned to a commit
REPO = "Xenova/detr-resnet-50-panoptic"
REVISION = "ea24b2d4e0bfae31f0a1299ba3fb892a2df064de"
TEACHER_DIR = RUNS_DIR / "teacher"
ONNX_PATH = TEACHER_DIR / "detr_resnet50_panoptic.onnx"
LABELS_PATH = TEACHER_DIR / "labels.json"
CACHE_PATH = RUNS_DIR / "segmentation_labels.npz"

# The teacher's own preprocessing uses 800 px; our images are 224 px, and at 512 the labels are the same
# while it runs 2.7x faster
SHORTEST_EDGE, LONGEST_EDGE = 512, 853
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
GRID = 14   # ViT patches per side
CELLS = 8   # label cells per patch side, so each patch knows which fraction of it is grass, sky...

# The model's config leaves COCO panoptic's merged "stuff" classes unnamed (LABEL_184...);
# names from cocodataset/panopticapi, panoptic_coco_categories.json
MERGED_NAMES = {
    184: "tree-merged", 185: "fence-merged", 186: "ceiling-merged", 187: "sky-other-merged",
    188: "cabinet-merged", 189: "table-merged", 190: "floor-other-merged", 191: "pavement-merged",
    192: "mountain-merged", 193: "grass-merged", 194: "dirt-merged", 195: "paper-merged",
    196: "food-other-merged", 197: "building-other-merged", 198: "rock-merged", 199: "wall-other-merged",
    200: "rug-merged",
}


# What the ViT learns to tell apart: groups of teacher classes chosen from how much of each sport's images
# they cover (main() prints it). Everything else (stands, walls, sky...) is "other". The order is the
# order of the demo's color palette, so grass lands on green
GROUPS = {
    "person": ["person"],
    "dirt/sand": ["dirt-merged", "sand", "gravel", "rock-merged"],
    "trees/plants": ["tree-merged", "flower", "potted plant"],
    "floor": ["floor-wood", "floor-other-merged", "rug-merged"],
    "animal": ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
    "grass/field": ["playingfield", "grass-merged"],
    "vehicle": ["car", "truck", "motorcycle", "bus", "train"],
    "road": ["road", "pavement-merged", "railroad"],
}
GROUP_NAMES = list(GROUPS) + ["other"]


def group_shares(maps, names):
    """Share of each group (GROUP_NAMES order) inside each ViT patch: [images, GRID*GRID, groups] float32."""
    other = len(GROUPS)
    lookup = np.full(len(names), other, dtype=np.int64)
    for g, members in enumerate(GROUPS.values()):
        for member in members:
            if member not in names:
                raise ValueError(f"{member!r} is not a teacher class")
            lookup[names.index(member)] = g
    n, k = len(maps), other + 1
    # [images, 112, 112] -> [images, patch, cells of that patch]
    cells = lookup[maps].reshape(n, GRID, CELLS, GRID, CELLS).transpose(0, 1, 3, 2, 4).reshape(n, GRID * GRID, -1)
    index = cells + k * np.arange(n * GRID * GRID).reshape(n, GRID * GRID, 1)
    counts = np.bincount(index.ravel(), minlength=n * GRID * GRID * k).reshape(n, GRID * GRID, k)
    return (counts / CELLS**2).astype(np.float32)


def download():
    base = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
    TEACHER_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{base}/onnx/model.onnx") as r:
        ONNX_PATH.write_bytes(r.read())
    with urllib.request.urlopen(f"{base}/config.json") as r:
        id2label = json.load(r)["id2label"]
    LABELS_PATH.write_text(json.dumps([id2label[str(i)] for i in range(len(id2label))]))
    print(f"Downloaded {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1024**2:.0f} MB)")


def label_names():
    """Teacher class names by id."""
    names = json.loads(LABELS_PATH.read_text())
    for i, name in MERGED_NAMES.items():
        names[i] = name
    return names


class Teacher:
    def __init__(self):
        if not ONNX_PATH.exists():
            download()
        self.session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

    def segment(self, img):
        """Teacher class id of every cell of the image stretched to a square: [GRID*CELLS]^2 uint8."""
        img = img.convert("RGB")
        w, h = img.size
        scale = min(SHORTEST_EDGE / min(w, h), LONGEST_EDGE / max(w, h))
        x = np.asarray(img.resize((round(w * scale), round(h * scale)), Image.BILINEAR), dtype=np.float32)
        x = ((x / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        # pixel_mask only marks padding, and there is none. The export fixed its shape at 64 x 64, but the
        # model resizes it to its feature maps, so all ones works at any image size
        logits, _, masks = self.session.run(None, {"pixel_values": x,
                                                   "pixel_mask": np.ones((1, 64, 64), dtype=np.int64)})
        # Semantic map as in transformers' post_process_semantic_segmentation: each query's class
        # probabilities (without "no object") weighted by its mask, argmax per pixel
        e = np.exp(logits[0] - logits[0].max(axis=-1, keepdims=True))
        class_probs = (e / e.sum(axis=-1, keepdims=True))[:, :-1]
        mask_probs = 0.5 * (1 + np.tanh(masks[0] / 2))  # sigmoid without overflow
        label_map = np.einsum("qc,qhw->chw", class_probs, mask_probs).argmax(axis=0).astype(np.uint8)
        side = GRID * CELLS
        return np.asarray(Image.fromarray(label_map).resize((side, side), Image.NEAREST))


def main():
    teacher = Teacher()
    names = label_names()
    paths, splits, labels, maps = [], [], [], []
    classes = None
    for split in ("train", "val", "test"):
        ds = datasets.ImageFolder(DATA_DIR / split)
        classes = ds.classes
        for p, y in ds.samples:
            paths.append(p)
            splits.append(split)
            labels.append(y)
            maps.append(teacher.segment(Image.open(p)))
        print(f"{split}: {len(ds)} images labeled")
    maps = np.stack(maps)
    np.savez_compressed(CACHE_PATH, paths=np.array(paths), splits=np.array(splits), labels=np.array(labels),
                        classes=np.array(classes), names=np.array(names), maps=maps)
    print(f"Wrote {CACHE_PATH}")

    # How much of the images of each class every teacher label covers (training images)
    train = np.array(splits) == "train"
    coverage = defaultdict(lambda: np.zeros(len(classes)))
    for m, y in zip(maps[train], np.array(labels)[train]):
        ids, counts = np.unique(m, return_counts=True)
        for i, n in zip(ids, counts):
            coverage[names[i]][y] += n / m.size
    n_per_class = np.bincount(np.array(labels)[train], minlength=len(classes))
    print(f"\nMean share of the image, training images\n  {'':24s}" + "".join(f"{c[:10]:>11s}" for c in classes))
    for name, cov in sorted(coverage.items(), key=lambda kv: -kv[1].sum())[:35]:
        print(f"  {name:24s}" + "".join(f"{v:11.1%}" for v in cov / n_per_class))


if __name__ == "__main__":
    main()
