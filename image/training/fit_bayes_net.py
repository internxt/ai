"""Learn the Bayesian network that combines all the evidence about an image into one answer.

    Domain --> Gaussian mixture says "typical"?           is the image one of the classes at all?

    Class  --> ViT prediction                             which class does it look like?
           --> objects (detector.py): people 0 / 1 / 2-4 / 5+, sports ball, baseball bat, baseball glove,
               vehicle, animal
           --> scene (the ViT's own segmentation, fit_segmentation.py): how much dirt/sand, trees/plants,
               floor, grass/field and road the image shows: none / some / a lot

    Answer: P(none of the classes) = P(Domain = none | mixture)
            P(class c)             = P(Domain = one of the classes | mixture) * P(Class = c | ViT, objects, scene)

Domain and Class are separate on purpose: there is no data on how the ViT, the detector and the
segmentation behave on images that are none of the classes, so they only speak about which class; the
mixture, calibrated on real and on other images, decides whether it is one of them.

Each arrow is a conditional probability table:
- Objects and scene given the class: counted on the training images, with add-one smoothing so nothing
  is impossible. The detector never saw these images; the segmentation head did (fit_segmentation.py),
  so its tables are checked against the validation images.
- ViT given the class: virtual evidence, its probability for the class divided by the class prior.
- Mixture given the domain: how often images pass its threshold, measured on the validation images
  (one of the classes) and on --ood-dir (none of them), with add-one smoothing.

Three weights (exponents on the evidence) are fitted on the validation images:
- ViT: its probabilities are too soft (label smoothing in train.py), a weight > 1 calibrates them.
- Objects and scene: the ViT sees the same image, so a plain product counts the same thing twice;
  a weight < 1 discounts that.
The exact posterior is a sum over 6 + 1 states: bayes_posterior here, and app_demo/js/bayes.js.

Usage, after detector.py and export_onnx.py:
    python training/fit_bayes_net.py --ood-dir ~/Pictures/not_sports
Writes app_demo/models/bayes_net.json and compares the network with the ViT alone.

The --ood-dir used so far: macOS's own user pictures (animals, flowers, instruments, balls...), converted with
    mkdir -p ~/Pictures/not_sports && for f in "/Library/User Pictures"/*/*.heic; do
        sips -s format jpeg "$f" --out ~/Pictures/not_sports/"$(basename "$f" .heic | tr ' ' _)".jpg; done
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import datasets

from common import DATA_DIR, DEMO_MODELS_DIR, MODELS, base_name, eval_transform
from detector import Detector

NET_PATH = DEMO_MODELS_DIR / "bayes_net.json"
NONE = "none of the classes"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Candidate weights, fitted on the validation images
VIT_WEIGHTS = [1, 1.5, 2, 3, 4]
OBJECT_WEIGHTS = [0, 0.25, 0.5, 0.75, 1]
SCENE_WEIGHTS = [0, 0.25, 0.5, 0.75, 1]
EVERYTHING = ("vit", "objects", "scene", "typicality")

# Object nodes: name, the COCO labels that count as it, and its states.
# Detectors label things by what they look like, so a Formula 1 car is a "truck" or a "motorcycle" and a
# monkey a "bear" or a "dog": the tables learn that from the data, so it doesn't matter.
PEOPLE_BINS = [0, 1, 2, 5]  # lower bounds of the states 0, 1, 2-4, 5+
OBJECTS = [
    {"name": "people", "labels": ["person"], "states": ["0", "1", "2-4", "5+"]},
    {"name": "sports ball", "labels": ["sports ball"], "states": ["no", "yes"]},
    {"name": "baseball bat", "labels": ["baseball bat"], "states": ["no", "yes"]},
    {"name": "baseball glove", "labels": ["baseball glove"], "states": ["no", "yes"]},
    {"name": "vehicle", "labels": ["car", "truck", "motorcycle", "bus", "train"], "states": ["no", "yes"]},
    {"name": "animal", "labels": ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
                                  "giraffe"], "states": ["no", "yes"]},
]
# Scene nodes: segmentation groups and how much of the image they cover. People, animals and vehicles
# are left to the detector, so the same thing isn't counted twice
SCENE = ["dirt/sand", "trees/plants", "floor", "grass/field", "road"]
SCENE_BINS = [0, 0.05, 0.3]  # lower bounds of the states none / some / a lot
SCENE_STATES = ["none", "some", "a lot"]


def parse_args():
    parser = argparse.ArgumentParser(description="Learn the Bayesian network and compare it with the ViT alone.")
    parser.add_argument("--ood-dir", type=Path, required=True,
                        help="folder of images that are none of the classes (for the Gaussian mixture table)")
    parser.add_argument("--p-none", type=float, default=0.2,
                        help="prior belief that an analyzed image is none of the classes")
    return parser.parse_args()


def observe_objects(objects):
    """State index of every object node, from the detected objects."""
    states = []
    for node in OBJECTS:
        n = sum(o["label"] in node["labels"] for o in objects)
        if node["name"] == "people":
            states.append(max(i for i, low in enumerate(PEOPLE_BINS) if n >= low))
        else:
            states.append(int(n > 0))
    return states


def observe_scene(shares, groups):
    """State index of every scene node, from the share of the image each segmentation group covers."""
    return [max(i for i, low in enumerate(SCENE_BINS) if shares[groups.index(name)] >= low) for name in SCENE]


def count_tables(observations, labels, num_classes, num_states):
    """P(node state | class) for every node, from add-one smoothed counts."""
    observations, labels = np.array(observations), np.array(labels)
    tables = []
    for j, n in enumerate(num_states):
        counts = np.ones((num_classes, n))
        np.add.at(counts, (labels, observations[:, j]), 1)
        tables.append(counts / counts.sum(axis=1, keepdims=True))
    return tables


def bayes_posterior(net, model, evidence, use=EVERYTHING):
    """P(each class) and P(none) given the evidence of one image, as an array of classes + 1.

    evidence: {"vit": softmax, "objects": observe_objects(...), "scene": observe_scene(...) or None,
               "typical": the mixture's verdict or None}
    """
    weights = net["weights"]
    prior = np.array(net["class_prior"])
    # Which class: prior x ViT x objects x scene, each piece of evidence raised to its weight
    log_class = np.log(prior)
    if "vit" in use:
        log_class += weights["vit"] * np.log(np.maximum(np.asarray(evidence["vit"]), 1e-12) / prior)
    if "objects" in use:
        for node, state in zip(net["nodes"], evidence["objects"]):
            log_class += weights["objects"] * np.log(np.array(node["table"])[:, state])
    if "scene" in use and evidence.get("scene") is not None and model in net["scene"]:
        for node, state in zip(net["scene"][model]["nodes"], evidence["scene"]):
            log_class += weights["scene"] * np.log(np.array(node["table"])[:, state])
    p_class = np.exp(log_class - log_class.max())
    p_class /= p_class.sum()

    # One of the classes at all: prior x mixture (without the mixture there is no evidence about it)
    p_none = 0.0
    if "typicality" in use and evidence.get("typical") is not None:
        t = net["typicality"][model]  # P(typical | one of the classes), P(typical | none)
        like_known, like_none = (t["known"], t["none"]) if evidence["typical"] else (1 - t["known"], 1 - t["none"])
        p_none = net["p_none"] * like_none / (net["p_none"] * like_none + (1 - net["p_none"]) * like_known)
    return np.append((1 - p_none) * p_class, p_none)


def run_classifier(model, paths):
    """From the exported ONNX the browser uses: ViT probabilities, the mixture's "typical" flags, and the
    share of the image of every segmentation group (None without a segmentation head)."""
    config = json.loads((DEMO_MODELS_DIR / f"{model}.json").read_text())
    session = ort.InferenceSession(str(DEMO_MODELS_DIR / f"{model}.onnx"), providers=["CPUExecutionProvider"])
    transform = eval_transform(config["img_size"], config["mean"], config["std"])
    segmentation = config.get("segmentation")
    names = [config["output_name"], config["gaussian_mixture"]["output_name"]]
    names += [segmentation["output_name"]] if segmentation else []
    probs, typical, shares = [], [], []
    for p in paths:
        x = transform(Image.open(p).convert("RGB")).unsqueeze(0).numpy()
        outputs = session.run(names, {config["input_name"]: x, config["class_saliency"]["target_name"]: np.array([-1])})
        e = np.exp(outputs[0][0] - outputs[0][0].max())
        probs.append(e / e.sum())
        typical.append(bool(outputs[1][0] >= config["gaussian_mixture"]["threshold"]))
        if segmentation:
            shares.append(outputs[2][0].mean(axis=(1, 2)))  # [groups, 14, 14] -> share of the image
    groups = segmentation["groups"] if segmentation else None
    return np.array(probs), np.array(typical), (np.array(shares) if segmentation else None), groups


def log_loss(posteriors, labels):
    return -np.mean(np.log(np.maximum(np.array(posteriors)[np.arange(len(labels)), labels], 1e-12)))


def posteriors(net, model, d, use):
    return [bayes_posterior(net, model, e, use) for e in d["evidence"]]


def fit_weights(net, runs):
    """The ViT, objects and scene weights with the lowest log loss on the validation images of every model."""
    def loss(weights):
        trial = {**net, "weights": dict(zip(("vit", "objects", "scene"), weights))}
        return np.mean([log_loss(posteriors(trial, m, r["val"], ("vit", "objects", "scene")), r["val"]["labels"])
                        for m, r in runs.items()])
    best = min(itertools.product(VIT_WEIGHTS, OBJECT_WEIGHTS, SCENE_WEIGHTS), key=loss)
    return dict(zip(("vit", "objects", "scene"), best))


def report(name, post, labels, k):
    """Accuracy (the top state must be the true class, "none" counts as wrong) and mean log loss."""
    picked = np.array(post).argmax(axis=1)
    print(f"    {name:38s} acc {np.mean(picked == labels):6.1%}  log loss {log_loss(post, labels):.3f}"
          f"  | said none: {np.sum(picked == k)}")


def print_tables(title, nodes, tables, states_shown, classes):
    print(title)
    print(f"  {'':22s}" + "".join(f"{c[:10]:>11s}" for c in classes))
    for node, table in zip(nodes, tables):
        for s, state in enumerate(node["states"]):
            if state in states_shown or node["name"] == "people":
                print(f"  {node['name'] + ' ' + state:22s}" + "".join(f"{table[c, s]:11.0%}" for c in range(len(classes))))


def main():
    args = parse_args()
    detector = Detector()
    splits = {s: datasets.ImageFolder(DATA_DIR / s) for s in ("train", "val", "test")}
    classes = splits["train"].classes
    k = len(classes)

    print("Detecting objects...")
    data = {}
    for split, ds in splits.items():
        if ds.classes != classes:
            raise ValueError(f"{split} has classes {ds.classes}, train has {classes}")
        paths = [p for p, _ in ds.samples]
        data[split] = {"paths": paths, "labels": np.array([y for _, y in ds.samples]),
                       "objects": [observe_objects(detector.detect(Image.open(p))) for p in paths]}
    ood_paths = sorted(p for p in args.ood_dir.expanduser().iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    data["ood"] = {"paths": ood_paths, "objects": [observe_objects(detector.detect(Image.open(p))) for p in ood_paths]}

    prior = np.bincount(data["train"]["labels"], minlength=k) / len(data["train"]["labels"])
    tables = count_tables(data["train"]["objects"], data["train"]["labels"], k, [len(n["states"]) for n in OBJECTS])
    net = {
        "classes": classes,
        "none_label": NONE,
        "class_prior": prior.tolist(),
        "p_none": args.p_none,
        "nodes": [{"name": node["name"], "labels": node["labels"], "states": node["states"],
                   **({"bins": PEOPLE_BINS} if node["name"] == "people" else {}),
                   "table": np.round(table, 4).tolist()}  # rows: classes, columns: states
                  for node, table in zip(OBJECTS, tables)],
        "scene": {},
        "typicality": {},
    }
    print_tables("P(detected | class), training images:", OBJECTS, tables, {"yes"}, classes)

    # Every exported classifier: its outputs, its scene tables and its Gaussian mixture table
    runs = {}
    for model in (base_name(m) for m in MODELS):
        if not (DEMO_MODELS_DIR / f"{model}.onnx").exists():
            continue
        runs[model] = {split: dict(data[split]) for split in ("train", "val", "test", "ood")}
        groups = None
        for d in runs[model].values():
            d["vit"], d["typical"], shares, groups = run_classifier(model, d["paths"])
            d["scene"] = [observe_scene(s, groups) for s in shares] if shares is not None else None
        if groups:
            scene_tables = count_tables(runs[model]["train"]["scene"], runs[model]["train"]["labels"], k,
                                        [len(SCENE_STATES)] * len(SCENE))
            net["scene"][model] = {
                "groups": SCENE, "bins": SCENE_BINS, "states": SCENE_STATES,
                "nodes": [{"name": name, "group": groups.index(name), "table": np.round(t, 4).tolist()}
                          for name, t in zip(SCENE, scene_tables)],
            }
            print_tables(f"\n{model}: P(scene | class), training images:",
                         [{"name": n, "states": SCENE_STATES} for n in SCENE], scene_tables, {"a lot"}, classes)
        for d in runs[model].values():
            d["evidence"] = [{"vit": v, "objects": o, "scene": d["scene"][i] if d["scene"] else None, "typical": t}
                             for i, (v, o, t) in enumerate(zip(d["vit"], d["objects"], d["typical"]))]
        p_known = (runs[model]["val"]["typical"].sum() + 1) / (len(runs[model]["val"]["typical"]) + 2)
        p_none = (runs[model]["ood"]["typical"].sum() + 1) / (len(runs[model]["ood"]["typical"]) + 2)
        net["typicality"][model] = {"known": round(float(p_known), 4), "none": round(float(p_none), 4)}

    net["weights"] = fit_weights(net, runs)
    print(f"\nWeights fitted on the validation images: ViT {net['weights']['vit']}, "
          f"objects {net['weights']['objects']}, scene {net['weights']['scene']}")

    unweighted = {**net, "weights": {"vit": 1, "objects": 1, "scene": 1}}
    for model, r in runs.items():
        t = net["typicality"][model]
        print(f"\n{model}: P(typical | one of the classes) = {t['known']:.3f}, P(typical | none) = {t['none']:.3f}")
        for split in ("train", "val", "test"):
            d = r[split]
            print(f"  {split} ({len(d['labels'])} images)")
            if split == "train":  # only to see whether the scene tables are optimistic on the images they came from
                report("scene alone", posteriors(unweighted, model, d, ("scene",)), d["labels"], k)
                continue
            report("ViT alone (its own probabilities)", posteriors(unweighted, model, d, ("vit",)), d["labels"], k)
            report("ViT alone, calibrated", posteriors(net, model, d, ("vit",)), d["labels"], k)
            report("objects alone", posteriors(unweighted, model, d, ("objects",)), d["labels"], k)
            report("scene alone", posteriors(unweighted, model, d, ("scene",)), d["labels"], k)
            report("ViT + objects", posteriors(net, model, d, ("vit", "objects")), d["labels"], k)
            report("ViT + objects + scene", posteriors(net, model, d, ("vit", "objects", "scene")), d["labels"], k)
            full = posteriors(net, model, d, EVERYTHING)
            report("ViT + objects + scene + Gaussian mixture", full, d["labels"], k)
            vit_pick = d["vit"].argmax(axis=1)
            for i, p in enumerate(full):
                if p.argmax() != vit_pick[i] and p.argmax() < k:
                    name = f"{Path(d['paths'][i]).parent.name}/{Path(d['paths'][i]).name}"
                    print(f"      changed: {name} ViT {classes[vit_pick[i]]} -> network {classes[p.argmax()]}"
                          f" (true: {classes[d['labels'][i]]})")
        none = np.array([p[k] for p in posteriors(net, model, r["ood"], EVERYTHING)])
        print(f"  ood: {np.mean(none > 0.5):.0%} of {len(none)} images get P(none) > 50% (median {np.median(none):.0%})")

    NET_PATH.write_text(json.dumps(net, indent=1))
    print(f"\nWrote {NET_PATH}")


if __name__ == "__main__":
    main()
