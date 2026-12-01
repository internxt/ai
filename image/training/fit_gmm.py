"""Fit the Gaussian mixture on the [CLS] descriptors of a trained model and add it to its checkpoint.

The mixture models what the training images look like to the model, so the demo can flag an image that
looks like none of the classes (see gaussian_mixture.py). The threshold is set on the validation images,
which are real images of the classes the model never trained on: by default 5% of them fall below it.

Run it after train.py (training again overwrites the checkpoint, mixture included) and before export_onnx.py:
    python training/fit_gmm.py --model deit_tiny
    python training/fit_gmm.py --model deit_tiny --ood-dir ~/Pictures/not_sports
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from common import DATA_DIR, MODELS, checkpoint_path, descriptor, eval_transform, get_device, load_checkpoint
from gaussian_mixture import GaussianMixture

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Fit the Gaussian mixture of a trained model.")
    parser.add_argument("--model", choices=MODELS, default="deit_tiny")
    parser.add_argument("--val-reject", type=float, default=0.05,
                        help="share of the validation images (all real images of the classes) allowed below the threshold")
    parser.add_argument("--ood-dir", type=Path,
                        help="optional folder of images of none of the classes, to see how many get flagged")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


class FlatFolder(Dataset):
    """The images straight inside a folder, without class subfolders. The label is always -1."""

    def __init__(self, folder, transform):
        self.paths = sorted(p for p in folder.expanduser().iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.paths:
            raise ValueError(f"No images in {folder}")
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), -1


def extract(model, dataset, batch_size, device):
    """[CLS] descriptors and labels of every image in the dataset, on the CPU."""
    descriptors, labels = [], []
    for images, targets in DataLoader(dataset, batch_size=batch_size):
        descriptors.append(descriptor(model, images.to(device)).cpu())
        labels.append(targets)
    return torch.cat(descriptors), torch.cat(labels)


def report(name, scores, threshold):
    flagged = scores < threshold
    print(f"  {name:5s} {flagged.sum().item():3d} of {len(scores):3d} flagged ({flagged.float().mean():5.1%})"
          f" | median log p(x) {scores.median():.1f}")


@torch.no_grad()
def main():
    args = parse_args()
    device = get_device()
    path = checkpoint_path(args.model)
    model, checkpoint = load_checkpoint(path)  # the checkpoint stays on the CPU so it can be saved back as is
    model.to(device)
    classes = checkpoint["classes"]
    # The same preprocessing as at inference, no augmentation
    transform = eval_transform(checkpoint["img_size"], checkpoint["mean"], checkpoint["std"])

    def split(name):
        dataset = datasets.ImageFolder(DATA_DIR / name, transform=transform)
        if dataset.classes != classes:
            raise ValueError(f"{name} has classes {dataset.classes}, the model was trained on {classes}")
        return extract(model, dataset, args.batch_size, device)

    train_x, train_y = split("train")
    gmm, shrinkage = GaussianMixture.fit(train_x, train_y, len(classes))
    print(f"Fitted {len(classes)} Gaussians on {len(train_x)} training descriptors of {train_x.shape[1]} dims "
          f"(covariance shrinkage {shrinkage:.2f})")

    # Threshold: the score below which only val_reject of the validation images fall
    val_x, _ = split("val")
    val_scores = gmm(val_x)
    threshold = torch.quantile(val_scores, args.val_reject).item()
    test_x, test_y = split("test")
    print(f"Threshold log p(x) = {threshold:.1f}. Images below it are flagged as none of the classes:")
    report("train", gmm(train_x), threshold)
    report("val", val_scores, threshold)
    report("test", gmm(test_x), threshold)

    # Sanity check: the Gaussians alone, used as a classifier, should agree with the labels
    gmm_acc = (gmm.log_joint(test_x).argmax(dim=1) == test_y).float().mean()
    print(f"Gaussian mixture as a classifier, test acc: {gmm_acc:.1%}")

    if args.ood_dir:
        ood = FlatFolder(args.ood_dir, transform)
        ood_scores = gmm(extract(model, ood, args.batch_size, device)[0])
        report("ood", ood_scores, threshold)
        for p, score in zip(ood.paths, ood_scores.tolist()):
            if score >= threshold:
                print(f"    not flagged: {p.name} (log p(x) {score:.1f})")

    checkpoint["gmm"] = {
        "params": gmm.params,
        "threshold": threshold,
        "val_scores": sorted(val_scores.tolist()),  # lets the demo say how typical an image is
    }
    torch.save(checkpoint, path)
    print(f"Saved the mixture in {path}")


if __name__ == "__main__":
    main()
