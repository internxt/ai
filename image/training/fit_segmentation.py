"""Teach the ViT to segment: a linear head on its patch tokens that reproduces the teacher's map.

    python training/segmentation_teacher.py          # once: labels every image -> runs/segmentation_labels.npz
    python training/fit_segmentation.py --model deit_tiny

The ViT stays frozen, so the classification doesn't change. Each of the 196 patch tokens of one block
goes through a Linear(192 -> groups); the target is the share of each group inside that 16x16 patch,
according to the teacher. The block whose tokens segment best (mIoU against the teacher on the
validation images) is the one kept. Saved in the checkpoint as "segmentation"; training the ViT again
removes it, like the Gaussian mixture.

Run it after fit_gmm.py and before export_onnx.py.
"""

import argparse

import numpy as np
import torch
from PIL import Image

from common import MODELS, checkpoint_path, eval_transform, get_device, load_checkpoint
from segmentation_teacher import CACHE_PATH, GROUP_NAMES, group_shares

CANDIDATE_LAYERS = [2, 4, 6, 8, 11]  # block outputs to try; 11 is the last block


def parse_args():
    parser = argparse.ArgumentParser(description="Train the segmentation head of a trained model.")
    parser.add_argument("--model", choices=MODELS, default="deit_tiny")
    parser.add_argument("--epochs", type=int, default=30)
    return parser.parse_args()


@torch.no_grad()
def patch_tokens(model, paths, transform, layer, device, batch_size=32):
    """Patch tokens [N, 196, dim] at the output of block `layer`, on the CPU."""
    captured = []
    hook = model.blocks[layer].register_forward_hook(lambda m, i, out: captured.append(out))
    tokens = []
    try:
        for start in range(0, len(paths), batch_size):
            x = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths[start:start + batch_size]])
            captured.clear()
            model.forward_features(x.to(device))
            tokens.append(captured[0][:, model.num_prefix_tokens:].float().cpu())
    finally:
        hook.remove()
    return torch.cat(tokens)


def train_head(x, target, epochs, seed=0):
    """Linear head on standardized tokens, trained on the teacher's soft shares. Returns (weight, bias)
    with the standardization folded in, so the head works on raw tokens."""
    torch.manual_seed(seed)
    x, target = x.reshape(-1, x.shape[-1]), target.reshape(-1, target.shape[-1])
    mean, std = x.mean(dim=0), x.std(dim=0) + 1e-6
    head = torch.nn.Linear(x.shape[1], target.shape[1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
    z = (x - mean) / std
    for _ in range(epochs):
        for idx in torch.randperm(len(z)).split(4096):
            loss = -(target[idx] * head(z[idx]).log_softmax(dim=-1)).sum(dim=-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        weight = head.weight / std
        bias = head.bias - (head.weight * mean / std).sum(dim=1)
    return weight, bias


def evaluate(x, target, weight, bias):
    """Patch accuracy and mean IoU against the teacher's majority group of each patch."""
    with torch.no_grad():
        pred = (x.reshape(-1, x.shape[-1]) @ weight.T + bias).argmax(dim=-1)
    truth = target.reshape(-1, target.shape[-1]).argmax(dim=-1)
    ious = []
    for g in range(target.shape[-1]):
        union = ((pred == g) | (truth == g)).sum().item()
        ious.append(((pred == g) & (truth == g)).sum().item() / union if union else float("nan"))
    return (pred == truth).float().mean().item(), float(np.nanmean(ious)), ious


def main():
    args = parse_args()
    device = get_device()
    path = checkpoint_path(args.model)
    model, checkpoint = load_checkpoint(path)  # the checkpoint stays on the CPU so it can be saved back as is
    model.to(device)
    transform = eval_transform(checkpoint["img_size"], checkpoint["mean"], checkpoint["std"])

    cache = np.load(CACHE_PATH)
    splits = cache["splits"]
    shares = torch.from_numpy(group_shares(cache["maps"], list(cache["names"])))  # [N, 196, groups]
    group_names = GROUP_NAMES
    data = {s: (list(cache["paths"][splits == s]), shares[torch.from_numpy(splits == s)]) for s in ("train", "val", "test")}

    print(f"Groups: {group_names}")
    best = None
    for layer in CANDIDATE_LAYERS:
        x = {s: patch_tokens(model, data[s][0], transform, layer, device) for s in ("train", "val")}
        weight, bias = train_head(x["train"], data["train"][1], args.epochs)
        acc, miou, _ = evaluate(x["val"], data["val"][1], weight, bias)
        print(f"  block {layer:2d}: val patch accuracy {acc:.1%}, mIoU {miou:.3f}")
        if best is None or miou > best[0]:
            best = (miou, layer, weight, bias)
    _, layer, weight, bias = best

    x_test = patch_tokens(model, data["test"][0], transform, layer, device)
    acc, miou, ious = evaluate(x_test, data["test"][1], weight, bias)
    print(f"Kept block {layer}. Test against the teacher: patch accuracy {acc:.1%}, mIoU {miou:.3f}")
    print("  IoU per group: " + ", ".join(f"{g} {iou:.2f}" for g, iou in zip(group_names, ious)))

    checkpoint["segmentation"] = {"groups": group_names, "layer": layer, "weight": weight, "bias": bias,
                                  "test_patch_accuracy": acc, "test_miou": miou}  # against the teacher
    torch.save(checkpoint, path)
    print(f"Saved the segmentation head in {path}")


if __name__ == "__main__":
    main()
