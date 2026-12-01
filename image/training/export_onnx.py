"""Export a model trained by train.py to ONNX for the browser demo and check it against PyTorch.

Writes app_demo/models/<model>.onnx and app_demo/models/<model>.json (classes and preprocessing the
browser needs). The ONNX inputs:
    input           [1, 3, 224, 224]  the normalized image
    target          [1]               class to explain in class_saliency, -1 = the predicted class
and outputs:
    logits          [1, classes]
    saliency        [1, 1, 14, 14]    attention rollout, the same for every class
    class_saliency  [1, 1, 14, 14]    gradient-weighted attention rollout for the target class
    segmentation    [1, groups, 14, 14]  share of each group (grass, road...) in each patch, only if
                                      fit_segmentation.py was run on the checkpoint
    log_likelihood  [1]               Gaussian mixture score, only if fit_gmm.py was run on the checkpoint

Usage (from any folder), after train.py, fit_gmm.py and fit_segmentation.py:
    python training/export_onnx.py --model deit_tiny
"""

import argparse
import json
import os
import time

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils.data import DataLoader
from torchvision import datasets

from common import (DATA_DIR, DEMO_MODELS_DIR, MODELS, base_name, checkpoint_path, descriptor, eval_transform,
                    load_checkpoint)
from gaussian_mixture import GaussianMixture

# Tensor names inside the ONNX file; the browser reads them from the .json
INPUT_NAME = "input"
TARGET_NAME = "target"
LOGITS_NAME = "logits"
SALIENCY_NAME = "saliency"
CLASS_SALIENCY_NAME = "class_saliency"
SEGMENTATION_NAME = "segmentation"
LOG_LIKELIHOOD_NAME = "log_likelihood"


def parse_args():
    parser = argparse.ArgumentParser(description="Export a trained model to app_demo/models/.")
    parser.add_argument("--model", choices=MODELS, default="deit_tiny")
    return parser.parse_args()


class DemoModel(torch.nn.Module):
    """Everything the browser shows, from a single run of forward(image, target):

    - logits: the head's prediction.
    - saliency: attention rollout, how much the [CLS] token, the one that ends up classifying, draws from
      each 16x16 patch through all the layers -> [1, 1, 14, 14]. It is the same map for every class.
    - class_saliency: gradient-weighted attention rollout (Chefer et al., 2021) for the target class
      (-1 = the predicted one). The same chain through the layers, but each attention weight only counts
      as much as it raises log p(target) -> [1, 1, 14, 14]. It differs between classes.
    - segmentation (only with a segmentation head): what each patch shows (person, grass, road...), from
      a linear head on the patch tokens of one block -> [1, groups, 14, 14], probabilities per patch.
    - log_likelihood (only with a Gaussian mixture): how typical the image's [CLS] descriptor is of the
      training images. Low = looks like none of the classes.
    """

    def __init__(self, model, gmm=None, segmentation=None):
        super().__init__()
        if not isinstance(model, timm.models.vision_transformer.VisionTransformer):
            raise ValueError(f"Attention rollout needs a ViT with a [CLS] token, got {type(model).__name__}")
        self.model = model
        self.gmm = gmm
        self.attentions = []
        for block in model.blocks:
            # The fused kernel never materializes the attention weights; the plain path does
            block.attn.fused_attn = False
            block.attn.attn_drop.register_forward_hook(lambda m, i, out: self.attentions.append(out))
        self.segmentation = None
        if segmentation is not None:
            # Linear head on the patch tokens of one block, saved by fit_segmentation.py
            weight = torch.as_tensor(segmentation["weight"])
            self.segmentation = torch.nn.Linear(weight.shape[1], weight.shape[0])
            self.segmentation.weight.data.copy_(weight)
            self.segmentation.bias.data.copy_(torch.as_tensor(segmentation["bias"]))
            self.block_tokens = []
            model.blocks[segmentation["layer"]].register_forward_hook(lambda m, i, out: self.block_tokens.append(out))
        # The only gradients needed are with respect to the attention weights, never the model weights
        for p in self.parameters():
            p.requires_grad_(False)

    def output_names(self):
        names = [LOGITS_NAME, SALIENCY_NAME, CLASS_SALIENCY_NAME]
        names += [SEGMENTATION_NAME] if self.segmentation is not None else []
        return names + ([LOG_LIKELIHOOD_NAME] if self.gmm is not None else [])

    def forward(self, x, target):
        self.attentions.clear()
        if self.segmentation is not None:
            self.block_tokens.clear()
        with torch.enable_grad():
            # Makes the attention weights part of a graph that can be differentiated
            x = x.detach().requires_grad_(True)
            cls = descriptor(self.model, x)
            logits = self.model.head(cls)
            # Explain log p(class) rather than the raw logit: the logits tend to rise together, so their
            # gradients look alike for every class; log p only rises when the class gains over the others
            log_probs = logits.log_softmax(dim=-1)
            explained = torch.where(target < 0, logits.argmax(dim=-1), target)
            one_hot = torch.arange(logits.shape[-1]) == explained.unsqueeze(-1)
            grads = torch.autograd.grad((log_probs * one_hot).sum(), self.attentions)

        n = self.attentions[0].shape[-1]  # tokens: [CLS] + patches
        eye = torch.eye(n)
        rollout, relevance = eye, eye
        for attn, grad in zip(self.attentions, grads):
            attn = attn.detach()
            a = attn.mean(dim=1) + eye           # average the heads, add the residual connection
            a = a / a.sum(dim=-1, keepdim=True)  # rows sum to 1 again
            rollout = a @ rollout
            # Keep only the attention that helps the class (positive gradient x attention), average the heads
            relevance = relevance + (grad * attn).clamp(min=0).mean(dim=1) @ relevance
        grid = self.model.patch_embed.grid_size
        patches = slice(self.model.num_prefix_tokens, None)
        saliency = rollout[:, 0, patches].reshape(-1, 1, *grid)
        class_saliency = relevance[:, 0, patches].reshape(-1, 1, *grid)

        outputs = (logits.detach(), saliency, class_saliency)
        if self.segmentation is not None:
            tokens = self.block_tokens[0][:, patches].detach()                   # [B, 196, dim]
            probs = self.segmentation(tokens).softmax(dim=-1)                     # [B, 196, groups]
            outputs += (probs.transpose(1, 2).reshape(-1, probs.shape[-1], *grid),)
        if self.gmm is not None:
            outputs += (self.gmm(cls).detach(),)
        return outputs


def export_to_onnx(demo, onnx_path, img_size):
    """Export to a single .onnx file."""
    # Example inputs with the exact shapes the browser will send: 1 RGB image, 1 class index
    dummy = (torch.randn(1, 3, img_size, img_size), torch.tensor([-1]))
    # The exporters can't follow torch.autograd.grad, so first trace the forward and backward passes
    # into one plain graph of tensor operations, then export that graph
    traced = make_fx(lambda x, target: demo(x, target))(*dummy)
    torch.onnx.export(traced, dummy, onnx_path, input_names=[INPUT_NAME, TARGET_NAME],
                      output_names=demo.output_names(), opset_version=18, dynamo=True, external_data=False,
                      verbose=False)
    onnx.checker.check_model(onnx_path)
    print(f"Exported {onnx_path} ({os.path.getsize(onnx_path) / 1024**2:.1f} MB)")


def write_demo_config(config_path, checkpoint, grid):
    """Classes and preprocessing the browser needs (mean/std differ between models)."""
    config = {
        "model_name": checkpoint["model_name"],
        "classes": checkpoint["classes"],
        "img_size": checkpoint["img_size"],
        "mean": list(checkpoint["mean"]),
        "std": list(checkpoint["std"]),
        "input_name": INPUT_NAME,
        "output_name": LOGITS_NAME,
        "saliency": {
            "output_name": SALIENCY_NAME,
            "method": "attention_rollout",
            "grid": grid,  # patches per side (14 x 14 patches of 16 px)
        },
        "class_saliency": {
            "output_name": CLASS_SALIENCY_NAME,
            "target_name": TARGET_NAME,  # class index to explain, -1 = the predicted class
            "method": "gradient_weighted_rollout",
            "grid": grid,
        },
    }
    if "segmentation" in checkpoint:
        segmentation = checkpoint["segmentation"]
        config["segmentation"] = {
            "output_name": SEGMENTATION_NAME,
            "groups": segmentation["groups"],  # "other" last
            "grid": grid,
            "layer": segmentation["layer"],    # block whose patch tokens the head reads (0-based)
            # How often it agrees with the teacher (DETR panoptic) on the test images
            "test_patch_accuracy": round(segmentation.get("test_patch_accuracy", float("nan")), 3),
            "test_miou": round(segmentation.get("test_miou", float("nan")), 3),
        }
    if "gmm" in checkpoint:
        config["gaussian_mixture"] = {
            "output_name": LOG_LIKELIHOOD_NAME,
            "threshold": checkpoint["gmm"]["threshold"],  # below it: none of the classes
            # Scores of the validation images, to tell how typical an image is compared with them
            "validation_scores": [round(s, 2) for s in checkpoint["gmm"]["val_scores"]],
        }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Wrote {config_path}")


def compare_on_test_set(demo, onnx_path, checkpoint):
    """Run PyTorch and ONNX on every test image: same accuracy and (almost) the same outputs.

    Each image runs twice: explaining the predicted class (target -1) and its true class.
    """
    # Same preprocessing as evaluation in train.py and the browser: the whole image, no crop
    transform = eval_transform(checkpoint["img_size"], checkpoint["mean"], checkpoint["std"])
    test_ds = datasets.ImageFolder(DATA_DIR / "test", transform=transform)
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    names = demo.output_names()

    correct_pt, correct_onnx, times = 0, 0, []
    max_diff = dict.fromkeys(names, 0.0)
    for image, label in DataLoader(test_ds, batch_size=1):
        for target in (torch.tensor([-1]), label):
            outputs_pt = [t.numpy() for t in demo(image, target)]

            start = time.perf_counter()
            outputs_onnx = session.run(names, {INPUT_NAME: image.numpy(), TARGET_NAME: target.numpy()})
            times.append(time.perf_counter() - start)

            for name, pt, onnx_out in zip(names, outputs_pt, outputs_onnx):
                # Relative to the largest value: the maps are on very different scales
                diff = np.abs(pt - onnx_out).max() / max(np.abs(pt).max(), 1e-12)
                max_diff[name] = max(max_diff[name], float(diff))
        correct_pt += int(outputs_pt[0].argmax() == label.item())
        correct_onnx += int(outputs_onnx[0].argmax() == label.item())

    n = len(test_ds)
    print(f"Test acc PyTorch: {correct_pt / n:.1%}")
    print(f"Test acc ONNX:    {correct_onnx / n:.1%}")
    print("Max relative output difference: " + ", ".join(f"{name} {d:.1e}" for name, d in max_diff.items()))
    print(f"ONNX CPU time per image: {np.median(times) * 1000:.1f} ms")


def main():
    args = parse_args()
    model, checkpoint = load_checkpoint(checkpoint_path(args.model))
    gmm = None
    if "gmm" in checkpoint:
        gmm = GaussianMixture(**checkpoint["gmm"]["params"])
    else:
        print("No Gaussian mixture in the checkpoint (run fit_gmm.py first): exporting without log_likelihood")
    if "segmentation" not in checkpoint:
        print("No segmentation head in the checkpoint (run fit_segmentation.py): exporting without segmentation")
    demo = DemoModel(model, gmm, checkpoint.get("segmentation")).eval()

    # Write straight into the browser demo folder
    DEMO_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = str(DEMO_MODELS_DIR / f"{base_name(args.model)}.onnx")
    config_path = DEMO_MODELS_DIR / f"{base_name(args.model)}.json"

    export_to_onnx(demo, onnx_path, checkpoint["img_size"])
    write_demo_config(config_path, checkpoint, grid=model.patch_embed.grid_size[0])
    compare_on_test_set(demo, onnx_path, checkpoint)


if __name__ == "__main__":
    main()
