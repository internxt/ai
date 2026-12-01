from pathlib import Path
import timm
import torch
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "images"
RUNS_DIR = ROOT / "runs"
DEMO_MODELS_DIR = ROOT / "app_demo" / "models"

MODELS = {
    "deit_tiny": "deit_tiny_patch16_224.fb_in1k",
    "vit_tiny": "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
}

HEADS = ("mlp", "linear")


def base_name(model_key):
    """File name for a model, e.g. "deit_tiny" -> "deit_tiny_patch16_224"."""
    return MODELS[model_key].split(".")[0]


def checkpoint_path(model_key):
    return RUNS_DIR / f"{base_name(model_key)}_best.pt"


def get_device():
    """Apple GPU (MPS) if available, otherwise CPU."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def create_model(model_name, num_classes, pretrained=False, head="mlp"):
    """The only place where the architecture is built, so training and export always match.

    head="mlp": the [CLS] output goes through an MLP with one hidden layer, like the head of the original ViT.
    head="linear": a single Linear layer, timm's default.
    """
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    if head == "mlp":
        dim = model.head.in_features
        model.head = torch.nn.Sequential(
            torch.nn.Linear(dim, dim),
            torch.nn.Tanh(),
            torch.nn.Linear(dim, num_classes),
        )
    elif head != "linear":
        raise ValueError(f"Unknown head {head!r}, expected one of {HEADS}")
    return model


def descriptor(model, images):
    """The [CLS] vector after the last block and the final norm: the deep visual descriptor of each image.

    It is what the head classifies (model.head(descriptor(model, x)) == model(x)): 192 numbers per image
    in the tiny models.
    """
    return model.forward_head(model.forward_features(images), pre_logits=True)


def eval_transform(img_size, mean, std):
    """Evaluation preprocessing: the whole image resized to img_size x img_size, nothing cropped.

    app_demo/js/analyze.js does the same in the browser.
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def save_checkpoint(path, model, model_name, head, classes, img_size, mean, std):
    """Weights plus everything needed to rebuild the model and preprocess its input."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": model_name,
        "head": head,
        "classes": classes,
        "img_size": img_size,
        "mean": mean,
        "std": std,
        "state_dict": model.state_dict(),
    }, path)


def load_checkpoint(path, device="cpu"):
    """Rebuild a model saved by train.py. Returns (model in eval mode, checkpoint dict)."""
    checkpoint = torch.load(path, map_location=device)
    head = checkpoint.get("head", "linear")
    model = create_model(checkpoint["model_name"], num_classes=len(checkpoint["classes"]), head=head)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint
