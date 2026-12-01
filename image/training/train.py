import argparse
import torch
from timm.data import resolve_model_data_config
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.datasets.folder import find_classes
from common import (DATA_DIR, HEADS, MODELS, checkpoint_path, create_model, eval_transform, get_device,
                    load_checkpoint, save_checkpoint)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained ViT on images/{train,val,test}.")
    parser.add_argument("--model", choices=MODELS, default="deit_tiny")
    parser.add_argument("--head", choices=HEADS, default="mlp",
                        help="classification head on the [CLS] token: MLP with one hidden layer, or one Linear layer")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1,
                        help="softens the targets so the model is less overconfident")
    parser.add_argument("--seed", type=int, default=42, help="fixed so runs are comparable between models")
    return parser.parse_args()


def train_transform(img_size, mean, std):
    """Random augmentations so the model doesn't memorize the training images."""
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def make_loaders(classes, img_size, mean, std, batch_size):
    """One loader per split. Labels come from the class folder names, so every split needs the same folders."""
    loaders = {}
    for split in ("train", "val", "test"):
        transform = train_transform(img_size, mean, std) if split == "train" else eval_transform(img_size, mean, std)
        dataset = datasets.ImageFolder(DATA_DIR / split, transform=transform)
        if dataset.classes != classes:
            raise ValueError(f"{split} has classes {dataset.classes}, expected {classes}")
        # Only the training images are shuffled
        loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=split == "train")
        print(f"{split}: {len(dataset)} images")
    return loaders


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()              # Reset gradients from the previous batch
        outputs = model(images)            # Forward pass: get predictions
        loss = criterion(outputs, labels)  # Compare predictions with the true labels
        loss.backward()                    # Backward pass: compute gradients
        optimizer.step()                   # Update the weights

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)

        total_loss += criterion(outputs, labels).item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = get_device()
    model_name = MODELS[args.model]
    print(f"Device: {device} | model: {model_name} | head: {args.head}")

    # Pretrained weights with the 1000-class ImageNet head replaced by a new one with one output per class folder
    classes, _ = find_classes(DATA_DIR / "train")
    model = create_model(model_name, num_classes=len(classes), pretrained=True, head=args.head).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Classes: {classes}")
    print(f"Parameters: {num_params / 1e6:.2f} M (~{num_params * 4 / 1024**2:.0f} MB in float32)")

    # Input size and normalization the pretrained weights expect
    data_config = resolve_model_data_config(model)
    img_size, mean, std = data_config["input_size"][1], data_config["mean"], data_config["std"]
    loaders = make_loaders(classes, img_size, mean, std, args.batch_size)

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    save_path = checkpoint_path(args.model)
    best_acc, best_loss = 0.0, float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, loaders["val"], criterion, device)

        # Keep the best epoch: highest val accuracy, lowest val loss as tie-breaker
        is_best = val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss)
        if is_best:
            best_acc, best_loss = val_acc, val_loss
            save_checkpoint(save_path, model, model_name, args.head, classes, img_size, mean, std)

        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"train loss {train_loss:.3f}, acc {train_acc:.1%} | "
              f"val loss {val_loss:.3f}, acc {val_acc:.1%}"
              f"{'  <- saved' if is_best else ''}")

    # Final test with the best epoch, not the last one
    best_model, _ = load_checkpoint(save_path, device)
    test_loss, test_acc = evaluate(best_model, loaders["test"], criterion, device)
    print(f"\nBest val acc: {best_acc:.1%}")
    print(f"Test acc: {test_acc:.1%} (loss {test_loss:.3f})")
    print(f"Saved to {save_path} ({save_path.stat().st_size / 1024**2:.1f} MB)")
    print(f"Next: python training/fit_gmm.py --model {args.model}, then training/export_onnx.py")


if __name__ == "__main__":
    main()
