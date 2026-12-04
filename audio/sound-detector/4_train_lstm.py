"""Train the LSTM, save the best one on validation and draw the curves."""
import json
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from features import ROOT, class_names, load_config
from dataset import Windows
from model import create_model


def class_weights(y, n_classes):
    """More weight for classes with few examples (square root, so as not to overdo it)."""
    counts = np.bincount(y, minlength=n_classes)
    weights = np.sqrt(counts.sum() / (n_classes * counts))
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def train_model(cfg, train, val, seed, verbose=True):
    e = cfg["training"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_classes = len(class_names(cfg))

    model = create_model(cfg, n_classes)
    train_mfcc = train.mfcc()
    model.mean.copy_(torch.from_numpy(train_mfcc.mean(axis=(0, 1))))
    model.std.copy_(torch.from_numpy(train_mfcc.std(axis=(0, 1))))
    x_val, y_val = torch.from_numpy(val.mfcc()), torch.from_numpy(val.y)
    y_train = torch.from_numpy(train.y)

    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train.y, n_classes))
    optim = torch.optim.AdamW(model.parameters(), lr=e["learning_rate"],
                              weight_decay=e["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, e["max_epochs"])

    history, best_f1, best_state, best_epoch = [], -1.0, None, 0
    for epoch in range(1, e["max_epochs"] + 1):
        model.train()
        x = torch.from_numpy(train.augmented_mfcc(rng))
        loss_sum, hits = 0.0, 0
        for idx in torch.randperm(len(x)).split(e["batch_size"]):
            logits = model(x[idx])
            error = loss_fn(logits, y_train[idx])
            optim.zero_grad()
            error.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            loss_sum += error.item() * len(idx)
            hits += (logits.argmax(1) == y_train[idx]).sum().item()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            logits = model(x_val)
        pred = logits.argmax(1)
        h = {"epoch": epoch,
             "loss_train": loss_sum / len(x), "loss_val": loss_fn(logits, y_val).item(),
             "acc_train": hits / len(x), "acc_val": (pred == y_val).float().mean().item(),
             "f1_val": f1_score(val.y, pred.numpy(), average="macro", zero_division=0)}
        history.append(h)
        if h["f1_val"] > best_f1:
            best_f1, best_epoch = h["f1_val"], epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"epoch {epoch:3d}  loss {h['loss_train']:.3f}/{h['loss_val']:.3f}  "
                  f"accuracy {h['acc_train']:.3f}/{h['acc_val']:.3f}  macro F1 val {h['f1_val']:.3f}")
        if epoch - best_epoch >= e["patience"]:
            if verbose:
                print(f"Stopped at epoch {epoch}: {e['patience']} epochs without improving.")
            break
    model.load_state_dict(best_state)
    return model, history, best_f1, best_epoch


def draw_curves(history, best_epoch, path):
    from style import BLUE, ORANGE, SOFT_INK, plt
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, title, keys in ((axes[0], "Loss (lower is better)", ("loss_train", "loss_val")),
                            (axes[1], "Accuracy (higher is better)", ("acc_train", "acc_val")),
                            (axes[2], "Macro F1 on validation", (None, "f1_val"))):
        for key, color, name in zip(keys, (BLUE, ORANGE), ("train", "validation")):
            if key:
                ax.plot(epochs, [h[key] for h in history], color=color, label=name)
        ax.axvline(best_epoch, color=SOFT_INK, linewidth=1, linestyle=":")
        ax.set(title=title, xlabel="epoch")
        ax.grid(axis="y")
    axes[0].legend(frameon=False)
    axes[2].annotate(f"saved model\n(epoch {best_epoch})", (best_epoch, axes[2].get_ylim()[0]),
                     xytext=(5, 8), textcoords="offset points", color=SOFT_INK)
    fig.savefig(path)


def main():
    cfg = load_config()
    torch.set_num_threads(4)
    train, val = Windows("train", cfg), Windows("validation", cfg)
    t = time.time()
    model, history, f1, epoch = train_model(cfg, train, val, cfg["training"]["seed"])
    n = sum(p.numel() for p in model.parameters())
    print(f"\nBest epoch: {epoch}, macro F1 on validation {f1:.3f}. "
          f"{n} parameters. Time: {time.time() - t:.0f} s")

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "models/lstm.pt")
    with open(ROOT / "results/lstm_history.json", "w") as f:
        json.dump({"best_epoch": epoch, "history": history}, f, indent=1)
    draw_curves(history, epoch, ROOT / "results/lstm_curves.png")
    print("Saved models/lstm.pt and results/lstm_curves.png")


if __name__ == "__main__":
    main()
