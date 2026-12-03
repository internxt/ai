import os
import numpy as np
import torch as to
from torch import nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, f1_score
from .constants import CHECKPOINT_DIR, RUNS_DIR
from .pydanticmodels import traintic
from .utils import cosine_schedule


def class_weights(labels: to.Tensor, nclasses: int) -> to.Tensor:
    counts = to.bincount(labels, minlength=nclasses).float().clamp(min=1)
    return len(labels) / (nclasses * counts)


def model_epoch(model: nn.Module, loss_fun: nn.Module, dataloader: DataLoader, train: bool, device: str,
                optimizer=None, schedule=None):
    total_loss = 0.0
    preds = []
    labels = []
    for *inputs, label in tqdm(dataloader, leave=False):
        inputs = [x.to(device) for x in inputs]
        label = label.to(device)
        if train:
            optimizer.zero_grad()
        pred_label = model(*inputs)
        loss = loss_fun(pred_label, label)
        if train:
            loss.backward()
            optimizer.step()
            schedule.step()
        total_loss += loss.item() * len(label)
        preds.append(to.argmax(pred_label, dim=1).cpu())
        labels.append(label.cpu())
    preds = to.cat(preds).numpy()
    labels = to.cat(labels).numpy()
    scores = {
        "loss": total_loss / len(labels),
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="macro"),
    }
    return scores, preds, labels


def fit(model: nn.Module, loss_fun: nn.Module, train_dataloader: DataLoader, val_dataloader: DataLoader,
        training: traintic, device: str):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    name = training.name
    writer = SummaryWriter(os.path.join(RUNS_DIR, name))
    totalsteps = len(train_dataloader) * training.epochs
    head = {n for n, _ in model.named_parameters() if n.startswith("head.")} if training.head_lr else set()
    groups = [{"params": [p for n, p in model.named_parameters() if n not in head]}]
    if head:
        groups.append({"params": [p for n, p in model.named_parameters() if n in head], "lr": training.head_lr})
    optimizer = to.optim.AdamW(groups, lr=training.lr)
    schedule = cosine_schedule(optimizer, int(0.1 * totalsteps), totalsteps)
    best = np.inf
    ptloss = np.inf
    checkpoint = os.path.join(CHECKPOINT_DIR, name + ".pt")
    for i in range(training.epochs):
        model.train()
        scores, _, _ = model_epoch(model, loss_fun, train_dataloader, True, device, optimizer, schedule)
        model.eval()
        with to.no_grad():
            vscores, _, _ = model_epoch(model, loss_fun, val_dataloader, False, device)
        for key in scores:
            writer.add_scalar("train/" + key, scores[key], i)
            writer.add_scalar("validation/" + key, vscores[key], i)
        saved = ""
        score = vscores["loss"] if training.select == "loss" else -vscores["f1"]
        if score < best:
            to.save(model.state_dict(), checkpoint)
            best = score
            saved = " -> saved"
        print(
            f"Epoch {i}: train loss {scores['loss']:.4f} acc {scores['accuracy']:.4f} f1 {scores['f1']:.4f} | "
            f"val loss {vscores['loss']:.4f} acc {vscores['accuracy']:.4f} f1 {vscores['f1']:.4f}{saved}"
        )
        epsilon = abs(scores["loss"] - ptloss)
        ptloss = scores["loss"]
        if epsilon < training.eps:
            print("Error tolerance met. Finishing training...")
            break
    print("Best checkpoint: " + checkpoint)
