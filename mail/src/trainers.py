import os
import pandas as pd
from tqdm.auto import tqdm
import torch as to
from torch import nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import SequentialLR
from torch.utils.tensorboard import SummaryWriter
from .pydanticmodels import configall
from .loss import CELpen

from .utils import batch_scores, statsWriter, loadJSON, cosine_schedule, report_stats
from .dataset import tokenDataset, hugFaceDataset


def model_epoch(
    model: nn.Module,
    loss_fun: nn.Module,
    dataloader: DataLoader,
    nloader: int,
    scores: to.Tensor,
    train: bool,
    device: str,
    optimizer: to.optim.Optimizer = None,
    schedule: SequentialLR = None,
    mode: str = "spam_nav",
):
    """A model epoch iteration might be for training or testing epochs

    Args:
        model (to.nn.Module): model to optimize
        optimizer (to.optim.Optimizer): optimizer for the model
        schedule (SequentialLR): scheduler for the optimizer
        dataloader (DataLoader): dataloader for the data
        nloader (int): number of steps in epoch
        scores (to.Tensor): tensor to store scores
        mode (str): transformer model
    """
    for _, data in enumerate(tqdm(dataloader)):
        if mode != "huggingface":
            tokens, attention, label, _, _ = data
            tokens = tokens.to(device)
            attention = attention.to(device)
            label = label.to(device)
        else:
            tokens = data["input_ids"].to(device)
            attention = data["attention_mask"].to(device)
            label = data["label"].to(device)
        if train:
            optimizer.zero_grad()
        pred_label = model(tokens, attention)
        loss = loss_fun(pred_label, 1 * label)
        [acc, rec, pre, fsc] = batch_scores(pred_label, label)
        scores[0, 0] += loss / nloader
        scores[0, 1] += loss**2 / nloader
        scores[1, 0] += acc / nloader
        scores[1, 1] += acc**2 / nloader
        scores[2, 0] += rec / nloader
        scores[2, 1] += rec**2 / nloader
        scores[3, 0] += pre / nloader
        scores[3, 1] += pre**2 / nloader
        scores[4, 0] += fsc / nloader
        scores[4, 1] += fsc**2 / nloader
        if train:
            loss.backward()
            optimizer.step()
            schedule.step()


def train_encoder_transformer(model: nn.Module, tc: configall, ng: int, device: str):
    """Train the autoencoder

    Args:
        model (nn.Module): model to train
        tc (traintic): pydantic model with all the training info
        ng (int): number of gpus
        device (str): device to be used
    """
    if ng > 1:
        print(f"Using DataParallel with {ng} GPUs")
        model = nn.DataParallel(model)
    elif ng == 0:
        print("Using CPU")
    else:
        print("Using single GPU")
    os.makedirs("data/pt_models", exist_ok=True)
    bow = loadJSON(tc.bowpath)
    if tc.mode != "huggingface":
        with open(tc.bowrules,"r") as f:
            rules = f.read()
            rules = rules.split("\n")[:-1]
    model.to(device)
    name = tc.training.name
    if tc.training.name == "":
        name = "prueba"
    writer = SummaryWriter("data/runs/" + name)
    if tc.mode != "huggingface":
        train_dataset = tokenDataset(
            tc.training.csv_train,
            bow,
            rules,
            tc.length,
            tokenized=eval(tc.training.tokenized),
            masking=True,
        )
        val_dataset = tokenDataset(
            tc.training.csv_val,
            bow,
            rules,
            tc.length,
            tokenized=eval(tc.training.tokenized),
        )
    else:
        train_dataset = hugFaceDataset(
            tc.training.csv_train,
            tc.length,
            tc.bowpath,
            tc.bowrules,
            tc.huggingface.pretrain,
        )
        val_dataset = hugFaceDataset(
            tc.training.csv_val,
            tc.length,
            tc.bowpath,
            tc.bowrules,
            tc.huggingface.pretrain,
        )
    if ng == 0:
        ng = 1
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=tc.training.batch_size * ng,
        shuffle=True,
        num_workers=tc.training.numworkers * ng,
        pin_memory=True,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=tc.training.batch_size * ng,
        shuffle=False,
        pin_memory=True,
        num_workers=tc.training.numworkers * ng,
    )
    nloader = len(train_dataloader)
    nvloader = len(val_dataloader)
    totalsteps = nloader * tc.training.epochs
    pvloss = to.Tensor([to.inf]).to(device)
    ptloss = to.Tensor([to.inf]).to(device)
    if tc.mode != "spam_nav" and tc.mode != "dense":
        loss_fun = nn.CrossEntropyLoss(label_smoothing=0.1)
    else:
        print("*"*20)
        print("Using Penalized Cross-entropy")
        print("*"*20)
        loss_fun = CELpen(model, tc.penal)
    optimizer = to.optim.AdamW(model.parameters(), lr=tc.training.lr)
    schedule = cosine_schedule(optimizer, int(0.1 * totalsteps), totalsteps)
    for i in range(tc.training.epochs):
        model.train()
        scores = to.zeros([5, 2]).to(device)
        model_epoch(
            model,
            loss_fun,
            train_dataloader,
            nloader,
            scores,
            True,
            device,
            optimizer,
            schedule,
            tc.mode,
        )
        statsWriter(writer, i, nloader, "train", scores)
        model.eval()
        with to.no_grad():
            vscores = to.zeros([5, 2]).to(device)
            model_epoch(
                model,
                loss_fun,
                val_dataloader,
                nvloader,
                vscores,
                False,
                device,
                mode=tc.mode,
            )
        if vscores[0, 0] < pvloss:
            to.save(model.state_dict(), "data/pt_models/{}.pt".format(name))
            pvloss = vscores[0, 0]
        statsWriter(writer, i, nvloader, "validation", vscores)
        epsilon = to.abs(scores[0, 0] - ptloss)
        ptloss = scores[0, 0]
        writer.add_scalar(
            "train/Error", epsilon.detach().item(), (i + 1) * len(train_dataloader) + 1
        )
        report_stats(i, vscores, scores)
        if epsilon.detach().item() < tc.training.eps:
            print("Error tolerance met. Finishing training...")
            break


def test_encoder_transformer(model: nn.Module, tt: configall, ng: int, device: str):
    """Test the transformers

    Args:
        model (nn.Module): model to test
        tt (configall): pydantic model with all the relevant info
        ng (int): number of gpus
    """
    if ng > 1:
        print(f"Using DataParallel with {ng} GPUs")
        model = nn.DataParallel(model)
    elif ng == 0:
        print("Using CPU")
    else:
        print("Using single GPU")
    if ng==0:
        ng = 1
    model.to(device)
    bow = loadJSON(tt.bowpath)
    if tt.mode != "huggingface":
        with open(tt.bowrules,"r") as f:
            rules = f.read()
            rules = rules.split("\n")[:-1]
    for textfile in tt.testing.csv_test:
        print("*"*20)
        print("Testing file: ", textfile)
        print("*"*20)
        if tt.mode != "huggingface":
            test_dataset = tokenDataset(
                textfile,
                bow,
                rules,
                tt.length,
                tokenized=tt.testing.tokenized,
            )
        else:
            test_dataset = hugFaceDataset(
                textfile,
                tt.length,
                tt.bowpath,
                tt.bowrules,
                tt.huggingface.pretrain,
            )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=ng * tt.testing.batch_size,
            pin_memory=True,
            num_workers=ng * tt.testing.numworkers,
        )
        nvloader = len(test_dataloader)
        if tt.mode != "spam_nav" and tt.mode != "dense":
            loss_fun = nn.CrossEntropyLoss(label_smoothing=0.1)
        else:
            print("*"*20)
            print("Using Penalized Cross-entropy")
            print("*"*20)
            loss_fun = CELpen(model, tt.penal)
        with to.no_grad():
            vscores = to.zeros([5, 2]).to(device)
            model_epoch(
                model,
                loss_fun,
                test_dataloader,
                nvloader,
                vscores,
                False,
                device,
                mode = tt.mode,
            )
            report_stats(0, vscores)


def pretrain_encoder(model: nn.Module, tc: configall, ng: int, device: str):
    """Train the autoencoder

    Args:
        model (nn.Module): model to train
        tc (traintic): configuration for training
        ng (int): number of gpus
    """
    if ng > 1:
        print(f"Using DataParallel with {ng} GPUs")
        model = nn.DataParallel(model)
    elif ng == 0:
        print("Using CPU")
    else:
        print("Using single GPU")
    if ng==0:
        ng =1
    model.to(device)
    os.makedirs("data/pt_models", exist_ok=True)
    bow = loadJSON(tc.bowpath)
    if tc.mode != "huggingface":
        with open(tc.bowrules,"r") as f:
            rules = f.read()
            rules = rules.split("\n")[:-1]
    name = tc.pretraining.name
    if tc.pretraining.name == "":
        name = "prueba"
    writer = SummaryWriter("data/runs/" + name)
    if tc.mode != "huggingface":
        train_dataset = tokenDataset(
            tc.training.csv_train,
            bow,
            rules,
            tc.length,
            tokenized=eval(tc.training.tokenized),
            masking=True,
        )
        val_dataset = tokenDataset(
            tc.training.csv_val,
            bow,
            rules,
            tc.length,
            tokenized=eval(tc.training.tokenized),
        )
    else:
        train_dataset = hugFaceDataset(
            tc.training.csv_train,
            tc.length,
            tc.bowpath,
            tc.bowrules,
            tc.huggingface.pretrain,
        )
        val_dataset = hugFaceDataset(
            tc.training.csv_val,
            tc.length,
            tc.bowpath,
            tc.bowrules,
            tc.huggingface.pretrain,
        )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=tc.pretraining.batch_size,
        shuffle=True,
        num_workers=tc.pretraining.numworkers,
        pin_memory=True,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=tc.pretraining.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=tc.pretraining.numworkers,
    )
    pvloss = to.Tensor([2]).to(device)
    ptloss = to.Tensor([2]).to(device)
    loss_fun = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = to.optim.AdamW(model.parameters(), lr=tc.pretraining.lr)
    for i in range(tc.pretraining.epochs):
        model.train()
        total_loss: to.Tensor = to.Tensor([0]).to(device)
        accuracy: to.Tensor = to.Tensor([0]).to(device)
        for _, data in enumerate(tqdm(train_dataloader)):
            if tc.mode != "huggingface":
                tokens, _, _, masked_text, attention_mask = data
                tokens = tokens.to(device)
                attention_mask = attention_mask.to(device)
                masked_text = masked_text.to(device)
            else:
                tokens = data["input_ids"].to(device)
                attention_mask = data["attention_mask_mask"].to(device)
                masked_text = data["mask_tokens"].to(device)
            lbatch = len(tokens)
            olabel = to.zeros([lbatch, tc.length, len(bow)]).to(device)
            for k in range(lbatch):
                for l in range(tc.length):
                    olabel[k][l][tokens[k][l]] = 1.0
            optimizer.zero_grad()
            pred_label = model(masked_text, attention_mask)
            loss = loss_fun.forward(pred_label, olabel)
            flabels = to.argmax(pred_label, dim=2)
            tlabels = to.argmax(olabel, dim=2)
            tp = len(to.argwhere(tlabels == flabels))
            accuracy += (tp / (tc.length * lbatch)) / len(train_dataloader)
            total_loss += loss / len(train_dataloader)
            loss.backward()
            optimizer.step()
        writer.add_scalar(
            "pretrain/MeanCrossEntropy",
            total_loss.detach().item(),
            (i + 1) * len(train_dataloader) + 1,
        )
        writer.add_scalar(
            "pretrain/Accuracy",
            accuracy.detach().item(),
            (i + 1) * len(train_dataloader) + 1,
        )
        model.eval()
        with to.no_grad():
            total_vloss: to.Tensor = to.Tensor([0]).to(device)
            for _, vdata in enumerate(tqdm(val_dataloader)):
                if tc.mode != "huggingface":
                    vtokens, _, _, vmasked_text, vattention_mask = vdata
                    vtokens = vtokens.to(device)
                    vattention_mask = vattention_mask.to(device)
                    vmasked_text = vmasked_text.to(device)
                else:
                    vtokens = vdata["input_ids"].to(device)
                    vattention_mask = vdata["attention_mask_mask"].to(device)
                    vmasked_text = vdata["mask_tokens"].to(device)
                lbatch = len(vtokens)
                volabel = to.zeros([lbatch, tc.length, len(bow)]).to(device)
                for k in range(lbatch):
                    for l in range(tc.length):
                        volabel[k][l][vtokens[k][l]] = 1.0
                vpred_label = model(vmasked_text, vattention_mask)
                vloss = loss_fun.forward(vpred_label, volabel)
                total_vloss += vloss / len(val_dataloader)
        if total_vloss < pvloss:
            to.save(model.state_dict(), "data/pt_models/{}.pt".format(name))
            pvloss = total_vloss
        print(
            "Epoch: {}, training_loss: {},  validation_loss: {}, train_accuracy : {}".format(
                i,
                round(total_loss.item(), 6),
                round(total_vloss.item(), 6),
                round(accuracy.item(), 6),
            )
        )
        writer.add_scalar(
            "prevalidation/Loss",
            (total_vloss).detach().item(),
            (i + 1) * len(train_dataloader) + 1,
        )
        epsilon = to.abs(total_loss - ptloss)
        ptloss = total_loss
        writer.add_scalar(
            "pretrain/Error",
            epsilon.detach().item(),
            (i + 1) * len(train_dataloader) + 1,
        )
        if epsilon.detach().item() < tc.pretraining.eps:
            print("Error tolerance met. Finishing training...")
            break
