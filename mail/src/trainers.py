import os
from tqdm.auto import tqdm
import torch as to
from torch import nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import SequentialLR
from torch.utils.tensorboard import SummaryWriter
from pydanticmodels import traintic, testic

from utils import batch_scores, statsWriter, loadJSON, cosine_schedule
from dataset import tokenDataset
from constants import DEVICE

def model_epoch(model: nn.Module, loss_fun: nn.Module,dataloader: DataLoader, nloader: int,
                scores: to.Tensor, train: bool, optimizer: to.optim.Optimizer = None,
                schedule: SequentialLR = None):
    """ A model epoch iteration might be for training or testing epochs

    Args:
        model (to.nn.Module): model to optimize 
        optimizer (to.optim.Optimizer): optimizer for the model
        schedule (SequentialLR): scheduler for the optimizer
        dataloader (DataLoader): dataloader for the data
        nloader (int): number of steps in epoch
        scores (to.Tensor): tensor to store scores 
    """
    for _, data in enumerate(tqdm(dataloader)):
        tokens, attention, label, _ , _= data
        label = label.to(DEVICE)
        tokens = tokens.to(DEVICE)
        attention = attention.to(DEVICE)
        if train:
            optimizer.zero_grad()
        pred_label = model(tokens, attention)
        loss = loss_fun.forward(pred_label,1.*label)
        [acc,rec,pre,fsc] = batch_scores(pred_label,label)
        scores[0,0] += loss/nloader; scores[0,1] += loss**2/nloader
        scores[1,0] += acc/nloader; scores[1,1] += acc**2/nloader
        scores[2,0] += rec/nloader; scores[2,1] += rec**2/nloader
        scores[3,0] += pre/nloader; scores[3,1] += pre**2/nloader
        scores[4,0] += fsc/nloader; scores[4,1] += fsc**2/nloader
        if train:
            loss.backward()
            optimizer.step()
            schedule.step()

def train_encoder_transformer(
        model : nn.Module, tc : traintic):
    """ Train the autoencoder

    Args:
        model (nn.Module): model to train
        tc (traintic): pydantic model with all the training info
    """
    
    os.makedirs("data/pt_models",exist_ok=True)
    bow = loadJSON(tc.bowpath)
    rules = loadJSON(tc.bowrules)
    model.to(DEVICE)
    name = tc.name
    if tc.name == "":
        name = "prueba"
    name=name+"_nl_{}_s_{}_d_{}_h_{}_l_{}".format(
        tc.nlayers, len(bow), tc.hidden_dim, tc.number_heads, tc.length
        )
    writer = SummaryWriter("data/runs/"+name)
    train_dataset    = tokenDataset(
        tc.csv_train, bow,rules, tc.length, tokenized = eval(tc.tokenized), masking=True
        )
    val_dataset      = tokenDataset(
        tc.csv_val, bow, rules, tc.length, tokenized = eval(tc.tokenized)
        )
    train_dataloader = DataLoader(
        train_dataset, batch_size = tc.batch_size, shuffle = True, num_workers = tc.numworkers, pin_memory = True
        )
    val_dataloader =  DataLoader(
        val_dataset, batch_size = tc.batch_size, shuffle = False, pin_memory = True, num_workers = tc.numworkers
        )
    nloader = len(train_dataloader)
    nvloader = len(val_dataloader)
    totalsteps = nloader*tc.epochs
    pvloss = to.Tensor([2]).to(DEVICE)
    ptloss = to.Tensor([2]).to(DEVICE)
    loss_fun = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer  = to.optim.Adam(model.parameters(),lr=tc.lr)
    schedule = cosine_schedule(optimizer,int(0.1*totalsteps),totalsteps)
    for i in range(tc.epochs):
        model.train()
        scores = to.zeros([5,2]).to(DEVICE)
        model_epoch(model, loss_fun, train_dataloader, nloader, scores, True, optimizer, schedule)
        statsWriter(writer,i,nloader,"train",scores)
        model.eval()
        with to.no_grad():
            vscores = to.zeros([5,2]).to(DEVICE)
            model_epoch(model, loss_fun, val_dataloader, nvloader, vscores, False)
        if vscores[0,0] < pvloss :
            to.save(model.state_dict(), "data/pt_models/{}.pt".format(name))
            pvloss = vscores[0,0]
        statsWriter(writer, i, nvloader, "validation", vscores)
        epsilon = to.abs(scores[0,0]-ptloss)
        ptloss = scores[0,0]
        writer.add_scalar('train/Error', epsilon.detach().item(),(i+1)*len(train_dataloader)+1)
        print("Epoch: {}, train_loss: {},  val_loss: {}, train_accuracy : {} ± {}, val_accuracy : {} ± {} ".format(
            i,
            round(scores[0,0].item(),5),
            round(vscores[0,0].item(),5),
            round(scores[1,0].item(),5),
            round((1.96*scores[1,1]).item(),5),
            round(vscores[1,0].item(),5),
            round((1.96*vscores[1,1]).item(),5),))
        if epsilon.detach().item() < tc.eps:
            print("Error tolerance met. Finishing training...")
            break 

def test_encoder_transformer(
        model:nn.Module, tt: testic ):
    """ Train the autoencoder

    Args:
        model (nn.Module): model to train
        csv_test (str): path to the csv of testing, it must contain two columns, 
        the path of the text files and the label of the text
        token_length (int): length of the token-vector
        batch_size (int): size of the batch 
        tokenized (bool, optional): If tokens instead of text is used as input. Defaults to True
    """
    bow = loadJSON(tt.bowpath)
    rules = loadJSON(tt.bowrules)
    os.makedirs("data/pt_models",exist_ok=True)
    test_dataset    = tokenDataset(
        tt.csv_test, bow, rules, tt.length, tokenized = eval(tt.tokenized)
        )
    test_dataloader = DataLoader(
        test_dataset, batch_size = tt.batch_size, pin_memory = True, num_workers= tt.numworkers
        )
    nvloader = len(test_dataloader)
    model.to(DEVICE)
    loss_fun = nn.CrossEntropyLoss(label_smoothing=0.1)
    with to.no_grad():
        vscores = to.zeros([5,2]).to(DEVICE)
        model_epoch(model, loss_fun, test_dataloader, nvloader, vscores, False)
        print(" test_loss: {},  test_acc: {} ± {}, test_recall : {} ± {}, test_prec : {} ± {} , test_f : {} ± {}  ".format(
                round(vscores[0,0].item(),5),
                round(vscores[1,0].item(),5),
                round((1.96*vscores[1,1]).item(),5),
                round(vscores[2,0].item(),5),
                round((1.96*vscores[2,1]).item(),5),
                round(vscores[3,0].item(),5),
                round((1.96*vscores[3,1]).item(),5),
                round(vscores[4,0].item(),5),
                round((1.96*vscores[4,1]).item(),5),))
    return vscores[0,0]

def pretrain_encoder(
        model: nn.Module, tc: traintic):
    """ Train the autoencoder

    Args:
        model (nn.Module): model to train
        tc (traintic): configuration for training
    """
    os.makedirs("data/pt_models",exist_ok=True)
    bow = loadJSON(tc.bowpath)
    ru = loadJSON(tc.bowrules)
    name = tc.name
    if tc.name == "":
        name = "prueba"
    name = name+"_nl_{}_s_{}_d_{}_h_{}_l_{}".format(
        tc.nlayers, len(bow), tc.hidden_dim, tc.number_heads, tc.length
        )
    writer = SummaryWriter("data/runs/"+name)
    train_dataset    = tokenDataset (tc.csv_train, bow, ru, tc.length, True, tokenized = eval(tc.tokenized))
    val_dataset      = tokenDataset (tc.csv_val, bow, ru, tc.length, True, tokenized = eval(tc.tokenized))
    train_dataloader = DataLoader(
        train_dataset, batch_size= tc.batch_size, shuffle=True, num_workers=tc.numworkers, pin_memory=True
        )
    val_dataloader =  DataLoader(
        val_dataset ,batch_size = tc.batch_size, shuffle=False, pin_memory=True, num_workers=tc.numworkers
        )
    pvloss = to.Tensor([2]).to(DEVICE)
    ptloss = to.Tensor([2]).to(DEVICE)
    loss_fun = nn.CrossEntropyLoss()
    optimizer  = to.optim.Adam(model.parameters(),lr = tc.lr)
    for i in range(tc.epochs):
        model.train()
        total_loss : to.Tensor = to.Tensor([0]).to(DEVICE)
        accuracy : to.Tensor = to.Tensor([0]).to(DEVICE)
        for _, data in enumerate(tqdm(train_dataloader)):
            tokens,_, _ , masked_text, attention_mask = data
            masked_text = masked_text.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            lbatch = len(tokens)
            olabel = to.zeros([lbatch,tc.length,len(bow)]).to(DEVICE)
            for k in range(lbatch):
                for l in range(tc.length):
                    olabel[k][l][tokens[k][l]] = 1.0
            optimizer.zero_grad()
            pred_label = model(masked_text,attention_mask)
            loss      = loss_fun.forward(pred_label,olabel)
            flabels = to.argmax(pred_label,dim=2)
            tlabels = to.argmax(olabel,dim=2)
            tp = len(to.argwhere(tlabels==flabels))
            accuracy +=  (tp/(tc.length*lbatch))/len(train_dataloader)
            total_loss += loss/len(train_dataloader)
            loss.backward()
            optimizer.step()
        writer.add_scalar("pretrain/MeanCrossEntropy",total_loss.detach().item(),(i+1)*len(train_dataloader)+1)
        writer.add_scalar("pretrain/Accuracy",accuracy.detach().item(),(i+1)*len(train_dataloader)+1)
        model.eval()
        with to.no_grad():
            total_vloss : to.Tensor = to.Tensor([0]).to(DEVICE)
            for _, vdata in enumerate(tqdm(val_dataloader)):
                vtokens, _, _, vmasked_text, vattention_mask = vdata
                vmasked_text = vmasked_text.to(DEVICE)
                vattention_mask = vattention_mask.to(DEVICE)
                lbatch = len(vtokens)
                volabel = to.zeros([lbatch,tc.length,len(bow)]).to(DEVICE)
                for k in range(lbatch):
                    for l in range(tc.length):
                        volabel[k][l][vtokens[k][l]] = 1.0
                vpred_label = model(vmasked_text,vattention_mask)
                vloss = loss_fun.forward(vpred_label,volabel)
                total_vloss += vloss/len(val_dataloader)
        if total_vloss < pvloss:
            to.save(model.state_dict(), "data/pt_models/{}.pt".format(name))
            pvloss = total_vloss
        print("Epoch: {}, training_loss: {},  validation_loss: {}, train_accuracy : {}".format(
            i, 
            round(total_loss.item(),6),
            round(total_vloss.item(),6),
            round(accuracy.item(),6)))
        writer.add_scalar('prevalidation/Loss',(total_vloss).detach().item(),(i+1)*len(train_dataloader)+1)
        epsilon = to.abs(total_loss-ptloss)
        ptloss = total_loss
        writer.add_scalar('pretrain/Error', epsilon.detach().item(),(i+1)*len(train_dataloader)+1)
        if epsilon.detach().item() < tc.eps:
            print("Error tolerance met. Finishing training...")
            break
