import os
from tqdm.auto import tqdm
import torch as to
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from vit_dataloader import sixteenDL
from vit_constants import DEVICE
from vit_pydantic import trainer, scores
from vit_utils import update_scores

def train_ImageClassifier(model : nn.Module, cf: trainer):
    """ Train the autoencoder

    Args:
        model (nn.Module): model to train
        cf (trainer): pydantic model with all the training specs
    """
    model.to(DEVICE)
    trainDL, valDL, writer = setup_dataloaders(cf)
    loss_fun = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer  = to.optim.Adam(model.parameters(),lr=cf.lr,weight_decay=0.01)
    ptloss = to.Tensor([to.inf]).to(DEVICE)
    vloss = to.Tensor([to.inf]).to(DEVICE)
    for i in range(cf.epochs):
        model.train()
        metrics = model_iteration(model, loss_fun, trainDL, optimizer, cf)
        model.eval()
        with to.no_grad():
            metrics_val = model_iteration(model, loss_fun, valDL, optimizer, cf, False)
        if metrics_val[0][0] < vloss :
            to.save(model.state_dict(), "data/pt_models/{}.pt".format(cf.name))
            vloss = metrics_val[0][0]
        epsilon = to.abs(metrics[0][0]-ptloss)
        ptloss = metrics[0][0]
        writer.add_scalar('train/Error', epsilon.detach().item(),(i+1)*len(trainDL)+1)
        if epsilon.detach().item() < cf.eps:
            print("Error tolerance met. Finishing training...")
            break 

def setup_dataloaders(cf: trainer)-> list:
    """_summary_

    Args:
        cf (BaseModel): _description_

    Returns:
        list: _description_
    """
    os.makedirs("data/pt_models",exist_ok=True)
    if name == "":
        name = "prueba"
    name=name+"_nl_{}_d_{}_h_{}_s_{}_p_{}".format(cf.nlayers,cf.hidden_dim,cf.number_heads,cf.resolution,cf.partition)
    writer = SummaryWriter("data/runs/"+name)
    train_dataset    = sixteenDL(cf.csv_train,cf.resolution,cf.partition)
    val_dataset      = sixteenDL(cf.csv_val,cf.resolution,cf.partition)
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=cf.batch_size,shuffle=True,num_workers=4,pin_memory=True)
    val_dataloader =  DataLoader(val_dataset,batch_size=cf.batch_size,shuffle=False,pin_memory=True,num_workers=4)
    return train_dataloader, val_dataloader, writer

def model_iteration(model: nn.Module, loss_fun: nn.Module, train_dataloader: DataLoader, optimizer, cf: trainer, train : bool=True)-> list:
    """_summary_

    Args:
        model (nn.Module): _description_
        loss_fun (nn.Module): _description_
        train_dataloader (DataLoader): _description_
        optimizer (_type_): _description_
        cf (_type_): _description_
        train (bool, optional): _description_. Defaults to True.

    Returns:
        _type_: _description_
    """
    total_loss : to.Tensor = to.zeros([2]).to(DEVICE)
    accuracies : to.Tensor =  to.zeros([cf.nclasses+1,2]).to(DEVICE)
    recalls : to.Tensor = to.zeros([cf.nclasses,2]).to(DEVICE)
    fscores : to.Tensor = to.zeros([cf.nclasses,2]).to(DEVICE)
    precisions : to.Tensor = to.zeros([cf.nclasses,2]).to(DEVICE)
    nb  = len(train_dataloader)
    for _, data in enumerate(tqdm(train_dataloader)):
        try:
            bimg, label = data
            label = label.to(DEVICE)
            text = text.to(DEVICE)
            optimizer.zero_grad()
            pred_label = model(bimg)
            loss = loss_fun.forward(pred_label,label)
            update_scores(loss,total_loss,pred_label,label,
                          accuracies,recalls,fscores,precisions,
                          nb,cf.nclasses,False)
            if train:
                loss.backward()
                optimizer.step()
        except Exception as e:
            print("Error: ", e.__str__)
    update_scores(loss,total_loss,pred_label,label,
                    accuracies,recalls,fscores,precisions,
                    nb,cf.nclasses,True)
    return [total_loss, accuracies, recalls, fscores, precisions]
