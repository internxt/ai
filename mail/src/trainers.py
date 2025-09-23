import os
from tqdm.auto import tqdm
import torch as to
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from utils import batch_scores, statsWriter
from dataset import tokenDataset , tokenDatasetsvm
from constants import DEVICE, BOWSIZE

def train_encoder_transformer(
        model : nn.Module, csv_train: str, csv_val: str,
                            nlayers: int, token_length: int, batch_size: int,
                            epochs: int=100, lr: float=1e-7, eps: float = 1e-7,
                            name:str = "", tokenized: bool =True,model_dim: int= 512,
                            number_heads : int = 8):
    """ Train the autoencoder

    Args:
        model (nn.Module): model to train
        csv_train (str): path to the csv of training, it must contain two columns, 
        the path of the text files and the label of the text
        csv_val (str): path to the csv of validation, it must contain two columns, 
        the path of the text files and the label of the text
        nlayers (int): number of layers in the transformer
        token_length (int): length of the token-vector
        batch_size (int): size of the batch 
        epochs (int, optional): Number of epochs. Defaults to 100
        lr (float, optional): Learning rate. Defaults to 1e-3
        eps (float, optional): error stoping criterion. Deafaults to 1e-3
        name (str, optional): Name of the model. Defaults to ""
        tokenized (bool, optional): If tokens instead of text is used as input. Defaults to True
        model_dim (int, optional): model dimension, informative. Defaults to 512
        number_heads (int, optional): number of heads, informative. Defaults to 8
    """
    os.makedirs("data/pt_models",exist_ok=True)
    model.to(DEVICE)
    if name == "":
        name = "prueba"
    name=name+"_nl_{}_s_{}_d_{}_h_{}_l_{}".format(nlayers,BOWSIZE,model_dim,number_heads,token_length)
    writer = SummaryWriter("data/runs/"+name)
    train_dataset    = tokenDataset(csv_train,token_length,tokenized=tokenized,masking=True)
    val_dataset      = tokenDataset(csv_val,token_length,tokenized=tokenized)
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=batch_size,shuffle=True,num_workers=4,pin_memory=True)
    val_dataloader =  DataLoader(val_dataset,batch_size=batch_size,shuffle=False,pin_memory=True,num_workers=4)
    pvloss = to.Tensor([2]).to(DEVICE)
    pacc =  to.Tensor([0]).to(DEVICE)
    ptloss = to.Tensor([2]).to(DEVICE)
    loss_fun = nn.CrossEntropyLoss(label_smoothing=0.1) 
    optimizer  = to.optim.Adam(model.parameters(),lr=lr,weight_decay=0.01)
    for i in range(epochs):
        model.train()
        total_loss : to.Tensor = to.Tensor([0]).to(DEVICE)
        accuracy1 : to.Tensor = to.Tensor([0]).to(DEVICE)
        accuracy2 : to.Tensor = to.Tensor([0]).to(DEVICE)
        recall1 : to.Tensor = to.Tensor([0]).to(DEVICE)
        recall2 : to.Tensor = to.Tensor([0]).to(DEVICE)
        precision1 : to.Tensor = to.Tensor([0]).to(DEVICE)
        precision2 : to.Tensor = to.Tensor([0]).to(DEVICE)
        fscore1 : to.Tensor = to.Tensor([0]).to(DEVICE)
        fscore2 : to.Tensor = to.Tensor([0]).to(DEVICE)
        nloader = len(train_dataloader)
        for _, data in enumerate(tqdm(train_dataloader)):
            try:
                text, label, _= data
                label = label.to(DEVICE)
                text = text.to(DEVICE)
                optimizer.zero_grad()
                pred_label = model(text)
                loss      = loss_fun.forward(pred_label,1.*label)
                [acc,rec,pre,fsc] = batch_scores(pred_label,label)
                accuracy1  += acc/nloader; accuracy2 += acc**2/nloader; recall1 += rec/nloader
                recall2 += rec**2/nloader; precision1 += pre/nloader; precision2 += pre**2/nloader
                fscore1 += fsc/nloader; fscore2 += fsc**2/nloader; total_loss += loss/nloader
                loss.backward()
                optimizer.step()
            except:
                pass
        statsWriter(writer,i,nloader,"train",total_loss,
                    accuracy1,accuracy2,recall1,recall2,precision1,precision2,fscore1,fscore2)
        model.eval()
        with to.no_grad():
            total_vloss : to.Tensor = to.Tensor([0]).to(DEVICE)
            vaccuracy1 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vaccuracy2 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vrecall1 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vrecall2 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vprecision1 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vprecision2 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vfscore1 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vfscore2 : to.Tensor = to.Tensor([0]).to(DEVICE)
            nvloader = len(val_dataloader)
            for _, vdata in enumerate(tqdm(val_dataloader)):
                try:
                    vtext, vlabel, _ = vdata
                    vlabel= vlabel.to(DEVICE)
                    vtext = vtext.to(DEVICE)
                    vpred_label = model(vtext)
                    vloss = loss_fun.forward(vpred_label,1.*vlabel)
                    [acc,rec,pre,fsc] = batch_scores(vpred_label,vlabel)
                    vaccuracy1  += acc/nvloader; vaccuracy2 += acc**2/nvloader; vrecall1 += rec/nvloader
                    vrecall2 += rec**2/nvloader; vprecision1 += pre/nvloader; vprecision2 += pre**2/nvloader
                    vfscore1 += fsc/nvloader; vfscore2 += fsc**2/nvloader; total_vloss += vloss/nvloader
                except:
                    pass
        if total_vloss < pvloss or vaccuracy1/(vaccuracy2-vaccuracy1**2)**0.5 > pacc:
            to.save(model.state_dict(), "data/pt_models/{}.pt".format(name))
            pvloss = total_vloss
            pacc = vaccuracy1/(vaccuracy2-vaccuracy1**2)**0.5
        statsWriter(writer,i,nvloader,"validation",total_vloss,
                    vaccuracy1,vaccuracy2,vrecall1,vrecall2,vprecision1,vprecision2,vfscore1,vfscore2)
        epsilon = to.abs(total_loss-ptloss)
        ptloss = total_loss
        writer.add_scalar('train/Error', epsilon.detach().item(),(i+1)*len(train_dataloader)+1)
        print("Epoch: {}, train_loss: {},  val_loss: {}, train_accuracy : {} ± {}, val_accuracy : {} ± {} ".format(
            i, 
            round(total_loss.item(),5),
            round(total_vloss.item(),5),
            round(accuracy1.item(),5),
            round((1.96*(accuracy2-accuracy1**2)**0.5).item(),5),
            round(vaccuracy1.item(),5),
            round((1.96*(vaccuracy2-vaccuracy1**2)**0.5).item(),5),))
        if epsilon.detach().item() < eps:
            print("Error tolerance met. Finishing training...")
            break 

def test_encoder_transformer(
        model:nn.Module, csv_test: str, token_length: int, batch_size: int,tokenized: bool=True):
    """ Train the autoencoder

    Args:
        model (nn.Module): model to train
        csv_test (str): path to the csv of testing, it must contain two columns, 
        the path of the text files and the label of the text
        token_length (int): length of the token-vector
        batch_size (int): size of the batch 
        tokenized (bool, optional): If tokens instead of text is used as input. Defaults to True
    """
    os.makedirs("data/pt_models",exist_ok=True)
    test_dataset    = tokenDataset(csv_test,token_length,tokenized=tokenized)
    test_dataloader = DataLoader(test_dataset,
                                  batch_size=batch_size,pin_memory=True,num_workers=4)
    model.to(DEVICE)
    vaccuracy1 : to.Tensor = to.Tensor([0]).to(DEVICE)
    vaccuracy2 : to.Tensor = to.Tensor([0]).to(DEVICE)
    vrecall1 : to.Tensor = to.Tensor([0]).to(DEVICE)
    vrecall2 : to.Tensor = to.Tensor([0]).to(DEVICE)
    vprecision1 : to.Tensor = to.Tensor([0]).to(DEVICE)
    vprecision2 : to.Tensor = to.Tensor([0]).to(DEVICE)
    vfscore1 : to.Tensor = to.Tensor([0]).to(DEVICE)
    vfscore2 : to.Tensor = to.Tensor([0]).to(DEVICE)
    loss_fun = nn.CrossEntropyLoss()
    with to.no_grad():
        total_vloss : to.Tensor = to.Tensor([0]).to(DEVICE)
        nloader = len(test_dataloader)
        for _, vdata in enumerate(tqdm(test_dataloader)):
            try:
                vtext, vlabel, _ = vdata
                volabel = vlabel.to(DEVICE)
                vtext = vtext.to(DEVICE)
                vpred_label = model(vtext)
                vloss = loss_fun.forward(vpred_label,1.*volabel)
                total_vloss += vloss/len(test_dataloader)
                [acc,rec,pre,fsc] = batch_scores(vpred_label,volabel)
                vaccuracy1  += acc/nloader; vaccuracy2 += acc**2/nloader; vrecall1 += rec/nloader
                vrecall2 += rec**2/nloader; vprecision1 += pre/nloader; vprecision2 += pre**2/nloader
                vfscore1 += fsc/nloader; vfscore2 += fsc**2/nloader; total_vloss += vloss/nloader
            except:
                pass
        vacc_std  =(vaccuracy2-vaccuracy1**2)**0.5
        vrec_std  =(vrecall2-vrecall1**2)**0.5
        vprec_std =(vprecision2-vprecision1**2)**0.5
        vf_std    =(vfscore2-vfscore1**2)**0.5
        print(" test_loss: {},  test_acc: {} ± {}, test_recall : {} ± {}, test_prec : {} ± {} , test_f : {} ± {}  ".format(
            round(total_vloss.item(),5),
            round(vaccuracy1.item(),5),
            round(1.96*vacc_std.item(),5),
            round(vrecall1.item(),5),
            round(1.96*vrec_std.item(),5),
            round((vprecision1).item(),5),
            round((1.96*vprec_std).item(),5),
            round((vfscore1).item(),5),
            round((1.96*vf_std).item(),5),
            ))
    return total_vloss

def pretrain_encoder(
        model: nn.Module, csv_train: str, csv_val: str, token_length: int,
        nlayers :int, batch_size: int,epochs: int=100, lr: float=1e-7, 
        eps: float = 1e-7, name:str = "", tokenized: bool = True, 
        model_dim: int = 512, number_heads: int = 8):
    """ Train the autoencoder

    Args:
        model (nn.Module): model to train
        csv_train (str): path to the csv of training, it must contain two columns, 
        the path of the text files and the label of the text
        csv_val (str): path to the csv of validation, it must contain two columns, 
        the path of the text files and the label of the text
        token_length (int): length of the token-vector
        batch_size (int): size of the batch 
        epochs (int, optional): Number of epochs. Defaults to 100
        lr (float, optional): Learning rate. Defaults to 1e-3
        eps (float, optional): error stoping criterion. Deafaults to 1e-3
        name (str, optional): Name of the model. Defaults to ""
        tokenized (bool, optional): input are tokens. Default to True
        model_dim (int, optional): model dimension, informative. Defaults to 512
        number_heads (int, optional): number of heads, informative. Defaults to 8
    """
    os.makedirs("data/pt_models",exist_ok=True)
    if name == "":
        name = "prueba"
    name = name+"_nl_{}_s_{}_d_{}_h_{}_l_{}".format(nlayers,BOWSIZE,model_dim,number_heads,token_length)
    writer = SummaryWriter("data/runs/"+name)
    train_dataset    = tokenDataset (csv_train,token_length,True,tokenized=tokenized)
    val_dataset      = tokenDataset (csv_val,token_length,True,tokenized=tokenized)
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=batch_size,shuffle=True,num_workers=4,pin_memory=True)
    val_dataloader =  DataLoader(val_dataset,batch_size=batch_size,shuffle=False,pin_memory=True,num_workers=4)
    pvloss = to.Tensor([2]).to(DEVICE)
    ptloss = to.Tensor([2]).to(DEVICE)
    loss_fun = nn.CrossEntropyLoss()
    optimizer  = to.optim.Adam(model.parameters(),lr=lr)
    for i in range(epochs):
        model.train()
        total_loss : to.Tensor = to.Tensor([0]).to(DEVICE)
        accuracy : to.Tensor = to.Tensor([0]).to(DEVICE)
        for j, data in enumerate(tqdm(train_dataloader)):
            text, _, masked_text = data
            masked_text = masked_text.to(DEVICE)
            lbatch = len(text)
            olabel = to.zeros([lbatch,token_length,BOWSIZE]).to(DEVICE)
            for k in range(lbatch):
                for l in range(token_length):
                    olabel[k][l][text[k][l]] = 1.0
            text = text.to(DEVICE)
            optimizer.zero_grad()
            pred_label = model(masked_text)
            loss      = loss_fun.forward(pred_label,olabel)
            flabels = to.argmax(pred_label,dim=2)
            tlabels = to.argmax(olabel,dim=2)
            tp = len(to.argwhere(tlabels==flabels))
            accuracy +=  (tp/(token_length*lbatch))/len(train_dataloader)
            total_loss += loss/len(train_dataloader)
            loss.backward()
            optimizer.step()
        writer.add_scalar("pretrain/MeanCrossEntropy",total_loss.detach().item(),(i+1)*len(train_dataloader)+1)
        writer.add_scalar("pretrain/Accuracy",accuracy.detach().item(),(i+1)*len(train_dataloader)+1)
        model.eval()
        with to.no_grad():
            total_vloss : to.Tensor = to.Tensor([0]).to(DEVICE)
            for _, vdata in enumerate(tqdm(val_dataloader)):
                vtext, _, vmasked_text = vdata
                lbatch = len(vtext)
                volabel = to.zeros([lbatch,token_length,BOWSIZE]).to(DEVICE)
                for k in range(lbatch):
                    for l in range(token_length):
                        volabel[k][l][vtext[k][l]] = 1.0
                vmasked_text = vmasked_text.to(DEVICE)
                vpred_label = model(vmasked_text)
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
        if epsilon.detach().item() < eps:
            print("Error tolerance met. Finishing training...")
            break 

def train_SVM(
        model : nn.Module, csv_train: str, csv_val: str, token_length: int,
                      batch_size: int, epochs: int=100, lr: float=1e-7, eps: float = 1e-7,
                            name:str = "", tokenized: bool =True,model_dim: int= 512):
    """ Train the SVM

    Args:
        model (nn.Module): model to train
        csv_train (str): path to the csv of training, it must contain two columns, 
        the path of the text files and the label of the text
        csv_val (str): path to the csv of validation, it must contain two columns, 
        the path of the text files and the label of the text
        token_length (int): length of the token-vector
        batch_size (int): size of the batch 
        epochs (int, optional): Number of epochs. Defaults to 100
        lr (float, optional): Learning rate. Defaults to 1e-3
        eps (float, optional): error stoping criterion. Deafaults to 1e-3
        name (str, optional): Name of the model. Defaults to ""
        tokenized (bool, optional): If tokens instead of text is used as input. Defaults to True
        model_dim (int, optional): model dimension, informative. Defaults to 512
        number_heads (int, optional): number of heads, informative. Defaults to 8
    """
    os.makedirs("data/pt_models",exist_ok=True)
    model.to(DEVICE)
    if name == "":
        name = "prueba"
    name=name+"_s_{}_d_{}_l_{}".format(BOWSIZE,model_dim,token_length)
    writer = SummaryWriter("data/runs/"+name)
    train_dataset    = tokenDatasetsvm(csv_train,token_length,tokenized=tokenized,masking=True)
    val_dataset      = tokenDatasetsvm(csv_val,token_length,tokenized=tokenized)
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=batch_size,shuffle=True,num_workers=4,pin_memory=True)
    val_dataloader =  DataLoader(val_dataset,batch_size=batch_size,shuffle=False,pin_memory=True,num_workers=4)
    pvloss = to.Tensor([2]).to(DEVICE)
    pacc =  to.Tensor([0]).to(DEVICE)
    ptloss = to.Tensor([2]).to(DEVICE)
    loss_fun  = nn.HingeEmbeddingLoss()
    optimizer  = to.optim.Adam(model.parameters(),lr=lr,weight_decay=0.01)
    print("*"*20)
    print(model.parameters())
    print("*"*20)
    for i in range(epochs):
        model.train()
        total_loss : to.Tensor = to.Tensor([0]).to(DEVICE)
        accuracy1 : to.Tensor = to.Tensor([0]).to(DEVICE)
        accuracy2 : to.Tensor = to.Tensor([0]).to(DEVICE)
        recall1 : to.Tensor = to.Tensor([0]).to(DEVICE)
        recall2 : to.Tensor = to.Tensor([0]).to(DEVICE)
        precision1 : to.Tensor = to.Tensor([0]).to(DEVICE)
        precision2 : to.Tensor = to.Tensor([0]).to(DEVICE)
        fscore1 : to.Tensor = to.Tensor([0]).to(DEVICE)
        fscore2 : to.Tensor = to.Tensor([0]).to(DEVICE)
        nloader = len(train_dataloader)
        for _, data in enumerate(tqdm(train_dataloader)):
            text, label = data
            olabel = label.to(DEVICE)
            text = text.to(DEVICE)
            optimizer.zero_grad()
            pred_label = model(text)
            loss      = loss_fun.forward(pred_label,1.*olabel)
            olabel_acc = to.tensor([[1,0] if olabel[i]==-1 else [0,1] for i in range(len(olabel))]).to(DEVICE)
            plabel_acc = to.tensor([[1,0] if pred_label[i]<=0 else [0,1] for i in range(len(pred_label))]).to(DEVICE)
            [acc,rec,pre,fsc] = batch_scores(plabel_acc,olabel_acc)
            accuracy1  += acc/nloader; accuracy2 += acc**2/nloader; recall1 += rec/nloader
            recall2 += rec**2/nloader; precision1 += pre/nloader; precision2 += pre**2/nloader
            fscore1 += fsc/nloader; fscore2 += fsc**2/nloader; total_loss += loss/nloader
            loss.backward()
            optimizer.step()
        statsWriter(writer,i,nloader,"train",total_loss,
                    accuracy1,accuracy2,recall1,recall2,precision1,precision2,fscore1,fscore2)
        model.eval()
        with to.no_grad():
            total_vloss : to.Tensor = to.Tensor([0]).to(DEVICE)
            vaccuracy1 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vaccuracy2 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vrecall1 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vrecall2 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vprecision1 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vprecision2 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vfscore1 : to.Tensor = to.Tensor([0]).to(DEVICE)
            vfscore2 : to.Tensor = to.Tensor([0]).to(DEVICE)
            nvloader = len(val_dataloader)
            for _, vdata in enumerate(tqdm(val_dataloader)):
                vtext, vlabel = vdata
                volabel = vlabel.to(DEVICE)
                vtext = vtext.to(DEVICE)
                vpred_label = model(vtext)
                vloss = loss_fun.forward(vpred_label,1.*volabel)
                olabel_acc = to.tensor([[1,0] if volabel[i]==-1 else [0,1] for i in range(len(volabel))]).to(DEVICE)
                plabel_acc = to.tensor([[1,0] if vpred_label[i]<=0 else [0,1] for i in range(len(vpred_label))]).to(DEVICE)
                [acc,rec,pre,fsc] = batch_scores(plabel_acc,olabel_acc)
                vaccuracy1  += acc/nvloader; vaccuracy2 += acc**2/nvloader; vrecall1 += rec/nvloader
                vrecall2 += rec**2/nvloader; vprecision1 += pre/nvloader; vprecision2 += pre**2/nvloader
                vfscore1 += fsc/nvloader; vfscore2 += fsc**2/nvloader; total_vloss += vloss/nvloader
        if total_vloss < pvloss or vaccuracy1/(vaccuracy2-vaccuracy1**2)**0.5 > pacc:
            to.save(model.state_dict(), "data/pt_models/{}.pt".format(name))
            pvloss = total_vloss
            pacc = vaccuracy1/(vaccuracy2-vaccuracy1**2)**0.5
        statsWriter(writer,i,nvloader,"validation",total_vloss,
                    vaccuracy1,vaccuracy2,vrecall1,vrecall2,vprecision1,vprecision2,vfscore1,vfscore2)
        epsilon = to.abs(total_loss-ptloss)
        ptloss = total_loss
        writer.add_scalar('train/Error', epsilon.detach().item(),(i+1)*len(train_dataloader)+1)
        print("Epoch: {}, train_loss: {},  val_loss: {}, train_accuracy : {} ± {}, val_accuracy : {} ± {} ".format(
            i, 
            round(total_loss.item(),5),
            round(total_vloss.item(),5),
            round(accuracy1.item(),5),
            round((1.96*(accuracy2-accuracy1**2)**0.5).item(),5),
            round(vaccuracy1.item(),5),
            round((1.96*(vaccuracy2-vaccuracy1**2)**0.5).item(),5),))
        if epsilon.detach().item() < eps:
            print("Error tolerance met. Finishing training...")
            break 
