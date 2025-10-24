import os
import random
from time import time
from tqdm.auto import tqdm
import torch as to
from torch import nn
from torch.utils.data import DataLoader
import torchvision as tv
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

from models import Gamma, AutoEncoder_VAE, AutoEncoder_CNN, GammaDecoder
from datareader import FacesDataset, EncodedDataset
from loss_functions import SSIM_loss
from constants import DEVICE
from utils import SSIM

def optimize_gamma(x: to.Tensor, current_gamma: to.Tensor,target_gamma: float= 95,
                   lr: float= 1e-3, epsilon: float=1e-12, 
                   its: int=1000,nimages : int =20):
    """ Determines the best gamma correction level for the images in x

    Args:
        x (to.Tensor): tensor with images of size (20,C,100,100)
        current_gamma (to.Tensor): tensor with the current gamma values
        target_gamma (float, optional): desired gamma value. Defaults to 100.
        lr (float, optional): learning rate. Defaults to 1e-1.
        epsilon (float, optional): tolerance during optimization. Defaults to 1e-12.
        its (int, optional): maximum number of iterations of the optimizer. Defaults to 1000.
        nimages (int, optional): number of images proccessed at the same time. Defaults to 10

    Returns:
        numpy.array: Tensor with the gamma value
    """
    
    # target_gamma = target_gamma*to.ones([nimages]).to(DEVICE)
    sign = to.sign(target_gamma-current_gamma)
    diff = to.clamp(to.abs(target_gamma-current_gamma),max=25)
    target_gamma = (current_gamma+sign*diff).flatten()
    model = Gamma(nimages).to(DEVICE)
    optimizer = to.optim.Adam(model.parameters(), lr=lr)
    loss_func = nn.MSELoss()
    model.train()
    for _ in range(its):
        model.zero_grad()
        cbright = model(x)
        loss = loss_func(cbright,target_gamma)
        loss.backward()
        optimizer.step()
        if loss < epsilon:
            break
    return model.gamma.detach().to("cpu").numpy()

def train_autoencoder_VAE(model: AutoEncoder_VAE,images_csv_train: str, images_csv_val: str, 
                  img_size = 128, batch_size: int=200, 
                  epochs: int=100, lr: float=1e-3, eps: float = 1e-7, name:str = ""):
    """ Train the autoencoder

    Args:
        model (AutoGamma): model to train
        images_csv_train (str): path to the csv of training, it must contain two columns, 
        the path of the images and the optimal gamma value
        images_csv_val (str): path to the csv of validation, it must contain two columns,
        the path of the images and the optimal gamma value
        batch_size (int, optional): Batch size. Defaults to 200.
        epochs (int, optional): Number of epochs. Defaults to 100
        lr (float, optional): Learning rate. Defaults to 1e-3
        eps (float, optional): error stoping criterion. Deafaults to 1e-3
        name (str, optional): Name of the model. Defaults to ""
    """
    os.makedirs("data/pt_models",exist_ok=True)
    if name == "":
        name = "prueba"
    writer = SummaryWriter("data/runs/"+name)
    resize = tv.transforms.Resize([img_size,img_size])
    train_dataset    = FacesDataset(images_csv_train,resize)
    val_dataset      = FacesDataset(images_csv_val,resize)
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=batch_size,shuffle=True,num_workers=4,pin_memory=True)
    val_dataloader =  DataLoader(val_dataset,batch_size=batch_size,num_workers=4,shuffle=False,pin_memory=True)
    vim = train_dataset[random.randint(0,len(train_dataset))]
    vim2p = vim.permute(1,2,0).numpy().astype("uint8")
    loss_fun   = SSIM_loss()
    pvloss = to.Tensor([2]).to(DEVICE)
    ptloss = to.Tensor([2]).to(DEVICE)
    optimizer  = to.optim.Adam(model.parameters(),lr=lr)
    for i in range(epochs):
        model.train()
        total_loss : to.Tensor = to.Tensor([0]).to(DEVICE)
        ssim_train =  to.Tensor([0]).to(DEVICE)
        for j, data in enumerate(tqdm(train_dataloader)):
            image = data
            image = image.to(DEVICE)
            optimizer.zero_grad()
            image_pred = model(image)
            loss = loss_fun.forward(image,image_pred)
            total_loss += loss/len(train_dataloader)
            ssim_i = SSIM(image,image_pred.detach())/len(train_dataloader)
            ssim_train += ssim_i
            loss.backward()
            optimizer.step()
        writer.add_scalar("train_VAE/SSIM",(1-total_loss).detach().item(),(i+1)*len(train_dataloader)+1)
        model.eval()
        with to.no_grad():
            total_vloss : to.Tensor = to.Tensor([0]).to(DEVICE)
            ssim_val = to.Tensor([0]).to(DEVICE)
            for _, vdata in enumerate(tqdm(val_dataloader)):
                vimage = vdata
                vimage = vimage.to(DEVICE)
                vimage_pred = model(vimage)
                vloss = loss_fun.forward(vimage,vimage_pred)
                total_vloss += vloss/len(val_dataloader)
                ssim_val += SSIM(vimage,vimage_pred)/len(val_dataloader)
        if total_vloss < pvloss:
            to.save(model.state_dict(), "data/pt_models/{}.pt".format(name))
            pvloss = total_vloss
        
        print("Epoch: {}, tr_loss: {},  val_loss: {}, tr_SSIM: {}, val_SSIM: {}".format(
            i, round(total_loss.item(),6),round(total_vloss.item(),6), round(ssim_train.item(),4),round(ssim_val.item(),4)))
        writer.add_scalar('validation/Loss',(1-total_vloss).detach().item(),(i+1)*len(train_dataloader)+1)
        with to.no_grad():
            tim  = model((vim[None,:]).to(DEVICE))
            tim  =  tim.permute(0,2,3,1)
            tim  = tim.detach().to("cpu").numpy()[0].astype("uint8")
            fig, axes = plt.subplots(1,2,tight_layout=True)
            axes[0].imshow(vim2p)
            axes[0].axis("off")
            axes[1].imshow(tim)
            axes[1].axis("off")
            writer.add_figure("image/validation",fig,i*len(train_dataloader)+1)
        writer.add_scalar('validation/Loss',total_vloss.detach().item(),(i+1)*len(train_dataloader)+1)
        writer.add_scalar("validation/SSIM",ssim_val.detach().item(),(i+1)*len(train_dataloader)+1)
        epsilon = to.abs(total_loss-ptloss)
        ptloss = total_loss
        writer.add_scalar('train/Error', epsilon.detach().item(),(i+1)*len(train_dataloader)+1)
        if epsilon.detach().item() < eps:
            print("Error tolerance meet. Finishing training...")
            break

def autoencoder_test_VAE(model: AutoEncoder_VAE,test_csv:str, batch_size=200,img_size = 128):
    """Test an autogamma encoder

    Args:
        model (AutoGamma): Model to test
        test_csv (str): path to the csv of test, it must contain two columns
        the path of the images and the optimal gamma value
        batch_size (int, optional): batch size of the dataloader. Defaults to 200.
        img_size (int, optional): Size of the images
    """
    resizer = tv.transforms.Resize([img_size,img_size])
    test_dataloader =  DataLoader(FacesDataset(test_csv,transform=resizer),batch_size=batch_size,shuffle=False)
    model.eval()
    loss_fun   = SSIM_loss()
    with to.no_grad():
        times = []
        total_tloss : to.Tensor = to.Tensor([0]).to(DEVICE)
        for _, tdata in enumerate(tqdm(test_dataloader)):
            timage = tdata
            timage = timage.to(DEVICE)
            tick = time()
            timage_pred = model(timage)
            tock = time()
            tloss = loss_fun.forward(timage,timage_pred)
            times.append(tock-tick)
            total_tloss += tloss/len(test_dataloader)              
    print("Test Score: ",total_tloss.detach().to("cpu") )
    print("Mean encoder cpu: ",to.Tensor(times).mean()/1000, "ms")
    print("Mean SSIM value: ", 1-tloss)

def train_autoencoder_CNN(model: AutoEncoder_CNN ,images_csv_train: str, images_csv_val: str, 
                  img_size = 128, batch_size: int=200, 
                  epochs: int=100, lr: float=1e-3, eps: float = 1e-7, name:str = ""):
    """ Train the autoencoder

    Args:
        model (Autoencoder_compact): model to train
        images_csv_train (str): path to the csv of training, it must contain two columns, 
        the path of the images and the optimal gamma value
        images_csv_val (str): path to the csv of validation, it must contain two columns,
        the path of the images and the optimal gamma value
        batch_size (int, optional): Batch size. Defaults to 200.
        epochs (int, optional): Number of epochs. Defaults to 100
        lr (float, optional): Learning rate. Defaults to 1e-3
        eps (float, optional): error stoping criterion. Deafaults to 1e-3
        name (str, optional): Name of the model. Defaults to ""
    """
    os.makedirs("data/pt_models",exist_ok=True)
    if name == "":
        name = "prueba"
    writer = SummaryWriter("data/runs/"+name)
    resize = tv.transforms.Resize([img_size,img_size])
    train_dataset    = FacesDataset(images_csv_train,resize)
    val_dataset      = FacesDataset(images_csv_val,resize)
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=batch_size,shuffle=True,num_workers=4,pin_memory=True)
    val_dataloader =  DataLoader(val_dataset,batch_size=batch_size,num_workers=4,shuffle=False,pin_memory=True)
    vim = train_dataset[random.randint(0,len(train_dataset))]
    vim2p = vim.permute(1,2,0).numpy().astype("uint8")
    loss_fun   = SSIM_loss()
    pvloss = to.Tensor([2]).to(DEVICE)
    ptloss = to.Tensor([2]).to(DEVICE)
    optimizer  = to.optim.Adam(model.parameters(),lr=lr)
    nlr =lr
    for i in range(epochs):
        model.train()
        total_loss : to.Tensor = to.Tensor([0]).to(DEVICE)
        ssim_train =  to.Tensor([0]).to(DEVICE)
        for j, data in enumerate(tqdm(train_dataloader)):
            image = data
            image = image.to(DEVICE)
            optimizer.zero_grad()
            image_pred = model(image)
            loss = loss_fun.forward(image,image_pred)
            total_loss += loss /len(train_dataloader)
            ssim_i = SSIM(image,image_pred.detach())/len(train_dataloader)
            ssim_train += ssim_i
            loss.backward()
            optimizer.step()
            if (j+len(train_dataloader)*i)%(batch_size//2) == 0 and (j+i)!=0:
                nlr = nlr*0.999
                optimizer.param_groups[0]['lr'] = nlr
                writer.add_scalar('train/lr', nlr,j+(i+1)*len(train_dataloader)+1)
        writer.add_scalar('train/Loss', total_loss.detach().item(),(i+1)*len(train_dataloader)+1)
        writer.add_scalar("train/SSIM",ssim_train.detach().item(),(i+1)*len(train_dataloader)+1)
        model.eval()
        with to.no_grad():
            total_vloss : to.Tensor = to.Tensor([0]).to(DEVICE)
            ssim_val = to.Tensor([0]).to(DEVICE)
            for _, vdata in enumerate(tqdm(val_dataloader)):
                vimage  = vdata
                vimage = vimage.to(DEVICE)
                vimage_pred = model(vimage)
                vloss = loss_fun.forward(vimage,vimage_pred)
                total_vloss += vloss  /len(val_dataloader)
                ssim_val += SSIM(vimage,vimage_pred)/len(val_dataloader)
        
        if total_vloss < pvloss:
            to.save(model.state_dict(), "data/pt_models/{}.pt".format(name))
            pvloss = total_vloss
        
        print("Epoch: {}, tr_loss: {},  val_loss: {}, tr_SSIM: {}, val_SSIM: {}".format(
            i, round(total_loss.item(),6),round(total_vloss.item(),6), round(ssim_train.item(),4),round(ssim_val.item(),4)))
        writer.add_scalar('validation/Loss',total_vloss.detach().item(),(i+1)*len(train_dataloader)+1)
        writer.add_scalar("validation/SSIM",ssim_val.detach().item(),(i+1)*len(train_dataloader)+1)
        
        with to.no_grad():
            tim = model((vim[None,:]).to(DEVICE))
            tim =  tim.permute(0,2,3,1)
            tim = tim.detach().to("cpu").numpy()[0].astype("uint8")
            fig, axes = plt.subplots(1,2,tight_layout=True)
            axes[0].imshow(vim2p)
            axes[0].axis("off")
            axes[1].imshow(tim)
            axes[1].axis("off")
            writer.add_figure("image/validation",fig,i*len(train_dataloader)+1)
        epsilon = to.abs(total_loss-ptloss)
        ptloss = total_loss
        writer.add_scalar('train/Error', epsilon.detach().item(),(i+1)*len(train_dataloader)+1)
        if epsilon.detach().item() < eps:
            print("Error tolerance meet. Finishing training...")
            break
  
def autoencoder_test_CNN(model: AutoEncoder_CNN,test_csv:str, batch_size: int =200,img_size : int=128):
    """Test an autogamma encoder

    Args:
        model (Autoencoder_compact): Model to test
        test_csv (str): path to the csv of test, it must contain two columns
        the path of the images and the optimal gamma value
        batch_size (int, optional): batch size of the dataloader. Defaults to 200.
    """
    resizer = tv.transforms.Resize([img_size,img_size])
    test_dataloader =  DataLoader(FacesDataset(test_csv,transform=resizer),batch_size=batch_size,shuffle=False)
    model.eval()
    loss_fun   = SSIM_loss()
    with to.no_grad():
        times = []
        total_tloss : to.Tensor = to.Tensor([0]).to(DEVICE)
        ssim_test : to.Tensor = to.Tensor([0]).to(DEVICE)
        for _, tdata in enumerate(tqdm(test_dataloader)):
            timage  = tdata
            timage = timage.to(DEVICE)
            tick = time()
            timage_pred = model(timage)
            tock = time()
            tloss = loss_fun.forward(timage,timage_pred)
            times.append(tock-tick)
            ssim_test += SSIM(timage,timage_pred)/len(test_dataloader)
            total_tloss += tloss/len(test_dataloader)              
    print("Test Score: ",total_tloss.detach().to("cpu") )
    print("Mean encoder cpu: ",to.Tensor(times).mean()/1000, "ms")
    print("Mean SSIM value: ", ssim_test)

def train_gammaDecoder(
        model: GammaDecoder, images_csv_train: str,  images_csv_val: str,
        batch_size: int=200, epochs: int=100, img_size: float = 128,
        lr: float=1e-3, eps: float = 1e-7, name:str = "" ):
    os.makedirs("data/pt_models",exist_ok=True)
    if name == "":
        name = "prueba"
    writer = SummaryWriter("runs/"+name)
    resize = tv.transforms.Resize([img_size,img_size])
    train_dataset    = EncodedDataset(images_csv_train,resize)
    val_dataset      = EncodedDataset(images_csv_val,resize)
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=batch_size,shuffle=True,num_workers=4,pin_memory=True)
    val_dataloader =  DataLoader(val_dataset,batch_size=batch_size,num_workers=4,shuffle=False,pin_memory=True)
    loss_fun   = nn.MSELoss()
    pvloss = to.Tensor([1e100]).to(DEVICE)
    ptloss = to.Tensor([1e100]).to(DEVICE)
    optimizer  = to.optim.Adam(model.parameters(),lr=lr)
    for i in range(epochs):
        model.train()
        total_loss : to.Tensor = to.Tensor([0]).to(DEVICE)
        for j, data in enumerate(tqdm(train_dataloader)):
            tgamma, toimage  = data
            tgamma = tgamma.to(DEVICE)
            toimage = toimage.to(DEVICE)
            optimizer.zero_grad()
            gamma_pred = model(toimage)
            loss = loss_fun.forward(tgamma,gamma_pred)
            total_loss += loss/len(train_dataloader)
            loss.backward()
            optimizer.step()
            if  j% 100 ==0 :
                 optimizer.param_groups[0]["lr"] = lr**0.999
        writer.add_scalar("train_gamma/MSE",total_loss.detach().item(),(i+1)*len(train_dataloader)+1)
        model.eval()
        with to.no_grad():
            total_vloss : to.Tensor = to.Tensor([0]).to(DEVICE)
            for _, vdata in enumerate(tqdm(val_dataloader)):
                vgamma, vimage= vdata
                vgamma = vgamma.to(DEVICE)
                vimage = vimage.to(DEVICE)
                vgamma_pred = model(vimage)
                vloss = loss_fun.forward(vgamma,vgamma_pred)
                total_vloss += vloss/len(val_dataloader)

        print("Epoch: {}, training_loss: {},  validation_loss: {}".format(
            i, round(total_loss.item(),6),round(total_vloss.item(),6)))
        if total_vloss < pvloss:
            print("Saving model!")
            to.save(model.state_dict(), "data/pt_models/{}.pt".format(name))
            pvloss = total_vloss
            print("Best loss so far: "+str(pvloss.detach().item()))
    
        writer.add_scalar('validation_gamma/MSE',total_vloss.detach().item(),(i+1)*len(train_dataloader)+1)
        epsilon = to.abs(total_loss-ptloss)
        ptloss = total_loss
        writer.add_scalar('train/Error', epsilon.detach().item(),(i+1)*len(train_dataloader)+1)
        if epsilon.detach().item() < eps:
            print("Error tolerance meet. Finishing training...")
            break

def test_gammaDecoder(model: GammaDecoder,test_csv:str, batch_size=200, img_size: float = 128):
    """Test an autogamma encoder

    Args:
        model (Autoencoder_compact): Model to test
        test_csv (str): path to the csv of test, it must contain two columns
        the path of the images and the optimal gamma value
        batch_size (int, optional): batch size of the dataloader. Defaults to 200.
    """
    resizer = tv.transforms.Resize([img_size,img_size])
    test_dataloader =  DataLoader(EncodedDataset(test_csv,transform=resizer),batch_size=batch_size,shuffle=False)
    model.eval()
    loss_fun   = nn.L1Loss()
    with to.no_grad():
        times = []
        total_tloss : to.Tensor = to.Tensor([0]).to(DEVICE)
        for _, tdata in enumerate(tqdm(test_dataloader)):
            tgamma, timage = tdata
            tgamma = tgamma.to(DEVICE)
            timage = timage.to(DEVICE)
            tick = time()
            tgamma_pred = model(timage)
            tock = time()
            tloss = loss_fun.forward(tgamma_pred,tgamma)
            times.append(tock-tick)
            total_tloss += tloss/len(test_dataloader)
    print("Test Score: ",total_tloss.detach().to("cpu") )
    print("Mean encoder cpu: ",to.Tensor(times).mean()/1000, "ms")
