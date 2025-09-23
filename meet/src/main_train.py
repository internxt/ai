import click
import torch as to
from models import AutoEncoder_VAE, AutoEncoder_CNN, GammaDecoder
from trainer import *

@click.group()
def main():
    pass

@click.command()
@click.option('--t',help = "Path to your csv for training",required=True)
@click.option('--v',help = "Path to your csv for validation",required=True)
@click.option('--s', default = 128, help = "Size of the images for training")
@click.option('--b', default = 200, help = "Batch size for training")
@click.option('--lr', default=1e-3, help = "Learning rate")
@click.option('--e', default =200,  help = "Number of epochs for training")
@click.option('--n', default= "my_model", help= "Model pt file name")
@click.option('--r', default= 1e-7, help= "Error stoping criterion")
@click.option('--c', default= "", help= "Path to a checkpoint pt file")
def trainCNN(t: str,v: str,s:int,b:int,lr: float,e:int,n:str,r:float,c:str):
    """ CLI interface for training CNN models
    """
    model = AutoEncoder_CNN().to(DEVICE)
    if len(c)> 0:
        try:
            model.load_state_dict(to.load(c,weights_only=True))
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")
    train_autoencoder_CNN(model,t,v,img_size=s,epochs = e,name = n,batch_size=b,lr=lr,eps=r)

@click.command()
@click.option('--z',help = "Path to your csv for testing",required=True)
@click.option('--s', default = 128, help = "Size of the images for training")
@click.option('--b', default = 200, help = "Batch size for training")
@click.option('--c', default= "", help= "Path to a checkpoint pt file",required=True)
def testCNN(z:str,s:int,b:int,c:str):
    """ CLI interface for training AutoGamma models
    """
    model = AutoEncoder_CNN().to(DEVICE)
    if len(c)> 0:
        try:
            model.load_state_dict(to.load(c,weights_only=True))
            autoencoder_test_CNN(model,z,b,s)
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")

@click.command()
@click.option('--t',help = "Path to your csv for training",required=True)
@click.option('--v',help = "Path to your csv for validation",required=True)
@click.option('--s', default = 128, help = "Size of the images for training")
@click.option('--b', default = 200, help = "Batch size for training")
@click.option('--lr', default=1e-3, help = "Learning rate")
@click.option('--e', default =200,  help = "Number of epochs for training")
@click.option('--n', default= "my_model", help= "Model pt file name")
@click.option('--r', default= 1e-7, help= "Error stoping criterion")
@click.option('--c', default= "", help= "Path to a checkpoint pt file")
def trainVAE(t: str,v: str,z:str,s:int,b:int,lr: float,e:int,n:str,r:float,c:str):
    """ CLI interface for training AutoGamma models
    """
    model = AutoEncoder_VAE().to(DEVICE)
    if len(c)> 0:
        try:
            model.load_state_dict(to.load(c,weights_only=True))
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")
    train_autoencoder_VAE(model,t,v,img_size=s,epochs = e,name = n,batch_size=b,lr=lr,eps=r)

@click.command()
@click.option('--z',help = "Path to your csv for training",required=True)
@click.option('--s', default = 128, help = "Size of the images for training")
@click.option('--b', default = 200, help = "Batch size for training")
@click.option('--c', default= "", help= "Path to a checkpoint pt file",required=True)
def testVAE(z:str,s:int,b:int,c:str):
    model = AutoEncoder_VAE().to(DEVICE)
    if len(c)> 0:
        try:
            model.load_state_dict(to.load(c,weights_only=True))
            autoencoder_test_VAE(model,z,b,s)
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")

@click.command()
@click.option('--t',help = "Path to your csv for training",required=True)
@click.option('--v',help = "Path to your csv for validation",required=True)
@click.option('--s', default = 128, help = "Size of the images for training")
@click.option('--b', default = 200, help = "Batch size for training")
@click.option('--lr', default=1e-3, help = "Learning rate")
@click.option('--e', default =200,  help = "Number of epochs for training")
@click.option('--n', default= "my_model", help= "Model pt file name")
@click.option('--r', default= 1e-7, help= "Error stoping criterion")
@click.option('--c', default= "", help= "Path to a checkpoint pt file")
@click.option('--cpre', default= "", help= "Path to a VAE's checkpoint pt",required=True)
def trainG(t: str,v: str,s:int,b:int,lr: float,e:int,n:str,r:float,c:str,cpre:str,x:bool,mode:str):
    vae = AutoEncoder_VAE()
    try:
        vae.load_state_dict(to.load(cpre,weights_only=True))
    except Exception as error:
        print(f"Error loading the model : {error.__str__()}")
        return None
    model = GammaDecoder().to(DEVICE)
    if len(c)> 0:
        try:
            model.load_state_dict(to.load(c,weights_only=True))
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")
    train_gammaDecoder(model,vae,t,v,img_size=s,epochs = e,name = n,batch_size=b,lr=lr,eps=r)

@click.command()
@click.option('--z',help = "Path to your csv for testing",required=True)
@click.option('--s', default = 128, help = "Size of the images for training")
@click.option('--b', default = 200, help = "Batch size for training")
@click.option('--c', default= "", help= "Path to a checkpoint pt file")
@click.option('--cpre', default= "", help= "Path to a VAE's checkpoint pt",required=True)
def testG(z:str,s:int,b:int,c:str,x:bool,cpre:str):
    vae_dir = input("Provide VAE model dir: ")
    vae = AutoEncoder_VAE()
    try:
        vae.load_state_dict(to.load(vae_dir,weights_only=True))
    except Exception as error:
        print(f"Error loading the model : {error.__str__()}")
        return None
    model = GammaDecoder().to(DEVICE)
    if len(c)> 0:
        try:
            model.load_state_dict(to.load(c,weights_only=True))
            test_gammaDecoder(model,vae,z,b,s)
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")


main.add_command(trainCNN)
main.add_command(testCNN)
main.add_command(trainVAE)
main.add_command(testVAE)
main.add_command(trainG)
main.add_command(testG)

if __name__ == "__main__":
    main()
