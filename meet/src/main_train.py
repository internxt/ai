import click
import torch as to
from models import AutoEncoder_VAE, AutoEncoder_CNN, GammaDecoder
from trainer import *

@click.command()
@click.option('--t',help = "Path to your csv for training")
@click.option('--v',help = "Path to your csv for validation")
@click.option('--z',help = "Path to your csv for testing")
@click.option('--s', default = 128, help = "Size of the images for training")
@click.option('--b', default = 200, help = "Batch size for training")
@click.option('--lr', default=1e-3, help = "Learning rate")
@click.option('--e', default =200,  help = "Number of epochs for training")
@click.option('--n', default= "my_model", help= "Model pt file name")
@click.option('--r', default= 1e-7, help= "Error stoping criterion")
@click.option('--c', default= "", help= "Path to a checkpoint pt file")
@click.option("--x", default= False, help = "Does only testing, --c should be required")
@click.option("--mode",default= "vae",type=click.Choice(['cnn', 'vae', "gamma"], case_sensitive=False), help = "model to train")
def main(t: str,v: str,z:str,s:int,b:int,lr: float,e:int,n:str,r:float,c:str,x:bool,mode:str):
    """ CLI interface for training AutoGamma models
    """
    mode = mode.lower()
    if mode == "cnn":
        model = AutoEncoder_CNN().to(DEVICE)
        if len(c)> 0:
            try:
                model.load_state_dict(to.load(c,weights_only=True))
            except Exception as error:
                print(f"Error loading the model : {error.__str__()}")
        if x:
            autoencoder_test_CNN(model,z,b,s)
        else:
            train_autoencoder_CNN(model,t,v,img_size=s,epochs = e,name = n,batch_size=b,lr=lr,eps=r)
            autoencoder_test_CNN(model,z,b,s)

    elif mode == "vae":
        model = AutoEncoder_VAE().to(DEVICE)
        if len(c)> 0:
            try:
                model.load_state_dict(to.load(c,weights_only=True))
            except Exception as error:
                print(f"Error loading the model : {error.__str__()}")
        if x:
            autoencoder_test_VAE(model,z,b,s)
        else:
            train_autoencoder_VAE(model,t,v,img_size=s,epochs = e,name = n,batch_size=b,lr=lr,eps=r)
            autoencoder_test_VAE(model,z,b,s)
    elif mode == "gamma":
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
            except Exception as error:
                print(f"Error loading the model : {error.__str__()}")
        if x:
            test_gammaDecoder(model,vae,z,b,s)
        else:
            train_gammaDecoder(model,vae,t,v,img_size=s,epochs = e,name = n,batch_size=b,lr=lr,eps=r)
            test_gammaDecoder(model,vae,z,b,s)


if __name__ == "__main__":
    main()
