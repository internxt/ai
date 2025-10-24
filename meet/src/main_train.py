import click
import torch as to
from models import *
from trainer import *
from constants import *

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
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")
    autoencoder_test_CNN(model,z,b,s)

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
def trainG(t: str,v: str,s:int,b:int,lr: float,e:int,n:str,r:float,c:str):
    model = GammaDecoder().to(DEVICE)
    if len(c)> 0:
        try:
            model.load_state_dict(to.load(c,weights_only=True))
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")
    train_gammaDecoder(model,t,v,img_size=s,epochs = e,name = n,batch_size=b,lr=lr,eps=r)

@click.command()
@click.option('--z',help = "Path to your csv for testing",required=True)
@click.option('--s', default = 128, help = "Size of the images for training")
@click.option('--b', default = 200, help = "Batch size for training")
@click.option('--c', default= "", help= "Path to a checkpoint pt file")
def testG(z:str,s:int,b:int,c:str):
    model = GammaDecoder().to(DEVICE)
    if len(c)> 0:
        try:
            model.load_state_dict(to.load(c,weights_only=True))
            test_gammaDecoder(model,z,b,s)
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")

@click.command()
@click.option('--c',help = "Path to your pt checkpoit")
@click.option('--gc',help = "Path to your gamma pt checkpoit")
@click.option('--n', default = 'prueba', help = "Name of the output onnx files")
@click.option('--outpath', default = 'data/pt_models', help = "Path of fodler where the ONNX wll be saved")
@click.option('--mode', default= "CNN", type=click.Choice(['CNN',"VAE"], case_sensitive=False), help= "Path to a checkpoint file")
@click.option('--opset', default= 20, help= "ONNX Opset version")
def exportOnnx(c : str, gc: str, n: str, outpath: str, mode: str,opset: int):
    assert c.endswith('.pt') or c.endswith('.pth')
    assert opset < 22 and opset > 1
    outEn = os.path.join(outpath,n+'_Encoder.onnx')
    outDe = os.path.join(outpath,n+'_Decoder.onnx')
    if mode == 'CNN': 
        dummy_input_encoder  = to.zeros([1,480,640,4])
        pytorch_model : AutoEncoder_CNN = AutoEncoder_CNN()
        gamma_model : GammaDecoder = GammaDecoder()
        try:
            pytorch_model.load_state_dict(to.load(c,weights_only=True))
            print("*"*20)
            print("Encoder model loaded")
            print("*"*20)
        except Exception as error:
            print("*"*20)
            print(f"Error loading the model : {error.__str__()}")
            print("*"*20)
        try:
            gamma_model.load_state_dict(to.load(gc,weights_only=True))
            print("*"*20)
            print("Gamma model loaded")
            print("*"*20)
        except Exception as error:
            print("*"*20)
            print(f"Error loading the model : {error.__str__()}")
            print("*"*20)
        encoder_model = Encoder_CNN()
        decoder_model = Decoder_CNN()
        encoder_model = pytorch_model.encoder
        decoder_model = pytorch_model.decoder
        encoder_model = Encoder_CNN_WRAP(encoder_model,gamma_model)
        decoder_model = Decoder_CNN_WRAP(decoder_model)
        encoder_model.eval()
        decoder_model.eval()
        dummy_input_decoder =  encoder_model(dummy_input_encoder)
    if mode == 'VAE':
        dummy_input_encoder  = to.zeros([1,4,480,640])
        pytorch_model : AutoEncoder_VAE = AutoEncoder_VAE()
        try:
            pytorch_model.load_state_dict(to.load(c,weights_only=True))
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")
        encoder_model = Encoder_VAE()
        decoder_model = Decoder_VAE()
        encoder_model = pytorch_model.encoder
        decoder_model = pytorch_model.decoder
        encoder_model.eval()
        decoder_model.eval()
        dummy_input_decoder =  encoder_model(dummy_input_encoder)

    to.onnx.export(
        encoder_model, dummy_input_encoder, outEn,
        input_names=['input'],
        output_names= ['output'],
        opset_version=opset,
        dynamic_axes={
            "input": {0:"batch",1:"channels",2:"height",3:"width"}, 
            "ouput":{0:"batch",1:"channels",2:"height",3:"width"}
            },
        do_constant_folding=True)
    to.onnx.export(
        decoder_model, dummy_input_decoder, outDe,
        input_names=['input'],
        output_names= ['output'],
        opset_version=opset,
        dynamic_axes={
            "input": {0:"batch",1:"channels",2:"height",3:"width"},
            "ouput":{0:"batch",1:"channels",2:"height",3:"width"}
            },
        do_constant_folding=True)



main.add_command(trainCNN)
main.add_command(testCNN)
main.add_command(trainVAE)
main.add_command(testVAE)
main.add_command(trainG)
main.add_command(testG)
main.add_command(exportOnnx)

if __name__ == "__main__":
    main()
