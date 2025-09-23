import click
import torch as to
from constants import *
from models import *
from trainers import *
from utils import *
from constants import BOWSIZE

@click.group()
def main():
    """ CLI interface for training Spam classification using RoBERTa algorithm
    """
    pass

@click.command()
@click.option('--t',help = "Path to your csv for training",required=True)
@click.option('--v',help = "Path to your csv for validation",required=True)
@click.option('--d',help= "Model dimension", default=256)
@click.option('--h',help= "Number of attention heads", default = 4)
@click.option('--l',help= "Tokens array length", default = 128)
@click.option('--b', default = 100, help = "Batch size for training")
@click.option('--nl', default = 2, help = "number of layers")
@click.option('--lr', default= 4e-5, help = "Learning rate")
@click.option('--e', default = 120,  help = "Number of epochs for training")
@click.option('--n', default= "my_model", help= "Model pt file name")
@click.option('--r', default= 1e-8, help= "Error stoping criterion")
@click.option('--c', default= "", help= "Path to a checkpoint pt file")
@click.option("--mode",default= "spam_nav",type=click.Choice(['spam','spam_nav',"transformer","cnn","hrm"], case_sensitive=False), help = "model to train")
@click.option("--tk",default=True,help="If true input csv are tokens instead of raw text")
def preTraining(t: str, v: str, d: int, h: int, l: int, 
                b: int, nl: int, lr: float, e: int, n: str, 
                r: float, c: str, mode: str, tk: bool):
    """RoBERTa pre-training phase
    """
    print("*"*20)
    print("BOW path:", BOWPATH, " with size: ", BOWSIZE)
    print("*"*20)
    print("Learning under mode: ", mode)
    print("*"*20)
    assert(t != ""); assert(t != None); assert(type(t)== str)
    assert(v != ""); assert(v != None); assert(type(v)== str)
    if mode == "spam":
        model = preEncoder(nl,BOWSIZE,d,h).to(DEVICE)
    elif mode == "spam_nav":
        model = preEncoderNaive(nl,BOWSIZE,d,h,l).to(DEVICE)
    elif mode == "transformer":
        model =  preTransformer(nl,BOWSIZE,d,h,l).to(DEVICE)
    elif mode == "cnn":
        model = prespam_CNN(nl,BOWSIZE,d,h,l).to(DEVICE)
    elif mode == "hrm":
        print("HRM does not need pretraining")
        return 
    if len(c)> 0:
        try:
            model.load_state_dict(to.load(c,weights_only=True))
            print("CHECKPOINT LOADED")
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")
    pretrain_encoder(model,t,v,l,nl,b,e,lr,r,n,tk,d,h)

@click.command()
@click.option('--t',help = "Path to your csv for training",required=True)
@click.option('--v',help = "Path to your csv for validation",required=True)
@click.option('--d',help= "Model dimension", default=256)
@click.option('--h',help= "Number of attention heads", default = 4)
@click.option('--l',help= "Tokens array length", default = 128)
@click.option('--b', default = 100, help = "Batch size for training")
@click.option('--nl', default = 2, help = "number of layers")
@click.option('--lr', default= 4e-5, help = "Learning rate")
@click.option('--e', default = 120,  help = "Number of epochs for training")
@click.option('--n', default= "my_model", help= "Model pt file name")
@click.option('--r', default= 1e-8, help= "Error stoping criterion")
@click.option('--cpre', default= "", help= "Path to a pretrained model pt file")
@click.option('--c', default= "", help= "Path to a checkpoint pt file")
@click.option("--mode",default= "spam_nav",type=click.Choice(['spam', 'spam_nav',"transformer","cnn","hrm"], case_sensitive=False), help = "model to train")
@click.option("--tk",default=True,help="If true input csv are tokens instead of raw text")
def training(t: str, v: str, d :int, h: int, l: int, b:int,
             nl: int, lr: float, e: int, n: str, r: float, 
             cpre: str, c: str, mode: str, tk: bool):
    """ RoBERTa model training phase
    """
    print("*"*20)
    print("BOW path:", BOWPATH, " with size: ", BOWSIZE)
    print("*"*20)
    print("Learning under mode: ", mode)
    print("*"*20)
    assert(t != ""); assert(t != None); assert(type(t)== str)
    assert(v != ""); assert(v != None); assert(type(v)== str)
    loaded = False
    if mode == "spam":
        model = spamDetector(nl,l,d,h,BOWSIZE).to(DEVICE)
    elif mode == "spam_nav":
        model = spamDetectorNaive(nl,BOWSIZE,d,h,l).to(DEVICE)
    elif mode == "transformer":
        model = spamDetectorSMS(nl,BOWSIZE,d,h,l).to(DEVICE)
    elif mode == "cnn":
        model = spam_CNN(nl,BOWSIZE,d,h,l).to(DEVICE)
    elif mode == "hrm":
        model = HRM(nl,BOWSIZE,d,h,l).to(DEVICE)
    if len(c)> 0:
        try:
            model.load_state_dict(to.load(c,weights_only=True))
            loaded = True
            print("CHECKPOINT LOADED: "+ c)
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")
    if len(cpre)> 0 and loaded == False:
        premod=None
        if mode == "spam":
            premod = preEncoder(nl,BOWSIZE,d,h).to(DEVICE)
            try:
                model.embedding = premod.embedding
                model.transformer = premod.transformer
                print("PRE-TRAINED MODEL LOADED: "+ cpre)
            except Exception as error:
                print(f"Error loading the model : {error.__str__()}")
        elif mode == "spam_nav":
            premod = preEncoderNaive(nl,BOWSIZE,d,h,l).to(DEVICE)
            try:
                premod.load_state_dict(to.load(cpre,weights_only=True))
                model.embedding = premod.embedding
                model.layers = premod.layers
                print("PRE-TRAINED MODEL LOADED: "+ cpre)
            except Exception as error:
                print(f"Error loading the model : {error.__str__()}")
        elif mode == "transformer":
            premod =  preTransformer(nl,BOWSIZE,d,h,l).to(DEVICE)
            try:
                premod.load_state_dict(to.load(cpre,weights_only=True))
                model.embedding = premod.embedding
                model.memory = premod.memory
                model.layers_decoder = premod.layers_decoder
                model.layers_encoder = premod.layers_encoder
                print("PRE-TRAINED MODEL LOADED: "+ cpre)
            except Exception as error:
                print(f"Error loading the model : {error.__str__()}")
        elif mode == "cnn":
            premod =  prespam_CNN(nl,BOWSIZE,d,h,l).to(DEVICE)
            try:
                premod.load_state_dict(to.load(cpre,weights_only=True))
                model.embedding = premod.embedding
                model.tham = premod.encoder
                model.tspam = premod.encoder
                print("PRE-TRAINED MODEL LOADED: "+ cpre)
            except Exception as error:
                print(f"Error loading the model : {error.__str__()}")
        elif mode=="hrm":
            print("The model does not need pretraining")
        del premod
    train_encoder_transformer(model,t,v,nl,l,b,e,lr,r,n,tk,d,h)

@click.command()
@click.option('--z',help = "Path to your csv for testing",required=True)
@click.option('--d',help= "Model dimension", default=256)
@click.option('--h',help= "Number of attention heads", default = 4)
@click.option('--l',help= "Tokens array length", default = 128)
@click.option('--b', default = 100, help = "Batch size for testing")
@click.option('--nl', default = 2, help = "number of layers")
@click.option('--c', default= "", help= "Path to a model pt file")
@click.option("--mode",default= "spam_nav",type=click.Choice(['spam', 'spam_nav',"transformer","cnn","hrm"], case_sensitive=False), help = "model to test")
@click.option("--tk",default=True,help="If true input csv are tokens instead of raw text")
def testing(z: str, d : int, h: int, l: int, b: int, 
            nl: int, c: str, mode: str,tk:bool):
    """ Testing models phase
    """
    print("*"*20)
    print("BOW path:", BOWPATH, " with size: ", BOWSIZE)
    print("*"*20)
    print("Learning under mode: ", mode)
    print("*"*20)
    assert(z != ""); assert(z != None); assert(type(z)== str)
    if mode == "spam":
        model = spamDetector(nl,l,d,h,BOWSIZE).to(DEVICE)
    elif mode == "spam_nav":
        model = spamDetectorNaive(nl,BOWSIZE,d,h,l).to(DEVICE)
    elif mode == "transformer":
        model = spamDetectorSMS(nl,BOWSIZE,d,h,l).to(DEVICE)
    elif mode == "cnn":
        model = spam_CNN(nl,BOWSIZE,d,h,l).to(DEVICE)
    elif mode == "hrm":
        model = HRM(nl,BOWSIZE,d,h,l).to(DEVICE)
    if len(c)> 0:
        try:
            model.load_state_dict(to.load(c,weights_only=True))
            print("CHECKPOINT LOADED: "+ c)
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")
    test_encoder_transformer(model,z,l,b,tk)

@click.command()
@click.option('--vpath',help = "Path where the BoW csv and json will be saved",required=True)
@click.option('--rpath',help = "Path where the BoW csv and json will be saved",required=True)
@click.option('--csvpath',help = "Path to a csv with a 'path' column, whose instances are txt files paths",required=True)
@click.option('--size',help = "Size of Bow",required=True,default=8000)
def buildingBOW(vpath: str, rpath:str,csvpath:str,size:int):
    """Builds a bag of words (BoW) and its rules
    """
    print("*"*20)
    print("This process may need several hours to complete, dependign on the corpus size and BoW size")
    print("*"*20)
    _ = bpeBOW(csvpath,vpath,rpath,size)

@click.command()
@click.option('--paths',help = "CSV with the input and output paths of the tokenized text",required=True)
@click.option('--size',help = "Number of tokens to represent the texts",default=500)
def tokentexts(paths: str, size :int):
    """ Tokenizes folders with .txt files. The paths csv must have two columns, "ifolder" and "ofolder"
    """
    print("*"*20)
    print("BOW path:", BOWPATH, " with size: ", BOWSIZE)
    print("*"*20)
    print("*"*20)
    print("This process may need several hours to complete, dependign on the corpus size and BoW size")
    print("*"*20)
    folders = pd.read_csv(paths)
    nfiles = len(folders)
    for i in range(nfiles):
        ifol = folders.iloc[i]["ifolder"]
        ofol = folders.iloc[i]["ofolder"]
        tokenize_texts(ifol,ofol,size)

@click.command()
@click.option('--jsonpath',help = "Json with all the required constants",required=True)
@click.option('--build',help = "Sorts datasets if they are raw downloaded",default=True)
def buildFolders(jsonpath: str, build :int):
    """ Sorts messages into folders and builds training, testing and validation csvs. 
    """
    print("*"*20)
    print("This process may need several hours to complete if '--build True', dependign on the corpus size and BoW size")
    print("*"*20)
    build_csv(jsonpath,build)

@click.command()
@click.option('--c',help = "Path of the model to be exported",required=True)
@click.option('--d',help= "Model dimension", default=256)
@click.option('--h',help= "Number of attention heads", default = 4)
@click.option('--l',help= "Tokens array length", default = 128)
@click.option('--nl',help = "Nomber of layers of the model",required=True,default=2)
@click.option('--outputpath',help="Folder where the model will be saved",required=True)
@click.option("--name",help= "Name of the onnx model",default="spam")
@click.option("--mode",default= "spam_nav",type=click.Choice(['spam_nav',"transformer","cnn","hrm"], case_sensitive=False), help = "model to export")
@click.option('--opset',help = "Opset version to export the model",default=20)
def onnExport(c:str, d: int, h: int, l :int, nl:int, 
              outputpath: str, name: str="spam",
              mode: str ="spam_nav", opset: int=20):
    """ Exports Onnx models, only for spam_nav 
    """
    os.makedirs(outputpath,exist_ok=True)
    outputname = os.path.join(outputpath,name+".onnx")
    if mode == "spam_nav":
        pytorch_model = spamDetectorNaive(nl,BOWSIZE,d,h,l)
    elif mode == "transformer":
        pytorch_model = spamDetectorSMS(nl,BOWSIZE,d,h,l)
    elif mode == "cnn":
        pytorch_model =spam_CNN(nl,BOWSIZE,d,h,l)
    elif mode == "hrm":
        pytorch_model =HRM(nl,BOWSIZE,d,h,l)
    try:
        pytorch_model.load_state_dict(to.load(c,weights_only=True,map_location=to.device('cpu')))
        print("CHECKPOINT LOADED: "+ c)
    except Exception as e:
        print("Model not loaded because: "+ e.__str__())
    pytorch_model.eval()
    dummy_input = to.zeros([1,l]).long()
    to.onnx.export(
        pytorch_model, 
        dummy_input, outputname, 
        input_names=['input'],
        output_names= ['output'],
        opset_version=opset,
        dynamic_axes={
        "input": {0:"batch",1:"ntokens"}, 
        "output": {0:"batch",1:"label"}
        },
        do_constant_folding=True
    )

main.add_command(training)
main.add_command(preTraining)
main.add_command(testing)
main.add_command(buildingBOW)
main.add_command(onnExport)
main.add_command(tokentexts)
main.add_command(buildFolders)

if __name__ == "__main__":
    main()
