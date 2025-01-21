import click
import os
import torch as to
from utilshf import build_csv
from trainerhf import fineTuneSpam, testModel
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer
from modelhf import *


@click.group()
def main():
    pass

@click.command()
@click.option("--t",help="Path to training dataset csv",required=True)
@click.option("--v", help="Path to validation dataset csv", required=True)
@click.option("--l", help="Max length for tokens", default=128)
@click.option("--nl", help="Number of layers", default=12)
@click.option("--b", help="Batch size", default=10)
@click.option("--e", help="Number of epochs",default=15)
@click.option("--lr", help="Learning rate",default=1e-5)
@click.option("--n", help="Models name when saved",default="spamHF")
@click.option("--c", help="Path to checkpoint", default="")
def training(t,v,l,nl,b,e,lr,n,c):
    """Fine tunes RoBERTa model"""
    fineTuneSpam(t,v,l,nl,b,e,lr,n,c)

@click.command()
@click.option("--z",help="Path to testing dataset csv",required=True)
@click.option("--l", help="Max length for tokens", default=128)
@click.option("--nl", help="Number of layers", default=12)
@click.option("--b", help="Batch size", default=10)
@click.option("--c", help="Path to checkpoint",required=True)
def testing(z,l,nl,b,c):
    """Test fine-tuned model"""
    testModel(z,l,nl,b,c)

@click.command()
@click.option("--c",help="Path to the fine-tuned model")
@click.option("--l", help="Max length for tokens", default=128)
@click.option("--nl", help="Number of layers", default=12)
@click.option("--n", help="Name for ONNX model", default="huggingSpam")
def exportOnnx(c,l,nl,n):
    """ Export model to ONNX
    """
    save_directory = os.path.join("data","pt_models",n+".onnx")
    model = RobertaForSpamClassification(l,nl)
    model.load_state_dict(to.load(c))
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    dummy_input = tokenizer("Dummy input", return_tensors="pt", padding='max_length', max_length=l)
    print("input size: ",dummy_input["input_ids"].shape)
    print("attention mask size; ",dummy_input["attention_mask"].shape)
    to.onnx.export(
    model,
    (dummy_input['input_ids'], dummy_input['attention_mask']),
    save_directory,
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"}
    },
    opset_version=20
    )
    tokenizer.save_pretrained(os.path.join("data","pt_models"))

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


main.add_command(training)
main.add_command(testing)
main.add_command(exportOnnx)
main.add_command(buildFolders)

if __name__ == "__main__":
    main()
