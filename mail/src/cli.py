import click
import torch as to
from .constants import *
from .models import *
from .trainers import *
from .utils import *
from .pydanticmodels import *
from .tokenizer import *
from .dataset import *
from .quantization import *


@click.group()
def main():
    """CLI interface for training Spam classification using RoBERTa algorithm"""


@click.command()
@click.option("--config", help="Config JSON file path", required=True)
def preTrain(config: str):
    """RoBERTa pre-training phase"""
    configjson = loadJSON(config)
    cf = configall(**configjson)
    bo = loadJSON(cf.bowpath)
    print("*"*20)
    print("Language size: "+ str(len(bo)))
    print("*"*20)
    num_gpus = 0
    device = cf.device
    if device == "cuda":
        num_gpus = to.cuda.device_count()
        print(f"Number of available GPUs: {num_gpus}")
        for i in range(num_gpus):
            print(f"GPU {i}: {to.cuda.get_device_name(i)}")
    elif device.startswith("cuda:"):
        idgpu = device[5:]
        num_gpus = 1
        print(f"GPU {idgpu}: {to.cuda.get_device_name(eval(idgpu))}")
    if cf.mode == "spam":
        model = preEncoder(cf.nlayers, len(bo), cf.hidden_dim, cf.number_heads)
    elif cf.mode == "spam_nav":
        model = preEncoderNaive(
            cf.nlayers,
            len(bo),
            cf.hidden_dim,
            cf.number_heads,
            cf.length,
            cf.pos_encoding
        )
    elif cf.mode == "transformer":
        model = preTransformer(
            cf.nlayers,
            len(bo),
            cf.hidden_dim,
            cf.number_heads,
            cf.length,
            cf.pos_encoding,
        )
    elif cf.mode == "hrm":
        print("HRM does not need pretraining")
        return
    elif cf.mode == "huggingface":
        if cf.huggingface.pretrain:
            print("HuggingFace model is already pretrained")
            return
        else:
            model = preRobertaForSpamClassification(cf.length, cf.nlayers, cf.hidden_dim, cf.number_heads, len(bo))
    elif cf.mode == "dense":
        print("Dense model does not require pre-training")
    if len(cf.pretraining.checkpoint) > 0:
        try:
            model.load_state_dict(to.load(cf.pretraining.checkpoint, weights_only=True))
            print("CHECKPOINT LOADED")
        except Exception as error:
            print(f"Error loading the model : {error.__str__}")
    pretrain_encoder(model, cf, num_gpus, device)


@click.command()
@click.option("--config", help="Path to your config JSON", required=True)
def train(config: str):
    """RoBERTa model training phase"""
    num_gpus = 0
    configjson = loadJSON(config)
    cf = configall(**configjson)
    bo = loadJSON(cf.bowpath)
    print("*"*20)
    print("Language size: "+ str(len(bo)))
    print("*"*20)
    device = cf.device
    if device == "cuda":
        num_gpus = to.cuda.device_count()
        print(f"Number of available GPUs: {num_gpus}")
        for i in range(num_gpus):
            print(f"GPU {i}: {to.cuda.get_device_name(i)}")
    elif device.startswith("cuda:"):
        idgpu = device[5:]
        num_gpus = 1
        print(f"GPU {idgpu}: {to.cuda.get_device_name(eval(idgpu))}")
    loaded = False
    model = None
    if cf.mode == "spam":
        model = spamDetector(
            cf.nlayers, 
            cf.length, 
            cf.hidden_dim, 
            cf.number_heads, 
            len(bo), 
            cf.classlayers, 
            cf.nclasses
        )
    elif cf.mode == "spam_nav":
        model = spamDetectorNaive(
            cf.nlayers,
            len(bo),
            cf.hidden_dim,
            cf.number_heads,
            cf.length,
            cf.classlayers,
            cf.nclasses,
            cf.pos_encoding,
        )
    elif cf.mode == "transformer":
        model = spamTransformer(
            cf.nlayers,
            len(bo),
            cf.hidden_dim,
            cf.number_heads,
            cf.length,
            cf.classlayers,
            cf.nclasses,
            cf.pos_encoding,
        )
    elif cf.mode == "hrm":
        model = HRM(
            cf.nlayers,
            len(bo),
            cf.hidden_dim,
            cf.number_heads,
            cf.length,
            2,
            2,
            cf.classlayers,
            cf.nclasses,
            cf.pos_encoding,
        )
    elif cf.mode == "huggingface":
        model = RobertaForSpamClassification(
            cf.length, cf.nlayers, cf.nclasses, cf.hidden_dim, cf.number_heads, len(bo), cf.huggingface.pretrain
        )
    elif cf.mode == "dense":
        model = DenseClassifier(len(bo),cf.hidden_dim, cf.length,cf.classlayers,cf.nclasses, cf.pos_encoding)
    if len(cf.training.checkpoint) > 0:
        try:
            model.load_state_dict(to.load(cf.training.checkpoint, weights_only=True))
            loaded = True
            print("CHECKPOINT LOADED: " + cf.training.checkpoint)
        except Exception as error:
            print(f"Error loading the model : {error.__str__()}")
    if len(cf.training.precheckpoint) > 0 and loaded is False:
        premod = None
        if cf.mode == "spam":
            premod = preEncoder(cf.nlayers, len(bo), cf.hidden_dim, cf.number_heads)
            try:
                premod.load_state_dict(
                    to.load(cf.training.precheckpoint, weights_only=True)
                )
                model.embedding = premod.embedding
                model.transformer = premod.transformer
                print("PRE-TRAINED MODEL LOADED: " + cf.training.precheckpoint)
            except Exception as error:
                print(f"Error loading the model : {error.__str__()}")
        elif cf.mode == "spam_nav":
            premod = preEncoderNaive(
                cf.nlayers, len(bo), cf.hidden_dim, cf.number_heads, cf.length, cf.pos_encoding
            )
            try:
                premod.load_state_dict(
                    to.load(cf.training.precheckpoint, weights_only=True)
                )
                model.embedding = premod.embedding
                model.layers = premod.layers
                print("PRE-TRAINED MODEL LOADED: " + cf.training.precheckpoint)
            except Exception as error:
                print(f"Error loading the model : {error.__str__()}")
        elif cf.mode == "transformer":
            premod = preTransformer(
                cf.nlayers, len(bo), cf.hidden_dim, cf.number_heads, cf.length, cf.pos_encoding
            )
            try:
                premod.load_state_dict(
                    to.load(cf.training.precheckpoint, weights_only=True)
                )
                model.embedding = premod.embedding
                model.memory = premod.memory
                model.layers_decoder = premod.layers_decoder
                model.layers_encoder = premod.layers_encoder
                print("PRE-TRAINED MODEL LOADED: " + cf.training.precheckpoint)
            except Exception as error:
                print(f"Error loading the model : {error.__str__()}")
        elif cf.mode == "hrm":
            print("The model does not need pretraining")
        elif cf.mode == "huggingface":
            premod = preRobertaForSpamClassification(cf.length, cf.nlayers, cf.hidden_dim, cf.number_heads, len(bo))
            try:
                premod.load_state_dict(
                    to.load(cf.training.precheckpoint, weights_only=True)
                )
                model.roberta = premod.roberta
                print("PRE-TRAINED MODEL LOADED: " + cf.training.precheckpoint)
            except Exception as error:
                print(f"Error loading the model : {error.__str__()}")
        del premod
    train_encoder_transformer(model, cf, num_gpus, device)


@click.command()
@click.option("--config", help="Path to your testing JSON config file", required=True)
def test(config: str):
    """Testing models phase"""
    num_gpus = 1
    configjson = loadJSON(config)
    cf = configall(**configjson)
    bo = loadJSON(cf.bowpath)
    device = cf.device
    if device == "cuda":
        num_gpus = to.cuda.device_count()
        print(f"Number of available GPUs: {num_gpus}")
        for i in range(num_gpus):
            print(f"GPU {i}: {to.cuda.get_device_name(i)}")
    elif device.startswith("cuda:"):
        idgpu = device[5:]
        num_gpus = 1
        print(f"GPU {idgpu}: {to.cuda.get_device_name(eval(idgpu))}")
    model = None
    if cf.mode == "spam":
        model = spamDetector(
            cf.nlayers, 
            cf.length, 
            cf.hidden_dim, 
            cf.number_heads, 
            len(bo),            
            cf.classlayers,
            cf.nclasses,
        )
    elif cf.mode == "spam_nav":
        model = spamDetectorNaive(
            cf.nlayers,
            len(bo),
            cf.hidden_dim,
            cf.number_heads,
            cf.length,
            cf.classlayers,
            cf.nclasses,
            cf.pos_encoding,
        )
    elif cf.mode == "transformer":
        model = spamTransformer(
            cf.nlayers,
            len(bo),
            cf.hidden_dim,
            cf.number_heads,
            cf.length,
            cf.classlayers,
            cf.nclasses,
            cf.pos_encoding,
        )
    elif cf.mode == "hrm":
        model = HRM(
            cf.nlayers,
            len(bo),
            cf.hidden_dim,
            cf.number_heads,
            cf.length,
            2,
            2,
            cf.classlayers,
            cf.nclasses,
            cf.pos_encoding,
        )
    elif cf.mode == "huggingface":
        model = RobertaForSpamClassification(
            cf.length, cf.nlayers, 2, cf.hidden_dim, cf.number_heads, len(bo), cf.huggingface.pretrain
        )
    elif cf.mode == "dense":
        model = DenseClassifier(len(bo),cf.hidden_dim, cf.length,cf.classlayers,cf.nclasses, cf.pos_encoding)
    if len(cf.testing.checkpoint) > 0:
        try:
            model.load_state_dict(to.load(cf.testing.checkpoint, weights_only=True))
            print("CHECKPOINT LOADED: " + cf.testing.checkpoint)
        except Exception as error:
            print(f"Error loading the model : {error.__str__}")
    test_encoder_transformer(model, cf, num_gpus, device)


@click.command()
@click.option("--config", help="Path of the JSON config file", required=True)
def exportONNX(config: str):
    """Exports Onnx models, only for spam_nav"""
    configjson = loadJSON(config)
    cf = configall(**configjson)
    bo = loadJSON(cf.bowpath)
    os.makedirs(cf.exporting.ouputonnx, exist_ok=True)
    outputname = os.path.join(cf.exporting.ouputonnx, cf.exporting.name + ".onnx")
    model = None
    if cf.mode == "spam_nav":
        model = spamDetectorNaive(
            cf.nlayers,
            len(bo),
            cf.hidden_dim,
            cf.number_heads,
            cf.length,
            cf.classlayers,
            cf.nclasses,
            cf.pos_encoding,
        )
    elif cf.mode == "transformer":
        model = spamTransformer(
            cf.nlayers,
            len(bo),
            cf.hidden_dim,
            cf.number_heads,
            cf.length,
            cf.classlayers,
            cf.nclasses,
            cf.pos_encoding,
        )
    elif cf.mode == "hrm":
        model = HRM(
            cf.nlayers,
            len(bo),
            cf.hidden_dim,
            cf.number_heads,
            cf.length,
            2,
            2,
            cf.classlayers,
            cf.nclasses,
            cf.pos_encoding,
        )
    elif cf.mode == "huggingface":
        model = RobertaForSpamClassification(
            cf.length, cf.nlayers, cf.nclasses, cf.hidden_dim, cf.number_heads, len(bo)
        )
    elif cf.mode == "dense":
        model = DenseClassifier(len(bo),cf.hidden_dim, cf.length,cf.classlayers,cf.nclasses, cf.pos_encoding)
    try:
        model.load_state_dict(
            to.load(
                cf.exporting.checkpoint,
                weights_only=True,
                map_location=to.device("cpu"),
            )
        )
        print("CHECKPOINT LOADED: " + cf.exporting.checkpoint)
    except Exception as e:
        print("Model not loaded because: " + e.__str__)
    model.eval()
    if cf.mode != "huggingface":
        if cf.exporting.bits16 is True:
            model = model.half()
            dummy_input = (to.zeros([1, cf.length]).long(), to.ones([1, cf.length]).half())
        else:
            dummy_input = (to.zeros([1, cf.length]).long(), to.ones([1, cf.length]))
        
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        input_m = tokenizer(
            "Dummy input",
            return_tensors="pt",
            padding="max_length",
            max_length=cf.length,
        )
        if cf.exporting.bits16 is True:
            model = model.half()
            dummy_input = (input_m["input_ids"], input_m["attention_mask"].half())
        else:
            dummy_input = (input_m["input_ids"], input_m["attention_mask"])
    if cf.mode != "spam_nav":
        to.onnx.export(
            model,
            dummy_input,
            outputname,
            input_names=["input", "attention"],
            output_names=["output"],
            opset_version=cf.exporting.opset,
            dynamic_axes={
                "input": {0: "batch", 1: "ntokens"},
                "output": {0: "batch", 1: "label"},
            },
            dynamo=False,
            do_constant_folding=False,
        )
    else:
        model = spamDetectorNaiveFeatures(model)
        if cf.quantize.apply is True:
            # model = quantize_spamnav(model,cf)
            model = model 
        to.onnx.export(
            model,
            dummy_input,
            outputname,
            input_names=["input", "attention"],
            output_names=["output","saliencies"],
            opset_version=cf.exporting.opset,
            dynamic_axes={
                "input": {0: "batch", 1: "ntokens"},
                "attention": {0: "batch", 1: "ntokens"},
                "output": {0: "batch", 1: "label"},
                "saliencies" : {0: "batch", 1: "postoken"}
            },
            dynamo=False
        )


@click.command()
@click.option(
    "--vpath",
    help="Path where the BoW json and merges txt will be saved",
    required=True,
)
@click.option("--name", help="Custom name for the outputs", default="")
@click.option(
    "--csvpath",
    help="Path to a txt with the corpus",
    required=True,
)
@click.option("--size", help="Size of Bow", default=8000)
def buildBOW(vpath: str, name: str, csvpath: str, size: int):
    """Builds a bag of words (BoW) and its rules"""
    print("*" * 20)
    print(
        "This process may need several hours to complete, dependign on the corpus size and BoW size"
    )
    print("*" * 20)
    _ = bpeBOW(csvpath, vpath, name, size)


@click.command()
@click.option(
    "--paths",
    help="CSV with the input and output paths of the tokenized text",
    required=True,
)
@click.option("--size", help="Number of tokens to represent the texts", default=500)
@click.option("--config", help="Path to training JSON file", required=True)
def tokentexts(paths: str, size: int, config: str):
    """Tokenizes folders with .txt files. The paths csv must have two columns, "ifolder" and "ofolder" """
    configjson = loadJSON(config)
    cf = configall(**configjson)
    bo = loadJSON(cf.bowpath)
    with open(cf.bowrules,"r") as f:
        ru = f.read()
        ru = ru.split("\n")[:-1]
    print("*" * 20)
    print("BOW path:", cf.bowpath, " with size: ", len(bo))
    print("*" * 20)
    print("*" * 20)
    print(
        "This process may need several hours to complete, dependign on the corpus size and BoW size"
    )
    print("*" * 20)
    folders = pd.read_csv(paths)
    nfiles = len(folders)
    for i in range(nfiles):
        ifol = folders.iloc[i]["ifolder"]
        ofol = folders.iloc[i]["ofolder"]
        tokenize_texts(ifol, ofol, bo, ru, size)


@click.command()
@click.option("--jsonpath", help="Json with all the required constants", required=True)
@click.option("--build", help="Sorts datasets if they are raw downloaded", default=True)
def buildFolders(jsonpath: str, build: bool):
    """Sorts messages into folders and builds training, testing and validation csvs."""
    print("*" * 20)
    print(
        "This process may need several hours to complete if '--build True', dependign on the corpus size and BoW size"
    )
    print("*" * 20)
    build_csv(jsonpath, build)


@click.command()
@click.option("--tr_txt", help="Training .txt", required=True)
@click.option(
    "--out_dir", help="Folder where merges and vocab will be saved", required=True
)
@click.option("--size", help="tokenizer size", required=True)
def buildTokensHF(tr_txt: str, out_dir: str, size: int):
    """Creates a custom vocab and merges for huggingFace models"""
    train_huggingFace_token(tr_txt, out_dir, eval(size))


@click.command()
@click.option("--in_terms", help="Path to JSON with wiki terms", required=True)
@click.option(
    "--out_folder",
    help="Folder where the wikipages are saved in txt files",
    required=True,
)
@click.option(
    "--out_txt", help="Path where .txt collapsing file will be saved", required=True
)
@click.option("--out_csv", help="Path where .csv file will be saved", required=True)
@click.option("--lang", help="Wiki language", required=True)
def buildWiki(in_terms: str, out_folder: str, out_txt: str, out_csv: str, lang: str):
    """Creates a corpus using wikipedia search terms"""
    scrap_wiki(in_terms, out_folder, lang)
    collapse_wikis(out_folder, out_txt)
    create_wiki_csv(out_folder, out_csv)


@click.command()
@click.option(
    "--in_folder",
    help="Folder to be translated",
    required=True,
)
@click.option(
    "--out_folder", help="Folder with the output translations ", required=True
)
@click.option(
    "--batchsize", help="Size of the batch for deep translation",
)
def translateFolders(in_folder: str, out_folder: str, batchsize: int):
    """Translates folder with subfolders with ham/spam subfolders """
    folders_translate(in_folder, out_folder, eval(batchsize))


@click.command()
@click.option(
    "--in_folder",
    help="Folder where the wikipages are saved in txt files",
    required=True,
)
@click.option(
    "--out_txt", help="Path where .txt collapsing file will be saved", required=True
)
def collapseFolder(in_folder: str, out_txt: str):
    """ Collapses txt files from an input folder into a single txt"""
    collapse_wikis(in_folder, out_txt)


main.add_command(train)
main.add_command(preTrain)
main.add_command(test)
main.add_command(exportONNX)
main.add_command(tokentexts)
main.add_command(buildBOW)
main.add_command(buildFolders)
main.add_command(buildTokensHF)
main.add_command(buildWiki)
main.add_command(collapseFolder)
main.add_command(translateFolders)

if __name__ == "__main__":
    main()
