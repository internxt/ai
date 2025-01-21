import torch as to
import os
import torch.nn.functional as F
from transformers import RobertaTokenizer
from modelhf import RobertaForSpamClassification
from dataloaderhf import SpamDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from utilshf import batch_scores

def fineTuneSpam(trainpath: str,valpath: str,
                max_size: int=128, number_layers:int=12,
                batch_size: int=10,epochs: int=5,
                lr: float=1e-5, name:str = "",checkpoint: str= ""):
    """Fine tunes the huggingface RoBERTa

    Args:
        trainpath (str): path to training csv
        valpath (str): path to validation csv
        max_size (int, optional): max size of tokens. Defaults to 128.
        batch_size (int, optional): batch size. Defaults to 10.
        epochs (int, optional): epochs to train. Defaults to 5.
        lr (float, optional): learning rate. Defaults to 1e-5.
        name (str, optional): name of model. Defaults to "".
        checkpoint (str, optional): checkpoint. Defaults to "".
    """
    DEVICE   = to.device("cuda" if to.cuda.is_available() else "cpu")
    name += "_"+str(number_layers)+"_"+str(max_size)
    model = RobertaForSpamClassification(max_size,number_layers).to(DEVICE)
    if len(checkpoint)>0:
        try:
            model.load_state_dict(to.load(checkpoint))
            print("CHECKPOINT loaded correctly")
        except:
            print("Error loading CHECKPOINT")
    optimizer = to.optim.Adam(model.parameters(), lr=lr)
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    train_dataset = SpamDataset(trainpath, tokenizer,max_length=max_size)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,num_workers=4)
    val_dataset = SpamDataset(valpath, tokenizer,max_length=max_size)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True,num_workers=4)

    os.makedirs("data/pt_models",exist_ok=True)
    for epoch in range(epochs):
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
        current_bloss = -1
        total_loss = 0
        validation_loss = 0
        nloader= len(train_loader)
        for batch in tqdm(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            logits = model(input_ids, attention_mask)
            loss = F.cross_entropy(logits, labels,label_smoothing=0.1)
            [acc,rec,pre,fsc] = batch_scores(labels,logits)
            accuracy1  += acc/nloader; accuracy2 += acc**2/nloader; recall1 += rec/nloader
            recall2 += rec**2/nloader; precision1 += pre/nloader; precision2 += pre**2/nloader
            fscore1 += fsc/nloader; fscore2 += fsc**2/nloader; total_loss += loss/nloader
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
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
            nvloader = len(val_loader)
            for batch in tqdm(val_loader):
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["label"].to(DEVICE)
                logits = model(input_ids, attention_mask)
                loss = F.cross_entropy(logits, labels)
                [acc,rec,pre,fsc] = batch_scores(logits,labels)
                vaccuracy1  += acc/nvloader; vaccuracy2 += acc**2/nvloader; vrecall1 += rec/nvloader
                vrecall2 += rec**2/nvloader; vprecision1 += pre/nvloader; vprecision2 += pre**2/nvloader
                vfscore1 += fsc/nvloader; vfscore2 += fsc**2/nvloader; total_vloss += loss/nvloader
                validation_loss += loss.item()
        if current_bloss <validation_loss:
            to.save(model.state_dict(), "data/pt_models/{}.pt".format(name))
            current_bloss = validation_loss
            print("Epoch: {}, train_loss: {},  val_loss: {}, train_accuracy : {} ± {}, val_accuracy : {} ± {} ".format(
                epoch, 
                round(total_loss.item(),5),
                round(total_vloss.item(),5),
                round(accuracy1.item(),5),
                round((1.96*(accuracy2-accuracy1**2)**0.5).item(),5),
                round(vaccuracy1.item(),5),
                round((1.96*(vaccuracy2-vaccuracy1**2)**0.5).item(),5),))

def testModel(testpath: str,max_size: int=128, number_layers:int =12,
              batch_size: int=10,checkpoint: str= ""):
    """ Test the fine tuned model

    Args:
        testpath (str): path to testing csv
        max_size (int, optional): max size of tokens. Defaults to 128.
        batch_size (int, optional): batch size. Defaults to 10.
        checkpoint (str, optional): path to checkpoint. Defaults to "".
    """
    DEVICE   = to.device("cuda" if to.cuda.is_available() else "cpu")
    model = RobertaForSpamClassification(max_size,number_layers).to(DEVICE)
    if len(checkpoint)>0:
        try:
            model.load_state_dict(to.load(checkpoint,weights_only=True))
            print("CHECKPOINT loaded correctly")
        except Exception as e:
            print("Error loading CHECKPOINT: "+ str(e))
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    test_dataset = SpamDataset(testpath, tokenizer,max_length=max_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True,num_workers=4)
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
        nvloader = len(test_loader)
        for batch in tqdm(test_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
            logits = model(input_ids, attention_mask)
            loss = F.cross_entropy(logits, labels)
            [acc,rec,pre,fsc] = batch_scores(logits,labels)
            vaccuracy1  += acc/nvloader; vaccuracy2 += acc**2/nvloader; vrecall1 += rec/nvloader
            vrecall2 += rec**2/nvloader; vprecision1 += pre/nvloader; vprecision2 += pre**2/nvloader
            vfscore1 += fsc/nvloader; vfscore2 += fsc**2/nvloader; total_vloss += loss/nvloader
        vacc_std  =(vaccuracy2-vaccuracy1**2)**0.5
        vrec_std  =(vrecall2-vrecall1**2)**0.5
        vprec_std =(vprecision2-vprecision1**2)**0.5
        vf_std    =(vfscore2-vfscore1**2)**0.5
        print("Test_loss: {},  test_acc: {} ± {}, test_recall : {} ± {}, test_prec : {} ± {} , test_f : {} ± {}  ".format(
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
