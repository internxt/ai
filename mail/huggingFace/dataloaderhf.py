import torch as to
import pandas as pd
import os
from tqdm import tqdm
import numpy as np
from deep_translator import GoogleTranslator
from torch.utils.data import Dataset

def translate(folder: str,outfolder: str,source: str="auto",target:str = "en"):
    """ Translate all .txt files in a selected folder and writes the translation
    into a desired folder. 

    Args:
        folder (str): path of the input folder
        outfolder (str): path where the translated files will be saved
        source (str, optional): language of origin . Defaults to "auto".
        target (str, optional): target language. Defaults to "en".
    """
    os.makedirs(outfolder,exist_ok=True)
    in_files = [os.path.join(folder,file) for file in os.listdir(folder) if file.endswith(".txt")]
    in_files.sort()
    out_files =[os.path.join(outfolder,file) for file in os.listdir(folder) if file.endswith(".txt")]
    out_files.sort()
    for i, path in enumerate(tqdm(in_files)):
        with open(path,"r",encoding="utf-8") as f:
            texto = f.read()
            texto = texto.replace("\n"," ")
            text = " ".join(texto.split())
        translated = GoogleTranslator(source=source, target=target).translate(text[:4999])
        with open(out_files[i],"w") as g:
            g.write(translated)

def building_telegram_folder(csv_path: str, output_dir:str):
    """ Breaks down the dataset found at:
    https://www.kaggle.com/datasets/mexwell/telegram-spam-or-ham

    Args:
        csv_path (str): path to the the csv 
        output_dir (str): folder where the txt files are stored
    """
    nspam = 0
    nham = 0
    for i in range(6):
        os.makedirs(os.path.join(output_dir,"telegram"+str(i+1),"ham"),exist_ok=True)
        os.makedirs(os.path.join(output_dir,"telegram"+str(i+1),"spam"),exist_ok=True)
    file = pd.read_csv(csv_path)
    for i, r in enumerate(file.iterrows()):
        label = r[1]["text_type"]
        body : str = r[1]["text"]
        body = " ".join(body.split())
        if len(body)>10:
            folder = int(i%6)+1
            if label == "ham":
                path_body = os.path.join(output_dir,"telegram"+str(folder),"ham", str(nham)+".txt")
                nham +=1
            else:
                path_body =os.path.join(output_dir,"telegram"+str(folder),"spam", str(nspam)+".txt")
                nspam +=1
            with open(path_body,"w") as f:
                try:
                    f.write("Subject: "+body)
                except:
                    pass

def building_UtkMl_folder(csv_path: str, output_dir: str):
    """
    Breaks down the csv from the twitter spam competition.
    https://www.kaggle.com/c/twitter-spam/data

    Args:
        csv_path (str): csv where the training csv is 
        csv_path_test (str): csv where the testing csv is
        output_dir (str): Folder where the txt files are going to be stored
    """
    os.makedirs(os.path.join(output_dir,"utkml_train","ham"),exist_ok=True)
    os.makedirs(os.path.join(output_dir,"utkml_train","spam"),exist_ok=True)
    file_train = pd.read_csv(csv_path)
    for i, r in enumerate(file_train.iterrows()):
        label = r[1]["Type"]
        body : str = r[1]["Tweet"]
        body = " ".join(body.split())
        if len(body)>10:
            if label == "Quality":
                path_body = os.path.join(output_dir,"utkml_train","ham", str(i)+".txt")
            else:
                path_body = os.path.join(output_dir,"utkml_train","spam", str(i)+".txt")
            with open(path_body,"w") as f:
                try:
                    f.write("Subject:"+ body)
                except:
                    pass

def building_phising_folder(csv_path: str, output_dir:str):
    """ Breaks down the dastaet found at:
    https://data.mendeley.com/datasets/f45bkkt8pr/1?utm_source=chatgpt.com

    Args:
        csv_path (str): path to the the csv 
        output_dir (str): folder where the txt files are stored
    """
    nspam = 0
    nham = 0
    for i in range(3):
        os.makedirs(os.path.join(output_dir,"phishing"+str(i+1),"ham"),exist_ok=True)
        os.makedirs(os.path.join(output_dir,"phishing"+str(i+1),"spam"),exist_ok=True)
    file = pd.read_csv(csv_path)
    for i, r in enumerate(file.iterrows()):
        label = r[1]["LABEL"]
        body : str = r[1]["TEXT"]
        body = " ".join(body.split())
        if len(body)>10:
            folder = int(i%3)+1
            if label == "ham":
                path_body = os.path.join(output_dir,"phishing"+str(folder),"ham", str(nham)+".txt")
                nham +=1
            else:
                path_body =os.path.join(output_dir,"phishing"+str(folder),"spam", str(nspam)+".txt")
                nspam +=1
            with open(path_body,"w") as f:
                try:
                    f.write("Subject: "+body)
                except:
                    pass

def building_spamhunter_folder(folders: list, output_dir:str,nfolders=6):
    """ Breaking down the twitter spam email dataset preprocessed from:
    https://sites.google.com/view/twitterspamsms

    This function creates 6 folders where the ham and the spam are stored in txt files
    this function may take its time since it requires to translate all the messages

    Args:
        folders (list): list of paths where the .txt files are stored
        output_dir (str): folder where the folder-tree will be branched
        nfolders (int, optional): _description_. Defaults to 6.
    """
    nspam = 0
    for i in range(nfolders):
        os.makedirs(os.path.join(output_dir,"hunter"+str(i+1),"spam"),exist_ok=True)
    for pathi in folders:
        files = [os.path.join(pathi,x) for x in os.listdir(pathi) if x.endswith(".txt")]
        for file in files:
            with open(file,"r") as f:
                text = f.read()  
                otro =text.split("\n")
            for i in range(len(otro)):
                translated = GoogleTranslator(source='auto', target='en').translate(otro[i])
                folder = int(1+(i%nfolders))
                path_body = os.path.join(output_dir,"hunter"+str(folder),"spam",str(nspam)+".txt")
                with open(path_body,"w") as g:
                    try:
                        g.write("Subject: "+translated)
                    except:
                        pass 
                    nspam +=1

def building_lingspam_folder(csv_path: str, output_dir: str):
    """ Breaking down the lingspam email dataset preprocessed from Kaggle:
    https://www.kaggle.com/datasets/nitishabharathi/email-spam-dataset?select=completeSpamAssassin.csv

    This function creates 3 folders: ling1, ling2, ling3
    Each folder contains two folders: spam, ham

    Args:
        csv_path (str): path to the csv 
        output_dir (str): folder where the folder-tree will be branched
    """
    nspam = 0
    nham = 0
    for i in range(3):
        os.makedirs(os.path.join(output_dir,"ling"+str(i+1),"ham"),exist_ok=True)
        os.makedirs(os.path.join(output_dir,"ling"+str(i+1),"spam"),exist_ok=True)
    file = pd.read_csv(csv_path)
    for i, r in enumerate(file.iterrows()):
        label = r[1]["Label"]
        body : str = r[1]["Body"]
        body = " ".join(body.split())
        if len(body) >10:
            if label ==0:
                folder = int(i%3)
                path_body = os.path.join(output_dir,"ling"+str(folder+1),"ham", str(nham)+".txt")
                nham +=1
            else:
                folder = int(i%3)
                path_body =os.path.join(output_dir,"ling"+str(folder+1),"spam", str(nspam)+".txt")
                nspam +=1
            with open(path_body,"w") as f:
                try:
                    f.write(body)
                except:
                    pass

def building_apache_folder(csv_path: str, output_dir: str):
    """ Breaking down the asssasin email dataset preprocessed from Kaggle:
    https://www.kaggle.com/datasets/nitishabharathi/email-spam-dataset?select=completeSpamAssassin.csv

    This function creates 3 folders: assin1, assin2, assin3
    Each folder contains two folders: spam, ham

    Args:
        csv_path (str): path to the csv 
        output_dir (str): folder where the folder-tree will be branched
    """
    nspam = 0
    nham = 0
    for i in range(3):
        os.makedirs(os.path.join(output_dir,"assin"+str(i+1),"ham"),exist_ok=True)
        os.makedirs(os.path.join(output_dir,"assin"+str(i+1),"spam"),exist_ok=True)
    file = pd.read_csv(csv_path)
    for i, r in enumerate(file.iterrows()):
        label = r[1]["Label"]
        body : str = str(r[1]["Body"])
        body = " ".join(body.split())
        if len(body)>10:
            if label ==0:
                folder = int(i%3)
                path_body = os.path.join(output_dir,"assin"+str(folder+1),"ham", str(nham)+".txt")
                nham +=1
            else:
                folder = int(i%3)
                path_body =os.path.join(output_dir,"assin"+str(folder+1),"spam", str(nspam)+".txt")
                nspam +=1
            with open(path_body,"w") as f:
                try:
                    f.write("Subject: "+body)
                except:
                    pass

def building_sed_folder(csv_path: str, output_dir:str):
    """ Breaking down the Spam email dataset from Kaggle:
    https://www.kaggle.com/datasets/jackksoncsie/spam-email-dataset

    This function creates 3 folders: sed1, sed2, sed3
    Each folder contains two folders: spam, ham

    Args:
        csv_path (str): path to the csv 
        output_dir (str): folder where the folder-tree will be branched
    """
    nspam = 0
    nham = 0
    for i in range(3):
        os.makedirs(os.path.join(output_dir,"sed"+str(i+1),"ham"),exist_ok=True)
        os.makedirs(os.path.join(output_dir,"sed"+str(i+1),"spam"),exist_ok=True)
    file = pd.read_csv(csv_path)
    for i, r in enumerate(file.iterrows()):
        label = r[1]["spam"]
        body : str = r[1]["text"]
        body = " ".join(body.split())
        if len(body)>10:
            if label ==0:
                folder = int(i%3)
                path_body = os.path.join(output_dir,"sed"+str(folder+1),"ham", str(nham)+".txt")
                nham +=1
            else:
                folder = int(i%3)
                path_body =os.path.join(output_dir,"sed"+str(folder+1),"spam", str(nspam)+".txt")
                nspam +=1
            with open(path_body,"w") as f:
                try:
                    f.write(body)
                except:
                    pass

def buildin_trec_folders(csv_path: str, output_dir: str):
    """Breaking down the TREC2007 dataset. In this case it is assumed that
    the pre-processed version of the dataset is used:
    https://www.kaggle.com/datasets/imdeepmind/preprocessed-trec-2007-public-corpus-dataset/data

    This function creates two folders: body, from
    each folder has two folders: spam, ham
    each folder will have txt files 

    Args:
        csv_path (str): path to the csv 
        output_dir (str): folder where the folder-tree will be branched
    """
    nspam = 0
    nham = 0
    for i in range(5):
        os.makedirs(os.path.join(output_dir,"body",str(i),"ham"),exist_ok=True)
        os.makedirs(os.path.join(output_dir,"body",str(i),"spam"),exist_ok=True)
        os.makedirs(os.path.join(output_dir,"from",str(i),"spam"),exist_ok=True)
        os.makedirs(os.path.join(output_dir,"from",str(i),"ham"),exist_ok=True)
    file = pd.read_csv(csv_path)
    for i, r in enumerate(file.iterrows()):
        label = r[1]["label"]
        subject :str = r[1]["subject"]
        fromm = r[1]["email_from"]
        body : str = str(r[1]["message"])
        body = " ".join(body.split())
        if label ==0:
            folder = int(i%5)
            path_body = os.path.join(output_dir,"body",str(folder),"ham", str(nham)+".txt")
            path_from = os.path.join(output_dir,"from",str(folder),"ham", str(nham)+".txt")
            with open(path_body,"w") as f:
                try:
                    f.write("Subject: "+subject+"\n ")
                    f.write(str(body))
                except:
                    pass
            with open(path_from,"w") as f:
                try:
                    f.write(fromm)
                except:
                    pass
            nham +=1
        else:
            folder = int(i%5)
            path_body = os.path.join(output_dir,"body",str(folder),"spam", str(nspam)+".txt")
            path_from = os.path.join(output_dir,"from",str(folder),"spam", str(nspam)+".txt")
            with open(path_body,"w") as f:
                try:
                    body = body.lower()
                    index = body.find("7bit")
                    if index != -1:
                        body = body[index+5:]
                    f.write("Subject: "+str(subject)+"\n ")
                    f.write(str(body))
                except:
                    pass
            with open(path_from,"w") as f:
                try:
                    f.write(fromm)
                except:
                    pass
            nspam +=1

def build_sms_folder(csv_path: str, output_dir: str):
    """Breaking down the sms spam dataset. The dataset is:
    https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
    
    Args:
        csv_path (str): path to the csv 
        output_dir (str): folder where the folder-tree will be branched
    """
    nspam = 0
    nham = 0

    for i in range(3):
        os.makedirs(os.path.join(output_dir,"sms"+str(i+1),"ham"),exist_ok=True)
        os.makedirs(os.path.join(output_dir,"sms"+str(i+1),"spam"),exist_ok=True)
    file = pd.read_csv(csv_path)
    for i, r in enumerate(file.iterrows()):
        label = r[1]["v1"]
        body : str = r[1]["v2"]
        body = " ".join(body.split())
        if len(body)>10:
            if label =="ham":
                folder = int(i%3)
                path_body = os.path.join(output_dir,"sms"+str(folder+1),"ham", str(nham)+".txt")
                nham +=1
            else:
                folder = int(i%3)
                path_body =os.path.join(output_dir,"sms"+str(folder+1),"spam", str(nspam)+".txt")
                nspam +=1
            with open(path_body,"w") as f:
                try:
                    f.write(body)
                except:
                    pass

def building_csv(folders_paths: list,output_dir: str)-> list:
    """ Creates a csv where each instance is a 2-tuple [mail_path,label]
    We recommended to download the enron dataset as initial dataset: 
    https://www2.aueb.gr/users/ion/data/enron-spam/ 

    Args:
        folders_paths (list): 2-tuple list [folder_with_mails,label]
        output_dir (str): folder where the training csv is going to be placed

    Returns:
        list: 2-tuple list [mail_path,label]
    """
    output = []
    for _, folder in enumerate(folders_paths):
        try:
            files = os.listdir(folder[0])
            paths = [[os.path.join(folder[0],file),folder[1]] for file in files]
            output += paths
        except:
            pass
    pd.DataFrame(output,columns=["path","label"]).sample(frac=1).to_csv(output_dir,index=False)
class SpamDataset(Dataset):
    def __init__(self, filecsv, tokenizer, max_length=128):
        self.text_csv = pd.read_csv(filecsv)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.text_csv)

    def __getitem__(self, idx):
        path = self.text_csv.iloc[idx]["path"]
        tlabel = self.text_csv.iloc[idx]["label"] 
        text = ""
        with open(path,"r", encoding='utf-8',
                 errors='ignore') as f:
            text = f.read()
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        label = [0.0, 1.0] if tlabel=="spam" else [1.0, 0.0]
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": to.tensor(label)
        }
