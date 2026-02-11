import os
import json
import numpy as np
import pandas as pd
import torch as to
import wikipedia
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from .tokenizer import bpeTokenizer_forward
from transformers import pipeline, RobertaTokenizer


def text_curate(longstr: str):
    """ Curates texts and returns a boolean indicating if it can be useful

    Args:
        longstr (str): text to process

    Returns:
        [str, bool]: curated text and a denial/approval
    """
    accept = True
    newstr = ""
    cutstr = longstr.split(" ")
    for word in cutstr:
        if len(word) < 25:
            newstr += word +" "
    if len(newstr) < 8:
        accept = False
    return  newstr, accept


def translate(
    folder: str,
    outfolder: str,
    source: str = "en",
    target: str = "es",
    nsentences: int = 20,
    batch_size: int = 10,
):
    """Translate all .txt files in a selected folder and writes the
    translation into a desired folder.

    Args:
        folder (str): path of the input folder
        outfolder (str): path where the translated files will be saved
        source (str, optional): language of origin . Defaults to "auto".
        target (str, optional): target language. Defaults to "en".
        nsentences (int, optional): max number of sentences per file.
        batch_size (int, optional): batch size of translations
    """
    task = "translation_" + source + "_to_" + target
    model_name = "Helsinki-NLP/opus-mt-" + source + "-" + target
    pipe = pipeline(task, model=model_name, device="cuda",)

    os.makedirs(outfolder, exist_ok=True)
    datacl = translateloader(
        folder,
        outfolder,
        nsentences
    )
    datald = DataLoader(datacl, batch_size, num_workers=8, pin_memory=True)
    for _, data in enumerate(tqdm(datald)):
        in_text, out_files, _, run = data
        in_text = np.array(in_text).transpose()
        for i, r in enumerate(run):
            if r:
                try:
                    out_texts = pipe(list(in_text[i]))
                    ftext = "".join(
                        [
                            out_texts[j]["translation_text"] + ". "
                            for j, _ in enumerate(out_texts)
                            if in_text[i][j] != ""
                        ]
                    )[:-2]
                    with open(out_files[i], "w", encoding= "utf-8") as g:
                        if ftext != "":
                            g.write(ftext)
                except:
                    print("Ommiting this text: ", out_files[i])


def scrap_wiki(terms: str, output_folder: str, lang: str):
    """Given a JSON file with search terms, it saves in a folder all
    wiki articles in different txt files.

    Args:
        terms (str): path to the JSON, must have a list attribute calles 'terms'
        output_file (str): folder where the txt files will be saved
        lang (str): languages
    """
    try:
        wikipedia.set_lang(lang)
    except:
        print("Could not set language")
        return
    os.makedirs(output_folder, exist_ok=True)

    with open(terms) as f:
        terms = json.load(f)["terms"]
    for term in tqdm(terms):
        results = wikipedia.search(term, results=5)
        for r in results:
            try:
                page = wikipedia.page(r)
                text = page.content
                text = text.replace("=", "")
                title = page.title
                out_file = os.path.join(output_folder, title + ".txt")
                if os.path.exists(out_file) is False:
                    with open(out_file, "w", encoding= "utf-8") as f:
                        f.write(text)
            except:
                pass


def collapse_wikis(folder: str, output_file: str):
    """Collapses wiki in a single txt so tokenizers can use it

    Args:
        folder (str): folder with all the wikis
        output_file (str): where the output txt file will be stored
    """
    files = [os.path.join(folder, x) for x in os.listdir(folder)]
    text = ""
    for file in files:
        try:
            with open(file, "r", encoding= "utf-8") as f:
                texti = f.read()
                texti = texti.replace("\n", " ")
                texti = texti.replace("=", " ")
                text += texti + "\n"
        except:
            pass
    text = "".join([x + " " for x in text.split(" ")])
    with open(output_file, "w", encoding= "utf-8") as g:
        g.write(text)


def create_wiki_csv(folder: str, output_file: str):
    """Creates a csv listing all txt files from a folder

    Args:
        folder (str): path to folder with txt files
        output_file (str): path/filename.csv
    """
    files = [os.path.join(folder, x) for x in os.listdir(folder) if x.endswith(".txt")]
    filepd = pd.DataFrame(files, columns=["path"])
    filepd.to_csv(output_file, index=False)


def building_enron(enron_path: str):
    """creates a curated enron spam dataset

    Args:
        enron_path (str): pat to the enron folder 
    """
    folders = ["enron1", "enron2", "enron3", "enron4", "enron5", "enron6"]
    nfolders = ["enron7", "enron8", "enron9", "enron10", "enron11", "enron12"]
    for x in nfolders:
        os.makedirs(os.path.join(enron_path,x),exist_ok=True)
    sets_n = [os.path.join(enron_path,x) for x in nfolders]
    sets_e = [os.path.join(enron_path,x) for x in folders]
    for _ ,folder_pair in enumerate(zip(sets_e,sets_n)):
        folder, nfolder = folder_pair
        spam_e = os.path.join(folder,"spam")
        ham_e = os.path.join(folder,"ham")
        spam_n = os.path.join(nfolder,"spam")
        ham_n = os.path.join(nfolder,"ham")
        os.makedirs(spam_n,exist_ok=True)
        os.makedirs(ham_n,exist_ok=True)
        for sp in os.listdir(spam_e):
            full_sp = os.path.join(spam_e,sp)
            try:
                with open(full_sp,"r",encoding="ascii") as f:
                    body = f.read()
                    body, accept = text_curate(body)
                    if accept:
                        with open(os.path.join(spam_n,sp),"w",encoding="utf-8") as g:
                            g.write(body)
            except Exception as e:
                pass
                
        for sp in os.listdir(ham_e):
            full_sp = os.path.join(ham_e,sp)
            try:
                with open(full_sp,"r",encoding="utf-8") as f:
                    body = f.read()
                    body, accept = text_curate(body)
                    if accept:
                        with open(os.path.join(ham_n,sp),"w",encoding="utf-8") as g:
                            g.write(body)
            except Exception as e:
                pass


def building_telegram_folder(csv_path: str, output_dir: str):
    """Breaks down the dataset found at:
    https://www.kaggle.com/datasets/mexwell/telegram-spam-or-ham

    Args:
        csv_path (str): path to the the csv
        output_dir (str): folder where the txt files are stored
    """
    nspam = 0
    nham = 0
    for i in range(6):
        os.makedirs(
            os.path.join(output_dir, "telegram" + str(i + 1), "ham"), exist_ok=True
        )
        os.makedirs(
            os.path.join(output_dir, "telegram" + str(i + 1), "spam"), exist_ok=True
        )
    file = pd.read_csv(csv_path,encoding="utf-8")
    for i, r in enumerate(file.iterrows()):
        label = r[1]["text_type"]
        body: str = r[1]["text"]
        body, approve = text_curate(body)
        if approve:
            folder = int(i % 6) + 1
            if label == "ham":
                path_body = os.path.join(
                    output_dir, "telegram" + str(folder), "ham", str(nham) + ".txt"
                )
                nham += 1
            else:
                path_body = os.path.join(
                    output_dir, "telegram" + str(folder), "spam", str(nspam) + ".txt"
                )
                nspam += 1
            with open(path_body, "w",encoding = "utf-8") as f:
                try:
                    f.write(body)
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
    os.makedirs(os.path.join(output_dir, "utkml_train", "ham"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "utkml_train", "spam"), exist_ok=True)
    file_train = pd.read_csv(csv_path, encoding= "utf-8")
    for i, r in enumerate(file_train.iterrows()):
        label = r[1]["Type"]
        body: str = r[1]["Tweet"]
        body , approve = text_curate(body)
        if approve:
            if label == "Quality":
                path_body = os.path.join(
                    output_dir, "utkml_train", "ham", str(i) + ".txt"
                )
            else:
                path_body = os.path.join(
                    output_dir, "utkml_train", "spam", str(i) + ".txt"
                )
            with open(path_body, "w", encoding= "utf-8") as f:
                try:
                    f.write(body)
                except:
                    pass


def building_phising_folder(csv_path: str, output_dir: str):
    """Breaks down the dastaet found at:
    https://data.mendeley.com/datasets/f45bkkt8pr/1?utm_source=chatgpt.com

    Args:
        csv_path (str): path to the the csv
        output_dir (str): folder where the txt files are stored
    """
    nspam = 0
    nham = 0
    for i in range(3):
        os.makedirs(
            os.path.join(output_dir, "phishing" + str(i + 1), "ham"), exist_ok=True
        )
        os.makedirs(
            os.path.join(output_dir, "phishing" + str(i + 1), "spam"), exist_ok=True
        )
    file = pd.read_csv(csv_path, encoding="utf-8")
    for i, r in enumerate(file.iterrows()):
        label = r[1]["LABEL"]
        body: str = r[1]["TEXT"]
        body, approve = text_curate(body)
        if approve:
            folder = int(i % 3) + 1
            if label == "ham":
                path_body = os.path.join(
                    output_dir, "phishing" + str(folder), "ham", str(nham) + ".txt"
                )
                nham += 1
            else:
                path_body = os.path.join(
                    output_dir, "phishing" + str(folder), "spam", str(nspam) + ".txt"
                )
                nspam += 1
            with open(path_body, "w", encoding= "utf-8") as f:
                try:
                    f.write(body)
                except:
                    pass


def building_spamhunter_folder(folders: list, output_dir: str, nfolders=6):
    """Breaking down the twitter spam email dataset preprocessed from:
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
        os.makedirs(
            os.path.join(output_dir, "hunter" + str(i + 1), "spam"), exist_ok=True
        )
    for pathi in folders:
        files = [
            os.path.join(pathi, x) for x in os.listdir(pathi) if x.endswith(".txt")
        ]
        for file in files:
            with open(file, "r", encoding= "utf-8") as f:
                text = f.read()
                otro = text.split("\n")
            for i, otroi  in enumerate(otro):
                body, approve = text_curate(otroi)
                if approve:
                    folder = int(1 + (i % nfolders))
                    path_body = os.path.join(
                        output_dir, "hunter" + str(folder), "spam", str(nspam) + ".txt"
                    )
                    with open(path_body, "w", encoding= "utf-8") as g:
                        try:
                            g.write(body)
                        except:
                            pass
                        nspam += 1


def building_lingspam_folder(csv_path: str, output_dir: str):
    """Breaking down the lingspam email dataset preprocessed from Kaggle:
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
        os.makedirs(os.path.join(output_dir, "ling" + str(i + 1), "ham"), exist_ok=True)
        os.makedirs(
            os.path.join(output_dir, "ling" + str(i + 1), "spam"), exist_ok=True
        )
    file = pd.read_csv(csv_path, encoding="utf-8")
    for i, r in enumerate(file.iterrows()):
        label = r[1]["Label"]
        body: str = r[1]["Body"]
        body, approve = text_curate(body)
        if approve:
            if label == 0:
                folder = int(i % 3)
                path_body = os.path.join(
                    output_dir, "ling" + str(folder + 1), "ham", str(nham) + ".txt"
                )
                nham += 1
            else:
                folder = int(i % 3)
                path_body = os.path.join(
                    output_dir, "ling" + str(folder + 1), "spam", str(nspam) + ".txt"
                )
                nspam += 1
            with open(path_body, "w", encoding= "utf-8") as f:
                try:
                    f.write(body)
                except:
                    pass


def building_apache_folder(csv_path: str, output_dir: str):
    """Breaking down the asssasin email dataset preprocessed from Kaggle:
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
        os.makedirs(
            os.path.join(output_dir, "assin" + str(i + 1), "ham"), exist_ok=True
        )
        os.makedirs(
            os.path.join(output_dir, "assin" + str(i + 1), "spam"), exist_ok=True
        )
    file = pd.read_csv(csv_path, encoding="utf-8")
    for i, r in enumerate(file.iterrows()):
        label = r[1]["Label"]
        body: str = str(r[1]["Body"])
        body , approve = text_curate(body)
        if approve:
            if label == 0:
                folder = int(i % 3)
                path_body = os.path.join(
                    output_dir, "assin" + str(folder + 1), "ham", str(nham) + ".txt"
                )
                nham += 1
            else:
                folder = int(i % 3)
                path_body = os.path.join(
                    output_dir, "assin" + str(folder + 1), "spam", str(nspam) + ".txt"
                )
                nspam += 1
            with open(path_body, "w", encoding= "utf-8") as f:
                try:
                    f.write(body)
                except:
                    pass


def building_sed_folder(csv_path: str, output_dir: str):
    """Breaking down the Spam email dataset from Kaggle:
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
        os.makedirs(os.path.join(output_dir, "sed" + str(i + 1), "ham"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "sed" + str(i + 1), "spam"), exist_ok=True)
    file = pd.read_csv(csv_path, encoding="utf-8")
    for i, r in enumerate(file.iterrows()):
        label = r[1]["spam"]
        body: str = r[1]["text"]
        body , approve = text_curate(body)
        if approve:
            if label == 0:
                folder = int(i % 3)
                path_body = os.path.join(
                    output_dir, "sed" + str(folder + 1), "ham", str(nham) + ".txt"
                )
                nham += 1
            else:
                folder = int(i % 3)
                path_body = os.path.join(
                    output_dir, "sed" + str(folder + 1), "spam", str(nspam) + ".txt"
                )
                nspam += 1
            with open(path_body, "w", encoding= "utf-8") as f:
                try:
                    f.write(body)
                except:
                    pass


def building_trec_folders(csv_path: str, output_dir: str):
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
        os.makedirs(os.path.join(output_dir, str(i), "ham"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, str(i), "spam"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, str(i), "spam"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, str(i), "ham"), exist_ok=True)
    file = pd.read_csv(csv_path, encoding="utf-8")
    for i, r in enumerate(file.iterrows()):
        label = r[1]["label"]
        subject: str = r[1]["subject"]
        body: str = str(r[1]["message"])
        fbody = str(subject) + ". " + str(body)
        fbody, approve = text_curate(fbody)
        if approve:
            if label == 0:
                folder = int(i % 5)
                path_body = os.path.join(
                    output_dir, str(folder), "ham", str(nham) + ".txt"
                )
                with open(path_body, "w", encoding= "utf-8") as f:
                    try:
                        f.write(fbody)
                    except:
                        pass
                        pass
                nham += 1
            else:
                folder = int(i % 5)
                path_body = os.path.join(
                    output_dir,str(folder), "spam", str(nspam) + ".txt"
                )
                with open(path_body, "w", encoding= "utf-8") as f:
                    try:
                        f.write(fbody)
                    except:
                        pass
                nspam += 1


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
        os.makedirs(os.path.join(output_dir, "sms" + str(i + 1), "ham"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "sms" + str(i + 1), "spam"), exist_ok=True)
    file = pd.read_csv(csv_path, encoding="utf-8")
    for i, r in enumerate(file.iterrows()):
        label = r[1]["v1"]
        body: str = r[1]["v2"]
        body, approve = text_curate(body)
        if approve:
            if label == "ham":
                folder = int(i % 3)
                path_body = os.path.join(
                    output_dir, "sms" + str(folder + 1), "ham", str(nham) + ".txt"
                )
                nham += 1
            else:
                folder = int(i % 3)
                path_body = os.path.join(
                    output_dir, "sms" + str(folder + 1), "spam", str(nspam) + ".txt"
                )
                nspam += 1
            with open(path_body, "w", encoding= "utf-8") as f:
                try:
                    f.write(body)
                except:
                    pass


def build_spanish_folder(csv_path: str, output_dir: str):
    """Breaking down the sms spam dataset. The dataset is:
    https://www.kaggle.com/datasets/alexandercarreo/es-spamham-dataset-para-deteccin-de-spam/data

    Args:
        csv_path (str): path to the csv
        output_dir (str): folder where the folder-tree will be branched
    """
    nspam = 0
    nham = 0

    for i in range(3):
        os.makedirs(os.path.join(output_dir, "es" + str(i + 1), "ham"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "es" + str(i + 1), "spam"), exist_ok=True)
    file = pd.read_csv(csv_path, encoding="utf-8")
    for i, r in enumerate(file.iterrows()):
        label = r[1]["tipo"]
        body: str = r[1]["texto"]
        body, approve = text_curate(body)
        if approve:
            if label == "ham":
                folder = int(i % 3)
                path_body = os.path.join(
                    output_dir, "es" + str(folder + 1), "ham", str(nham) + ".txt"
                )
                nham += 1
            else:
                folder = int(i % 3)
                path_body = os.path.join(
                    output_dir, "es" + str(folder + 1), "spam", str(nspam) + ".txt"
                )
                nspam += 1
            with open(path_body, "w", encoding= "utf-8") as f:
                try:
                    f.write(body)
                except:
                    pass


def building_csv(folders_paths: list, output_dir: str) -> list:
    """Creates a csv where each instance is a 2-tuple [mail_path,label]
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
            paths = [[os.path.join(folder[0], file), folder[1]] for file in files]
            output += paths
        except:
            pass
    pd.DataFrame(output, columns=["path", "label"]).sample(frac=1).to_csv(
        output_dir, index=False
    )


class tokenDataset(Dataset):
    def __init__(
        self,
        filescsv: str,
        bow: dict,
        mergerules: list,
        max_tokens: int = 400,
        masking: bool = False,
        transform=None,
        tokenized: bool = False,
    ):
        self.img_csv = pd.read_csv(filescsv, encoding="utf-8")
        self.transform = transform
        self.max_len = max_tokens
        self.masking = masking
        self.dictionary = bow
        self.bowsize = len(bow)
        self.rules = mergerules
        self.tokenized = tokenized

    def __len__(self):
        return len(self.img_csv)

    def __getitem__(self, index):
        path = self.img_csv.iloc[index]["path"]
        label = self.img_csv.iloc[index]["label"]
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        if self.tokenized is False:
            tokens = to.Tensor(
                bpeTokenizer_forward(text, self.max_len, self.dictionary, self.rules)
            )
        else:
            splitext = text.split(" ")[:-1]
            pretoken = (splitext)[: self.max_len]
            tokens = to.Tensor(np.array(pretoken).astype(int))
        attention_mask = to.Tensor(
            [-1e10 if x == self.dictionary["<pad>"] else 0 for x in tokens]
        )
        mask_tokens = to.clone(tokens).long()
        if self.masking is True:
            uniform = to.rand(len(mask_tokens))
            selected1 = (uniform < 0.12).long()
            selected2 = (uniform > 0.985).long()
            args1 = to.argwhere(selected1 == 1)
            args2 = to.argwhere(selected2 == 1)
            mask_tokens[args1] = int(self.dictionary["<mask>"])
            mask_tokens[args2] = (
                to.randint(self.bowsize, (len(args2),))[:, None]
            ).long()
        attention_mask_mask = to.Tensor(
            [
                -1e6
                if (x == self.dictionary["<pad>"] or x == self.dictionary["<mask>"])
                else 0
                for x in mask_tokens
            ]
        )
        nlabel = 0
        if label == "ham":
            nlabel = to.Tensor([1, 0])
        elif label == "spam":
            nlabel = to.Tensor([0, 1])
        return (
            tokens.long(),
            attention_mask,
            nlabel,
            mask_tokens.long(),
            attention_mask_mask,
        )


class hugFaceDataset(Dataset):
    def __init__(
        self,
        filecsv,
        max_length=128,
        vocab: str = "",
        merges: str = "",
        masking: bool = False,
        pretrained: bool = False,
    ):
        self.text_csv = pd.read_csv(filecsv, encoding="utf-8")
        if pretrained:
            self.tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
        else:
            self.tokenizer = RobertaTokenizer(vocab, merges)
        self.max_length = max_length
        self.masking = masking
        with open(vocab, "r", encoding= "utf-8") as openfile:
            self.dictionary = json.load(openfile)
        self.bowsize = len(self.dictionary)

    def __len__(self):
        return len(self.text_csv)

    def __getitem__(self, idx):
        path = self.text_csv.iloc[idx]["path"]
        tlabel = self.text_csv.iloc[idx]["label"]
        text = ""
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        mask_tokens = to.clone(encoding["input_ids"].squeeze(0)).long()
        if self.masking is True:
            uniform = to.rand(len(mask_tokens))
            selected1 = (uniform < 0.12).long()
            selected2 = (uniform > 0.985).long()
            args1 = to.argwhere(selected1 == 1)
            args2 = to.argwhere(selected2 == 1)
            mask_tokens[args1] = int(self.dictionary["<mask>"])
            mask_tokens[args2] = (
                to.randint(self.bowsize, (len(args2),))[:, None]
            ).long()
        attention_mask_mask = to.Tensor(
            [
                -1e6
                if (x == self.dictionary["<pad>"] or x == self.dictionary["<mask>"])
                else 0
                for x in mask_tokens
            ]
        )
        label = [0.0, 1.0] if tlabel == "spam" else [1.0, 0.0]
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": to.tensor(label),
            "mask_tokens": mask_tokens.long(),
            "attention_mask_mask": attention_mask_mask,
        }


class tokenDatasetX(Dataset):
    def __init__(
        self,
        input_folder: str,
        output_folder: str,
        bow: dict,
        mergerules: list,
        out_tokens=400,
    ):
        self.inputfolder = input_folder
        self.outputfolder = output_folder
        os.makedirs(output_folder, exist_ok=True)
        self.input_paths = [
            os.path.join(input_folder, x)
            for x in os.listdir(input_folder)
            if x.endswith(".txt")
        ]
        self.input_paths.sort()
        self.output_paths = [
            os.path.join(output_folder, x)
            for x in os.listdir(input_folder)
            if x.endswith(".txt")
        ]
        self.output_paths.sort()
        self.size = out_tokens
        self.bow = bow
        self.rules = mergerules

    def __len__(self):
        return len(self.input_paths)

    def __getitem__(self, index):
        with open(self.input_paths[index], "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        if os.path.exists(self.output_paths[index]) is False:
            tokens = bpeTokenizer_forward(text[:2500], self.size, self.bow, self.rules)
            with open(self.output_paths[index], "w", encoding= "utf-8") as g:
                for j in range(self.size):
                    g.write(str(tokens[j]) + " ")
            return tokens
        else:
            return to.ones([self.size])


class translateloader(Dataset):
    def __init__(self, folder_in, folder_out, sent_len):
        super().__init__()
        self.in_files = [
            os.path.join(folder_in, file)
            for file in os.listdir(folder_in)
            if file.endswith(".txt")
        ]
        self.in_files.sort()
        self.full_text = []
        print("Loading dataset")
        for index, _ in enumerate(self.in_files):
            with open(self.in_files[index], "r", encoding="utf-8") as f:
                try:
                    self.full_text.append(f.read())
                except:
                    self.full_text.append("")
        self.out_files = [
            os.path.join(folder_out, file)
            for file in os.listdir(folder_in)
            if file.endswith(".txt")
        ]
        self.out_files.sort()
        self.slen = sent_len

    def __len__(self):
        return len(self.in_files)

    def __getitem__(self, index):
        if not os.path.exists(self.out_files[index]):
            texto = self.full_text[index]
            try:
                texto = texto.replace("\n", " ")
                if texto[0] == " ":
                    texto = texto[1:]
                textblock = texto.split(".")
                if textblock[-1] == "":
                    textblock = textblock[:-1]
                ftext = []
                for i, _ in enumerate(textblock):
                    ftext += textblock[i].split(",")
                for i, _ in enumerate(ftext):
                    ftext[i] = (ftext[i])[:512]
                if len(ftext) < self.slen:
                    remain = self.slen - len(ftext)
                    ftext += [""] * remain
                return (
                    ftext[: self.slen],
                    self.out_files[index],
                    self.in_files[index],
                    True,
                )
            except:
                return (
                    [""] * self.slen,
                    self.out_files[index],
                    self.in_files[index],
                    False,
                )
        else:
            return [""] * self.slen, self.out_files[index], self.in_files[index], False
