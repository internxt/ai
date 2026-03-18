import json
import random
import os
from .dataset import *
from tqdm import tqdm
import torch as to
import pandas as pd
from .tokenizer import bpeTokenizer_train
from .utils import translate

from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LinearLR


def folders_translate(root: str, outroot: str, batchsize: int):
    """Translate folder with subfolders with ham/spam folders into outroot

    Args:
        root (str): path to the input folder
        outroot (str): path where translated folder will be saved
        batchsize (int): batchsize for translator
    """
    folders = [
        os.path.join(root, x)
        for x in os.listdir(root)
        if os.path.isdir(os.path.join(root, x))
    ]
    folders_es = [
        os.path.join(outroot, x)
        for x in os.listdir(root)
        if os.path.isdir(os.path.join(root, x))
    ]
    folders.sort()
    folders_es.sort()
    for i, folder in enumerate(folders):
        os.makedirs(folders_es[i], exist_ok=True)
        subfolders_es = [
            os.path.join(folders_es[i], x)
            for x in os.listdir(folder)
            if os.path.isdir(os.path.join(folder, x))
        ]
        subfolders = [
            os.path.join(folder, x)
            for x in os.listdir(folder)
            if os.path.isdir(os.path.join(folder, x))
        ]
        subfolders.sort()
        subfolders_es.sort()
        for j, cases in enumerate(subfolders):
            os.makedirs(subfolders_es[j], exist_ok=True)
            casespam = os.path.join(cases, "spam")
            casespam_es = os.path.join(subfolders_es[j], "spam")
            print(casespam)
            print(casespam_es)
            print("*" * 20)
            if os.path.exists(casespam):
                translate(casespam, casespam_es, "en", "es", 13, batchsize)
            casesham = os.path.join(cases, "ham")
            casesham_es = os.path.join(subfolders_es[j], "ham")
            print(casesham)
            print(casesham_es)
            print("*" * 20)
            if os.path.exists(casesham):
                translate(casesham, casesham_es, "en", "es", 20, batchsize)


def cosine_schedule(
    optimizer: to.optim.Optimizer, num_warmup_steps: int, num_training_steps: int
) -> SequentialLR:
    """Cosine scheduler with linear warmup for optimizer

    Args:
        optimizer (to.optim.Optimizer): Pytorch optimizer
        num_warmup_steps (int): warmup steps
        num_training_steps (int): number maximum of training steps

    Returns:
        SequentialLR: learning rate schedule
    """
    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.001, end_factor=1.0, total_iters=num_warmup_steps
    )

    cosine_scheduler = CosineAnnealingLR(
        optimizer, T_max=num_training_steps - num_warmup_steps, eta_min=0
    )

    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[num_warmup_steps],
    )
    return scheduler


def tokenize_texts(
    input_folder: str, output_folder: str, bow: dict, rules: list, size: int = 500
):
    """Tokenizes a group of texts in a folder

    Args:
        input_folder (str): path where the .txt files to be tokinized are stored
        output_folder (str): path where the tokenized files are saved
    """
    print("*" * 20)
    print("Tokenizing: " + input_folder)
    print("*" * 20)
    dataset = tokenDatasetX(input_folder, output_folder, bow, rules, size)
    ftoken = to.utils.data.DataLoader(dataset, batch_size=8, num_workers=4)
    for _, vdata in enumerate(tqdm(ftoken)):
        pass


def positional_encoding(length: int, model_dimension: int) -> to.Tensor:
    """Creates the positional encoding required by the transformer

    Args:
        length (int): lenght of the input sequence
        model_dimension (int): model dimension

    Returns:
        to.Tensor: Positional embedding
    """
    position = to.arange(1, length + 1, 1)
    positionalEnbedding = to.stack(
        [
            to.sin(position / (1e4 ** (i / model_dimension)))
            if i % 2 == 0
            else to.cos(position / (1e4 ** ((i - 1) / model_dimension)))
            for i in range(model_dimension)
        ]
    ).transpose(0, 1)
    return positionalEnbedding


def bpeBOW(fpath: str, outputDir: str, names: str = "", breaks=8000) -> dict:
    """Uses the BPE tokenizer to generate a Bag of words (BOW)

    Args:
        fpath (list): list with csvs, which have a column with paths to texts
        outputDir (str): path where the BoW will be saved in json format
        outputMerges (str): path where the Merges will be saved in json format
        breaks (int, optional): Number of iterations of the tokenizer. Defaults to 8000.

    Returns:
        dict: A dictionary with the BoW with size breaks
    """
    result = {}
    full_text = ""
    with open(fpath, "r") as f:
        full_text += f.read()
    print("full text size: ", len(full_text))
    vocabulary, merge_rulescsv = bpeTokenizer_train(full_text[:2000000], breaks)
    resultcsv = []
    for i, word in enumerate(vocabulary):
        resultcsv.append([word, i])
        result[word] = i
    resultcsv.append(["<mask>", i + 1])
    resultcsv.append(["<unk>", i + 2])
    resultcsv.append(["<s>", i + 3])
    resultcsv.append(["</s>", i + 4])
    resultcsv.append(["<pad>", i + 5])
    result["<mask>"] = i + 1
    result["<unk>"] = i + 2
    result["<s>"] = i + 3
    result["</s>"] = i + 4
    result["<pad>"] = i + 5
    json_vocab = json.dumps(result)
    vocab_out_name = os.path.join(outputDir, "vocab" + names + ".json")
    vocab_out_name_txt = os.path.join(outputDir, "vocab" + names + ".txt")
    merges_out_name = os.path.join(outputDir, "merges" + names + ".txt")
    with open(vocab_out_name, "w") as outfile:
        outfile.write(json_vocab)
    dfRules = pd.DataFrame(merge_rulescsv, columns=["index", "rule"])
    dfRules.to_csv(
        merges_out_name, sep=" ", header=False, index=False, encoding="utf-8"
    )
    dfvocab = pd.DataFrame(vocabulary, columns=["word"])
    dfvocab.to_csv(
        vocab_out_name_txt, sep=",", header=False, index=False, encoding="utf-8"
    )
    return result


def batch_scores(prediction_d: to.Tensor, target_d: to.Tensor) -> list:
    """Returns the corresponding scores from a binary classification problem

    Args:
        prediction (to.Tensor): predicted labels
        target (to.Tensor): ground truth labels

    Returns:
        list: [accuracy, recall, precision, F-score]
    """
    prediction = to.argmax(prediction_d, dim=1)
    target = to.argmax(target_d, dim=1)
    n = len(prediction)
    tp_tn = len(to.argwhere(prediction == target))
    tp = len(to.argwhere((1 * (prediction == target)) * (1 * (prediction == 1)) == 1))
    fp = len(to.argwhere((1 * (prediction != target)) * (1 * (prediction == 1)) == 1))
    fn = len(to.argwhere((1 * (prediction != target)) * (1 * (prediction == 0)) == 1))
    accuracy = tp_tn / n
    if tp == 0 and fn == 0:
        recall = 0
    else:
        recall = tp / (tp + fn)
    if tp == 0 and fp == 0:
        precision = 0
    else:
        precision = tp / (tp + fp)
    if precision + recall != 0:
        fscore = 2 * (precision * recall) / (precision + recall)
    else:
        fscore = 0
    return [accuracy, recall, precision, fscore]


def statsWriter(writer, i: int, nloader: int, case: str, scores: to.Tensor):
    """Helps with writing all the relevant information form the training process into the logger"""
    loss_std = (scores[0, 1] - scores[0, 0] ** 2) ** 0.5
    acc_std = (scores[1, 1] - scores[1, 0] ** 2) ** 0.5
    rec_std = (scores[2, 1] - scores[2, 0] ** 2) ** 0.5
    prec_std = (scores[3, 1] - scores[3, 0] ** 2) ** 0.5
    f_std = (scores[4, 1] - scores[4, 0] ** 2) ** 0.5
    writer.add_scalar(
        case + "/MCE", scores[0, 0].detach().item(), (i + 1) * nloader + 1
    )
    writer.add_scalar(
        case + "/Accuracy", scores[1, 0].detach().item(), (i + 1) * nloader + 1
    )
    writer.add_scalar(
        case + "/Recall", scores[2, 0].detach().item(), (i + 1) * nloader + 1
    )
    writer.add_scalar(
        case + "/Precision", scores[3, 0].detach().item(), (i + 1) * nloader + 1
    )
    writer.add_scalar(
        case + "/Fscore", scores[4, 0].detach().item(), (i + 1) * nloader + 1
    )
    writer.add_scalar(
        case + "/MCE_std", loss_std.detach().item(), (i + 1) * nloader + 1
    )
    writer.add_scalar(
        case + "/Accuracy_std", acc_std.detach().item(), (i + 1) * nloader + 1
    )
    writer.add_scalar(
        case + "/Recall_std", rec_std.detach().item(), (i + 1) * nloader + 1
    )
    writer.add_scalar(
        case + "/Precision_std", prec_std.detach().item(), (i + 1) * nloader + 1
    )
    writer.add_scalar(
        case + "/Fscore_std", f_std.detach().item(), (i + 1) * nloader + 1
    )


def report_stats(epoch: int, vscores: to.Tensor, scores: to.Tensor = None, p: int = 3):
    """Prints stats for the current epoch

    Args:
        epoch (int): epoch index
        scores (to.Tensor): tensor containing training scores
        vscores (to.Tensor): tensor containing validation scores
        p (int): report significance digits
    """

    vloss_std = (vscores[0, 1] - vscores[0, 0] ** 2) ** 0.5
    vacc_std = (vscores[1, 1] - vscores[1, 0] ** 2) ** 0.5
    vrec_std = (vscores[2, 1] - vscores[2, 0] ** 2) ** 0.5
    vprec_std = (vscores[3, 1] - vscores[3, 0] ** 2) ** 0.5
    vf_std = (vscores[4, 1] - vscores[4, 0] ** 2) ** 0.5
    if scores != None:
        loss_std = (scores[0, 1] - scores[0, 0] ** 2) ** 0.5
        acc_std = (scores[1, 1] - scores[1, 0] ** 2) ** 0.5
        rec_std = (scores[2, 1] - scores[2, 0] ** 2) ** 0.5
        prec_std = (scores[3, 1] - scores[3, 0] ** 2) ** 0.5
        f_std = (scores[4, 1] - scores[4, 0] ** 2) ** 0.5
        print("Epoch: {}".format(epoch))
        print("*" * 10)
        print(
            "train_loss: {}± {},  val_loss: {} ± {}".format(
                round(scores[0, 0].item(), p),
                round(1.96 * loss_std.item(), p),
                round(vscores[0, 0].item(), p),
                round(1.96 * vloss_std.item(), p),
            )
        )
        print(
            "train_acc: {}± {},  val_acc: {} ± {}".format(
                round(scores[1, 0].item(), p),
                round(1.96 * acc_std.item(), p),
                round(vscores[1, 0].item(), p),
                round(1.96 * vacc_std.item(), p),
            )
        )
        print(
            "train_recc: {}± {},  val_recc: {} ± {}".format(
                round(scores[2, 0].item(), p),
                round(1.96 * rec_std.item(), p),
                round(vscores[2, 0].item(), p),
                round(1.96 * vrec_std.item(), p),
            )
        )
        print(
            "train_prec: {}± {},  val_prec: {} ± {}".format(
                round(scores[3, 0].item(), p),
                round(1.96 * prec_std.item(), p),
                round(vscores[3, 0].item(), p),
                round(1.96 * vprec_std.item(), p),
            )
        )
        print(
            "train_f: {}± {},  val_f: {} ± {}".format(
                round(scores[4, 0].item(), p),
                round(1.96 * f_std.item(), p),
                round(vscores[4, 0].item(), p),
                round(1.96 * vf_std.item(), p),
            )
        )
    else:
        print(
            "Test_loss: {},  test_acc: {} ± {}, test_recall : {} ± {}, test_prec : {} ± {} , test_f : {} ± {}  ".format(
                round(vscores[0, 0].item(), p),
                round(vscores[1, 0].item(), p),
                round((1.96 * vacc_std).item(), p),
                round(vscores[2, 0].item(), p),
                round((1.96 * vrec_std).item(), p),
                round(vscores[3, 0].item(), p),
                round((1.96 * vprec_std).item(), p),
                round(vscores[4, 0].item(), 5),
                round((1.96 * vf_std).item(), p),
            )
        )


def build_csv(folderJsonpath: str, build: bool = True):
    """Builds csv for training, validation and testing

    Args:
        folderJsonpath (str): json with all the paths
        build (bool, optional): If the datasets are raw, the builder sorts them in a commom way. Defaults to True.
    """
    with open(folderJsonpath) as f:
        folders = json.load(f)
    OUTPUTTRAIN = folders["OUTPUTTRAIN"]
    OUTPUTVAL = folders["OUTPUTVAL"]
    OUTPUTTEST = folders["OUTPUTTEST"]
    ENRONPATH = folders["ENRONPATH"]
    TRECCSVPATH = folders["TRECCSVPATH"]
    TRECFOLDER = folders["TRECFOLDER"]
    SEDFOLDER = folders["SEDFOLDER"]
    SEDCSVPATH = folders["SEDCSVPATH"]
    LINGFOLDER = folders["LINGFOLDER"]
    LINGCSVPATH = folders["LINGCSVPATH"]
    ASSINFOLDER = folders["ASSINFOLDER"]
    ASSINCSVPATH = folders["ASSINCSVPATH"]
    UTKMLFOLDER = folders["UTKMLFOLDER"]
    UTKMLCSVPATH = folders["UTKMLCSVPATH"]
    PHISHINGFOLDER = folders["PHISHINGFOLDER"]
    PHISHINGCSVPATH = folders["PHISHINGCSVPATH"]
    TELEGRAMFOLDER = folders["TELEGRAMFOLDER"]
    TELEGRAMCSVPATH = folders["TELEGRAMCSVPATH"]
    HUNTERFOLDER = folders["HUNTERFOLDER"]
    HUNTERDATAFOLDERS = folders["HUNTERDATAFOLDERS"]
    SMSFOLDER = folders["SMSFOLDER"]
    SMSPATH = folders["SMSPATH"]
    GPTFOLDER = folders["GPTFOLDER"]
    METAFOLDER = folders["METAFOLDER"]
    ESPATH =  folders["ESPATH"]
    ESFOLDER = folders["ESFOLDER"]
    if build is True:
        print("*" * 20 + "\n" + "ENRON" + "\n" + "*" * 20)
        try:
            building_enron(ENRONPATH)
        except Exception as e:
            print("ENRON failed: " + str(e))
        print("*" * 20 + "\n" + "TREC2007" + "\n" + "*" * 20)
        try:
            building_trec_folders(TRECCSVPATH, TRECFOLDER)
        except Exception as e:
            print("TREC2007 failed: " + str(e))
        print("*" * 20 + "\n" + "SED" + "\n" + "*" * 20)
        try:
            building_sed_folder(SEDCSVPATH, SEDFOLDER)
        except Exception as e:
            print("SED failed: " + str(e))
        print("*" * 20 + "\n" + "ASSASIN" + "\n" + "*" * 20)
        try:
            building_apache_folder(ASSINCSVPATH, ASSINFOLDER)
        except Exception as e:
            print("Assasin failed: " + str(e))
        print("*" * 20 + "\n" + "LingSpam" + "\n" + "*" * 20)
        try:
            building_lingspam_folder(LINGCSVPATH, LINGFOLDER)
        except Exception as e:
            print("LingSpam failed: " + str(e))
        print("*" * 20 + "\n" + "Spam Hunter" + "\n" + "*" * 20)
        try:
            building_spamhunter_folder(HUNTERDATAFOLDERS, HUNTERFOLDER)
        except Exception as e:
            print("SpamHunter failed: " + str(e))
        print("*" * 20 + "\n" + "UtkMl" + "\n" + "*" * 20)
        try:
            building_UtkMl_folder(UTKMLCSVPATH, UTKMLFOLDER)
        except Exception as e:
            print("UtkMl failed: " + str(e))
        print("*" * 20 + "\n" + "Phishing" + "\n" + "*" * 20)
        try:
            building_phising_folder(PHISHINGCSVPATH, PHISHINGFOLDER)
        except Exception as e:
            print("Phishing failed: " + str(e))
        print("*" * 20 + "\n" + "TELEGRAM" + "\n" + "*" * 20)
        try:
            building_telegram_folder(TELEGRAMCSVPATH, TELEGRAMFOLDER)
        except Exception as e:
            print("Telegram failed: " + str(e))
        print("*" * 20 + "\n" + "SMS" + "\n" + "*" * 20)
        try:
            build_sms_folder(SMSPATH, SMSFOLDER)
        except Exception as e:
            print("SMS failed: " + str(e))
        print("*" * 20 + "\n" + "ES" + "\n" + "*" * 20)
        try:
            build_spanish_folder(ESPATH,ESFOLDER)
        except Exception as e:
            print("ES failed: " + str(e))

    dirs = [
        [os.path.join(SEDFOLDER, "sed1", "ham"), "ham"],
        [os.path.join(SEDFOLDER, "sed2", "ham"), "ham"],
        [os.path.join(SEDFOLDER, "sed3", "ham"), "ham"],
        [os.path.join(SEDFOLDER, "sed1", "spam"), "spam"],
        [os.path.join(SEDFOLDER, "sed2", "spam"), "spam"],
        [os.path.join(SEDFOLDER, "sed3", "spam"), "spam"],
        [os.path.join(ASSINFOLDER, "assin1", "spam"), "spam"],
        [os.path.join(ASSINFOLDER, "assin1", "ham"), "ham"],
        [os.path.join(ASSINFOLDER, "assin2", "spam"), "spam"],
        [os.path.join(ASSINFOLDER, "assin2", "ham"), "ham"],
        [os.path.join(ASSINFOLDER, "assin3", "ham"), "ham"],
        [os.path.join(ASSINFOLDER, "assin3", "spam"), "spam"],
        [os.path.join(LINGFOLDER, "ling1", "spam"), "spam"],
        [os.path.join(LINGFOLDER, "ling2", "spam"), "spam"],
        [os.path.join(LINGFOLDER, "ling2", "ham"), "ham"],
        [os.path.join(LINGFOLDER, "ling1", "ham"), "ham"],
        [os.path.join(LINGFOLDER, "ling3", "ham"), "ham"],
        [os.path.join(LINGFOLDER, "ling3", "spam"), "spam"],
        [os.path.join(HUNTERFOLDER, "hunter1", "spam"), "spam"],
        [os.path.join(HUNTERFOLDER, "hunter2", "spam"), "spam"],
        [os.path.join(HUNTERFOLDER, "hunter3", "spam"), "spam"],
        [os.path.join(HUNTERFOLDER, "hunter4", "spam"), "spam"],
        [os.path.join(HUNTERFOLDER, "hunter5", "spam"), "spam"],
        [os.path.join(HUNTERFOLDER, "hunter6", "spam"), "spam"],
        [os.path.join(UTKMLFOLDER, "utkml_train", "spam"), "spam"],
        [os.path.join(UTKMLFOLDER, "utkml_train", "ham"), "ham"],
        [os.path.join(PHISHINGFOLDER, "phishing1", "ham"), "ham"],
        [os.path.join(PHISHINGFOLDER, "phishing1", "spam"), "spam"],
        [os.path.join(PHISHINGFOLDER, "phishing2", "ham"), "ham"],
        [os.path.join(PHISHINGFOLDER, "phishing2", "spam"), "spam"],
        [os.path.join(PHISHINGFOLDER, "phishing3", "ham"), "ham"],
        [os.path.join(PHISHINGFOLDER, "phishing3", "spam"), "spam"],
        [os.path.join(TELEGRAMFOLDER, "telegram1", "ham"), "ham"],
        [os.path.join(TELEGRAMFOLDER, "telegram1", "spam"), "spam"],
        [os.path.join(TELEGRAMFOLDER, "telegram2", "ham"), "ham"],
        [os.path.join(TELEGRAMFOLDER, "telegram2", "spam"), "spam"],
        [os.path.join(TELEGRAMFOLDER, "telegram3", "ham"), "ham"],
        [os.path.join(TELEGRAMFOLDER, "telegram3", "spam"), "spam"],
        [os.path.join(TELEGRAMFOLDER, "telegram4", "ham"), "ham"],
        [os.path.join(TELEGRAMFOLDER, "telegram4", "spam"), "spam"],
        [os.path.join(TELEGRAMFOLDER, "telegram5", "ham"), "ham"],
        [os.path.join(TELEGRAMFOLDER, "telegram5", "spam"), "spam"],
        [os.path.join(TELEGRAMFOLDER, "telegram6", "ham"), "ham"],
        [os.path.join(TELEGRAMFOLDER, "telegram6", "spam"), "spam"],
        [os.path.join(SMSFOLDER, "sms1", "ham"), "ham"],
        [os.path.join(SMSFOLDER, "sms1", "spam"), "spam"],
        [os.path.join(SMSFOLDER, "sms2", "ham"), "ham"],
        [os.path.join(SMSFOLDER, "sms2", "spam"), "spam"],
        [os.path.join(SMSFOLDER, "sms3", "ham"), "ham"],
        [os.path.join(SMSFOLDER, "sms3", "spam"), "spam"],
        [os.path.join(GPTFOLDER, "gpt1", "ham"), "ham"],
        [os.path.join(GPTFOLDER, "gpt1", "spam"), "spam"],
        [os.path.join(GPTFOLDER, "gpt2", "ham"), "ham"],
        [os.path.join(GPTFOLDER, "gpt2", "spam"), "spam"],
        [os.path.join(GPTFOLDER, "gpt3", "ham"), "ham"],
        [os.path.join(GPTFOLDER, "gpt3", "spam"), "spam"],
        [os.path.join(GPTFOLDER, "gpt4", "ham"), "ham"],
        [os.path.join(GPTFOLDER, "gpt4", "spam"), "spam"],
        [os.path.join(GPTFOLDER, "gpt5", "ham"), "ham"],
        [os.path.join(GPTFOLDER, "gpt5", "spam"), "spam"],
        [os.path.join(GPTFOLDER, "gpt6", "ham"), "ham"],
        [os.path.join(GPTFOLDER, "gpt6", "spam"), "spam"],
        [os.path.join(GPTFOLDER, "gpt7", "spam"), "spam"],
        [os.path.join(GPTFOLDER, "gpt7", "ham"), "ham"],
        [os.path.join(GPTFOLDER, "gpt8", "spam"), "spam"],
        [os.path.join(GPTFOLDER, "gpt8", "ham"), "ham"],
        [os.path.join(GPTFOLDER, "gpt9", "spam"), "spam"],
        [os.path.join(GPTFOLDER, "gpt9", "ham"), "ham"],
        [os.path.join(ENRONPATH, "enron10", "ham"), "ham"],
        [os.path.join(ENRONPATH, "enron10", "spam"), "spam"],
        [os.path.join(ENRONPATH, "enron7", "spam"), "spam"],
        [os.path.join(ENRONPATH, "enron7", "ham"), "ham"],
        [os.path.join(ENRONPATH, "enron12", "spam"), "spam"],
        [os.path.join(ENRONPATH, "enron12", "ham"), "ham"],
        [os.path.join(ENRONPATH, "enron8", "ham"), "ham"],
        [os.path.join(ENRONPATH, "enron8", "spam"), "spam"],
        [os.path.join(ENRONPATH, "enron9", "spam"), "spam"],
        [os.path.join(ENRONPATH, "enron9", "ham"), "ham"],
        [os.path.join(ENRONPATH, "enron11", "ham"), "ham"],
        [os.path.join(ENRONPATH, "enron11", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta1_en", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta1_en", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta1_es", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta1_es", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta2_en", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta2_en", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta2_es", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta2_es", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta3_en", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta3_en", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta6_en", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta6_en", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta6_es", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta6_es", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta7_en", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta7_en", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta7_es", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta7_es", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta8_en", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta8_en", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta3_es", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta3_es", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta4_es", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta5_es", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta5_es", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta8_es", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta8_es", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta9_es", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta9_es", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta10_es", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta10_es", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta4_es", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta4_en", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta4_en", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta5_en", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta5_en", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta9_en", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta9_en", "ham"), "ham"],
        [os.path.join(METAFOLDER, "meta10_en", "spam"), "spam"],
        [os.path.join(METAFOLDER, "meta10_en", "ham"), "ham"],
        [os.path.join(TRECFOLDER, "body", "0", "ham"), "ham"],
        [os.path.join(TRECFOLDER, "body", "2", "ham"), "ham"],
        [os.path.join(TRECFOLDER, "body", "0", "spam"), "spam"],
        [os.path.join(TRECFOLDER, "body", "2", "spam"), "spam"],
        [os.path.join(TRECFOLDER, "body", "3", "spam"), "spam"],
        [os.path.join(TRECFOLDER, "body", "3", "ham"), "ham"],
        [os.path.join(TRECFOLDER, "body", "1", "spam"), "spam"],
        [os.path.join(TRECFOLDER, "body", "1", "ham"), "ham"],
        [os.path.join(TRECFOLDER, "body", "4", "ham"), "ham"],
        [os.path.join(TRECFOLDER, "body", "4", "spam"), "spam"],
        # [os.path.join(ESFOLDER, "es1", "spam"), "spam"],
        # [os.path.join(ESFOLDER, "es1", "ham"), "ham"],
        # [os.path.join(ESFOLDER, "es2", "ham"), "ham"],
        # [os.path.join(ESFOLDER, "es2", "spam"), "spam"],
        # [os.path.join(ESFOLDER, "es3", "spam"), "spam"],
        # [os.path.join(ESFOLDER, "es3", "ham"), "ham"],
    ]

    alli = building_csv(dirs)
    spami = (alli[alli["label"] == "spam"]).sample(frac=1).reset_index().drop('index', axis=1)
    hami = (alli[alli["label"] == "ham"]).sample(frac=1).reset_index().drop('index', axis=1)

    nall = alli.shape[0]
    nham = hami.shape[0]
    nspam = spami.shape[0]

    print("*"*20)
    print("There are ", str(spami.shape[0]), "spam messages ("+ str(round(nspam/nall*100,4)) +"%" + " of all the dataset)")
    print("There are ", str(hami.shape[0]), "ham messages ("+ str(round(nham/nall*100,4)) +"% "+ "of all the dataset)")

    spamtrain = spami[:int(0.7*nspam)]
    spamval = spami[int(0.7*nspam):int(0.85*nspam)]
    spamtest = spami[int(0.85*nspam):]

    hamtrain = hami[:int(0.7*nham)]
    hamval = hami[int(0.7*nham):int(0.85*nham)]
    hamtest = hami[int(0.85*nham):]

    train_pd : pd.DataFrame = pd.concat([spamtrain,hamtrain]).sample(frac=1).reset_index().drop('index', axis=1)
    validation_pd  : pd.DataFrame = pd.concat([spamval,hamval]).sample(frac=1).reset_index().drop('index', axis=1)
    test_pd  : pd.DataFrame = pd.concat([spamtest, hamtest]).sample(frac=1).reset_index().drop('index', axis=1)
    ntrain = train_pd.shape[0]
    nval = validation_pd.shape[0]
    ntest = test_pd.shape[0]
    print("Train dataset has", str(train_pd.shape[0]), "instances ("+ str(round(ntrain/nall*100,4)) +"%" + " of all the dataset)")
    print("Validation dataset has", str(validation_pd.shape[0]), "instances ("+ str(round(nval/nall*100,4)) +"%" + " of all the dataset)")
    print("Test dataset has", str(test_pd.shape[0]), "instances ("+ str(round(ntest/nall*100,4)) +"%" + " of all the dataset)")
    print("*"*20)
    train_pd.to_csv(OUTPUTTRAIN,sep=",",index=False)
    validation_pd.to_csv(OUTPUTVAL,sep=",",index=False)
    test_pd.to_csv(OUTPUTTEST,sep=",",index=False)


def loadJSON(jsonpath: str) -> dict:
    """Loads a JSON

    Args:
        jsonpath (str): JSON path

    Returns:
        dict: Dictionary with the JSON info
    """
    with open(jsonpath, "r") as openfile:
        json_object = json.load(openfile)
    return json_object
