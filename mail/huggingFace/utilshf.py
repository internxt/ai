import torch as to
import os
import json
from dataloaderhf import *

def batch_scores(prediction_d:to.Tensor, target_d:to.Tensor)-> list:
    """ Returns the corresponding scores from a binary classification problem

    Args:
        prediction (to.Tensor): predicted labels
        target (to.Tensor): ground truth labels

    Returns:
        list: [accuracy, recall, precision, F-score]
    """
    prediction = to.argmax(prediction_d,dim=1)
    target = to.argmax(target_d,dim=1)
    n = len(prediction)
    tp_tn = len(to.argwhere(prediction==target))
    tp  = len(to.argwhere((1*(prediction==target))*(1*(prediction ==1))==1))
    fp  = len(to.argwhere((1*(prediction!=target))*(1*(prediction ==1))==1))
    fn  = len(to.argwhere((1*(prediction!=target))*(1*(prediction ==0))==1))
    accuracy  = tp_tn/n
    if tp==0 and fn == 0:
        recall = 0
    else:
        recall    = tp/(tp+fn)
    if tp== 0 and fp ==0:
        precision = 0
    else:
        precision = tp/(tp+fp)
    if precision+recall != 0:
        fscore =  2*(precision*recall)/(precision+recall)
    else:
        fscore = 0
    return [accuracy, recall, precision, fscore]


def build_csv(folderJsonpath: str,build=True):
    """BUilds csv for training, validation and testing

    Args:
        folderJsonpath (str): json with all the paths
        build (bool, optional): If the datasets are raw, the builder sorts them in a commom way. Defaults to True.
    """
    with open(folderJsonpath) as f:
        folders = json.load(f)
    OUTPUTTRAIN       = folders["OUTPUTTRAIN"]
    OUTPUTVAL         = folders["OUTPUTVAL"]
    OUTPUTTEST        = folders["OUTPUTTEST"]
    ENRONPATH         = folders["ENRONPATH"]
    TRECCSVPATH       = folders["TRECCSVPATH"]
    TRECFOLDER        = folders["TRECFOLDER"]
    SEDFOLDER         = folders["SEDFOLDER"]
    SEDCSVPATH        = folders["SEDCSVPATH"]
    LINGFOLDER        = folders["LINGFOLDER"]
    LINGCSVPATH       = folders["LINGCSVPATH"]
    ASSINFOLDER       = folders["ASSINFOLDER"]
    ASSINCSVPATH      = folders["ASSINCSVPATH"]
    HUNTERFOLDER      = folders["HUNTERFOLDER"]
    UTKMLFOLDER       = folders["UTKMLFOLDER"]
    UTKMLCSVPATH      = folders["UTKMLCSVPATH"]
    PHISHINGFOLDER    = folders["PHISHINGFOLDER"]
    PHISHINGCSVPATH   = folders["PHISHINGCSVPATH"]
    TELEGRAMFOLDER    = folders["TELEGRAMFOLDER"]
    TELEGRAMCSVPATH   = folders["TELEGRAMCSVPATH"]
    HUNTERDATAFOLDERS = folders["HUNTERDATAFOLDERS"]
    SMSFOLDER         = folders["SMSFOLDER"]
    SMSPATH           = folders["SMSPATH"]
    GPTFOLDER         = folders["GPTFOLDER"]
    if build is True:
        print("*"*20+"\n"+"TREC2007"+"\n"+"*"*20)
        try:
            buildin_trec_folders(TRECCSVPATH,TRECFOLDER)
        except Exception as e:
            print("TREC2007 failed: "+ str(e))
        print("*"*20+"\n"+"SED"+"\n"+"*"*20)
        try:
            building_sed_folder(SEDCSVPATH,SEDFOLDER)
        except Exception as e:
            print("SED failed: "+ str(e))
        print("*"*20+"\n"+"ASSASIN"+"\n"+"*"*20)
        try:
            building_apache_folder(ASSINCSVPATH,ASSINFOLDER)
        except Exception as e:
            print("Assasin failed: "+ str(e))
        print("*"*20+"\n"+"LingSpam"+"\n"+"*"*20)
        try:
            building_lingspam_folder(LINGCSVPATH,LINGFOLDER)
        except Exception as e:
            print("LingSpam failed: "+ str(e))
        print("*"*20+"\n"+"Spam Hunter"+"\n"+"*"*20)
        try:
            building_spamhunter_folder(HUNTERDATAFOLDERS,HUNTERFOLDER)
        except Exception as e:
            print("SpamHunter failed: "+ str(e))
        print("*"*20+"\n"+"UtkMl"+"\n"+"*"*20)
        try:
            building_UtkMl_folder(UTKMLCSVPATH,UTKMLFOLDER)
        except Exception as e:
            print("UtkMl failed: "+ str(e))
        print("*"*20+"\n"+"Phishing"+"\n"+"*"*20)
        try:
            building_phising_folder(PHISHINGCSVPATH,PHISHINGFOLDER)
        except Exception as e:
            print("Phishing failed: "+ str(e))
        print("*"*20+"\n"+"TELEGRAM"+"\n"+"*"*20)
        try:
            building_telegram_folder(TELEGRAMCSVPATH,TELEGRAMFOLDER)
        except Exception as e:
            print("Telegram failed: "+ str(e))
        print("*"*20+"\n"+"SMS"+"\n"+"*"*20)
        try:
            build_sms_folder(SMSPATH,SMSPATH)
        except Exception as e:
            print("SMS failed: "+ str(e))

    dirs_train= [
        [os.path.join(ENRONPATH,"enron1","spam"),"spam"],
        [os.path.join(ENRONPATH,"enron1","ham"),"ham"],
        [os.path.join(SEDFOLDER,"sed1","ham"),"ham"],
        [os.path.join(SEDFOLDER,"sed2","ham"),"ham"],
        [os.path.join(SEDFOLDER,"sed3","ham"),"ham"],
        [os.path.join(SEDFOLDER,"sed1","spam"),"spam"],
        [os.path.join(SEDFOLDER,"sed2","spam"),"spam"],
        [os.path.join(SEDFOLDER,"sed3","spam"),"spam"],
        [os.path.join(ASSINFOLDER,"assin1","spam"),"spam"],
        [os.path.join(ASSINFOLDER,"assin2","spam"),"spam"],
        [os.path.join(ASSINFOLDER,"assin1","ham"),"ham"],
        [os.path.join(ASSINFOLDER,"assin2","ham"),"ham"],
        [os.path.join(LINGFOLDER,"ling1","spam"),"spam"],
        [os.path.join(LINGFOLDER,"ling2","spam"),"spam"],
        [os.path.join(HUNTERFOLDER,"hunter1","spam"),"spam"],
        [os.path.join(HUNTERFOLDER,"hunter2","spam"),"spam"],   
        [os.path.join(HUNTERFOLDER,"hunter3","spam"),"spam"],
        [os.path.join(HUNTERFOLDER,"hunter4","spam"),"spam"],
        [os.path.join(UTKMLFOLDER,"utkml_train","spam"),"spam"],
        [os.path.join(UTKMLFOLDER,"utkml_train","ham"),"ham"],
        [os.path.join(PHISHINGFOLDER,"phishing1","ham"),"ham"],
        [os.path.join(PHISHINGFOLDER,"phishing1","spam"),"spam"],
        [os.path.join(PHISHINGFOLDER,"phishing2","ham"),"ham"],
        [os.path.join(PHISHINGFOLDER,"phishing2","spam"),"spam"],
        [os.path.join(TELEGRAMFOLDER,"telegram1","ham"),"ham"],
        [os.path.join(TELEGRAMFOLDER,"telegram1","spam"),"spam"],
        [os.path.join(TELEGRAMFOLDER,"telegram2","ham"),"ham"],
        [os.path.join(TELEGRAMFOLDER,"telegram2","spam"),"spam"],
        [os.path.join(TELEGRAMFOLDER,"telegram3","ham"),"ham"],
        [os.path.join(TELEGRAMFOLDER,"telegram3","spam"),"spam"],
        [os.path.join(TELEGRAMFOLDER,"telegram4","ham"),"ham"],
        [os.path.join(TELEGRAMFOLDER,"telegram4","spam"),"spam"],
        [os.path.join(SMSFOLDER,"sms1","ham"),"ham"],
        [os.path.join(SMSFOLDER,"sms1","spam"),"spam"],
        [os.path.join(SMSFOLDER,"sms2","ham"),"ham"],
        [os.path.join(SMSFOLDER,"sms2","spam"),"spam"],
        [os.path.join(GPTFOLDER,"gpt1","ham"),"ham"],
        [os.path.join(GPTFOLDER,"gpt1","spam"),"spam"],
        [os.path.join(GPTFOLDER,"gpt2","ham"),"ham"],
        [os.path.join(GPTFOLDER,"gpt2","spam"),"spam"],
        [os.path.join(GPTFOLDER,"gpt3","ham"),"ham"],
        [os.path.join(GPTFOLDER,"gpt3","spam"),"spam"],
        [os.path.join(GPTFOLDER,"gpt4","ham"),"ham"],
        [os.path.join(GPTFOLDER,"gpt4","spam"),"spam"],
        [os.path.join(GPTFOLDER,"gpt5","ham"),"ham"],
        [os.path.join(GPTFOLDER,"gpt5","spam"),"spam"],
        [os.path.join(GPTFOLDER,"gpt6","ham"),"ham"],
        [os.path.join(GPTFOLDER,"gpt6","spam"),"spam"],
        [os.path.join(GPTFOLDER,"gpt7","spam"),"spam"],
        [os.path.join(GPTFOLDER,"gpt7","ham"),"ham"],
        [os.path.join(GPTFOLDER,"gpt8","spam"),"spam"],
        [os.path.join(GPTFOLDER,"gpt8","ham"),"ham"],
        [os.path.join(GPTFOLDER,"gpt9","spam"),"spam"],
        [os.path.join(GPTFOLDER,"gpt9","ham"),"ham"],
    ]

    dirs_validation=[
        [os.path.join(ENRONPATH,"enron3","ham"),"ham"],
        [os.path.join(ENRONPATH,"enron3","spam"),"spam"],
        [os.path.join(TELEGRAMFOLDER,"telegram6","ham"),"ham"],
        [os.path.join(TELEGRAMFOLDER,"telegram6","spam"),"spam"],
        [os.path.join(PHISHINGFOLDER,"phishing3","ham"),"ham"],
        [os.path.join(PHISHINGFOLDER,"phishing3","spam"),"spam"],
        [os.path.join(HUNTERFOLDER,"hunter5","spam"),"spam"],
        [os.path.join(LINGFOLDER,"ling2","ham"),"ham"],
        [os.path.join(LINGFOLDER,"ling1","ham"),"ham"],
        [os.path.join(ASSINFOLDER,"assin3","ham"),"ham"],
        [os.path.join(ASSINFOLDER,"assin3","spam"),"spam"],
        [os.path.join(TRECFOLDER,"body","0","ham"),"ham"],
        [os.path.join(TRECFOLDER,"body","2","ham"),"ham"],
        [os.path.join(TRECFOLDER,"body","0","spam"),"spam"],
        [os.path.join(TRECFOLDER,"body","2","spam"),"spam"],
        [os.path.join(TRECFOLDER,"body","3","spam"),"spam"],
        [os.path.join(TRECFOLDER,"body","3","ham"),"ham"],
        [os.path.join(SMSFOLDER,"sms3","ham"),"ham"],
        [os.path.join(SMSFOLDER,"sms3","spam"),"spam"],
    ]

    dirs_test= [
        [os.path.join(ENRONPATH,"enron2","spam"),"spam"],
        [os.path.join(ENRONPATH,"enron2","ham"),"ham"],
        [os.path.join(TELEGRAMFOLDER,"telegram5","ham"),"ham"],
        [os.path.join(TELEGRAMFOLDER,"telegram5","spam"),"spam"],
        [os.path.join(HUNTERFOLDER,"hunter6","spam"),"spam"],
        [os.path.join(LINGFOLDER,"ling3","ham"),"ham"],
        [os.path.join(LINGFOLDER,"ling3","spam"),"spam"],
        [os.path.join(TRECFOLDER,"body","1","spam"),"spam"],
        [os.path.join(TRECFOLDER,"body","1","ham"),"ham"],
        [os.path.join(TRECFOLDER,"body","4","ham"),"ham"],
        [os.path.join(TRECFOLDER,"body","4","spam"),"spam"],
        [os.path.join(ENRONPATH,"enron4","ham"),"ham"],
        [os.path.join(ENRONPATH,"enron4","spam"),"spam"],
    ]

    building_csv(dirs_train,OUTPUTTRAIN)
    building_csv(dirs_validation,OUTPUTVAL)
    building_csv(dirs_test, OUTPUTTEST) 
