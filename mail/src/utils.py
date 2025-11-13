import json
import random
import os
from dataset import *
from tqdm import tqdm
import torch as to
import pandas as pd
import wikipedia
from tokenizer import  bpeTokenizer_train

def dataset_augmentation(csvfolders: str, cuts=2):
    """Increases the size of the sample datasets by adding cut versions of the txt files

    Args:
        csvfolders (str): _description_
        cuts (int, optional): _description_. Defaults to 1.
    """
    pdfolders = pd.read_csv(csvfolders)
    nfiles = len(pdfolders)
    for i in range(nfiles):
        ifolder = pdfolders.iloc[i]["ifolder"]
        ofolder = pdfolders.iloc[i]["ofolder"]
        os.makedirs(ofolder,exist_ok=True)
        ifiles = [x for x in os.listdir(ifolder) if x.endswith(".txt")]
        print("*"*20)
        print("Increasing the size of {}".format(ifolder))
        print("*"*20)
        for file in tqdm(ifiles):
            try:
                fullfile = os.path.join(ifolder,file)
                with open(fullfile,"r") as f:
                    text = f.read()
                lt = len(text)
                if lt > 25:
                    root = file.replace(".txt","")
                    if lt>400:
                        for i in range(cuts+1):
                            fileout = os.path.join(ofolder,root+"_"+str(i+1)+".txt")
                            cutind = int((i+1)*lt/(cuts+1))
                            with open(fileout,"w") as g:
                                g.write(text[:cutind])
                    else:
                        fileout = os.path.join(ofolder,root+"_"+str(0)+".txt")
                        with open(fileout,"w") as g:
                            g.write(text)

            except:
                pass

def wikiresume(jsonterms: str, output_folder: str):
    """Extracts articles contents from wikipedia and saves them in txts 
    Args:
        terms (str): json path  of terms to generate txts
        output_folder (str): folder where the articles are saved
    """
    with open(jsonterms) as f:
        terms = json.load(f)

    for term in terms["terms"]:
        search_term = wikipedia.search(term,results = 5)
        for s  in search_term:
            print(s)
            try:
                article = wikipedia.page(s)
                content = article.content
                content = content.replace("==","")
                file = os.path.join(output_folder,s+".txt")
                with open(file,"w") as f:
                    f.write(content)
            except:
                pass

def tokenize_texts(input_folder: str ,output_folder: str, bow: dict, rules: dict, size: int=500):
    """Tokenizes a group of texts in a folder

    Args:
        input_folder (str): path where the .txt files to be tokinized are stored
        output_folder (str): path where the tokenized files are saved
    """
    print("*"*20)
    print("Tokenizing: "+input_folder)
    print("*"*20)
    dataset = tokenDatasetX(input_folder,output_folder, bow, rules, size)
    ftoken = to.utils.data.DataLoader(dataset,batch_size=8, num_workers=4)
    for _, vdata in enumerate(tqdm(ftoken)):
        pass

def positional_encoding(length : int ,model_dimension: int) -> to.Tensor:
    """ Creates the positional encoding required by the transformer

    Args:
        length (int): lenght of the input sequence
        model_dimension (int): model dimension

    Returns:
        to.Tensor: Positional embedding
    """
    position = to.arange(1,length+1,1)
    positionalEnbedding= to.stack([to.sin(position/(1e4**(i/model_dimension)))if i%2 == 0 
                                   else to.cos(position/(1e4**((i-1)/model_dimension))) 
                                   for i in range(model_dimension)]).transpose(0,1)
    return positionalEnbedding

def bpeBOW(fpath: str, outputDir: str,outputMerges: str,breaks=8000)-> dict:
    """Uses the BPE tokenizer to generat tea Bag of words (BOW)

    Args:
        fpath (list): list with csvs, which have a column with paths to texts
        outputDir (str): path where the BoW will be saved in json format
        outputMerges (str): path where the Merges will be saved in json format
        breaks (int, optional): Number of iterations of the tokenizer. Defaults to 8000.

    Returns:
        dict: A dictionary with the BoW with size breaks
    """
    result ={}
    full_text = ""
    csvs = pd.read_csv(fpath)
    files_list = csvs["path"]
    # random.shuffle(files_list)
    for path in tqdm(files_list):
        try:
            with open(path,"r", encoding='utf-8') as f:
                text = f.read()
                full_text += text
        except:
            pass
    print("full text size: ", len(full_text))
    vocabulary, merge_rules, merge_rulescsv  = bpeTokenizer_train(full_text[:6000000],breaks)
    resultcsv = []
    for i, word in enumerate(vocabulary):
        resultcsv.append([word,i])
        result[word] = i
    resultcsv.append([["<mask>"],i+1])
    resultcsv.append([["<unk>"],i+2])
    resultcsv.append([["<s>"],i+3])
    resultcsv.append([["</s>"],i+4])
    resultcsv.append([["<pad>"],i+5])
    result["<mask>"] = i+1
    result["<unk>"]  = i+2
    result["<s>"] = i+3
    result["</s>>"]  = i+4
    result["<pad>"]  = i+5
    json_vocab = json.dumps(result)
    with open(outputDir, "w") as outfile:
        outfile.write(json_vocab)
    json_rules = json.dumps(merge_rules)
    with open(outputMerges, "w") as outfile2:
        outfile2.write(json_rules)
    dfRules = pd.DataFrame(merge_rulescsv,columns=["index","rule"])
    dfRules.to_csv(outputMerges[:-4]+"csv",sep=",",header=False,index=False,encoding="utf-8") 
    dfVocab = pd.DataFrame(resultcsv,columns=["wtoken","ntoken"])
    dfVocab.to_csv(outputDir[:-4]+"csv",sep=",",header=False,index=False,encoding="utf-8",escapechar=".")  
    return result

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

def statsWriter(writer, i:int, nloader:int, case: str, total_loss: to.Tensor, accuracy1: to.Tensor, accuracy2: to.Tensor,
                recall1: to.Tensor, recall2: to.Tensor, precision1: to.Tensor, precision2: to.Tensor,
                fscore1: to.Tensor, fscore2: to.Tensor):
    """ Helps with writing all the relevant information form the training process into the logger
    """
    acc_std  =(accuracy2-accuracy1**2)**0.5
    rec_std  =(recall2-recall1**2)**0.5
    prec_std =(precision2-precision1**2)**0.5
    f_std    =(fscore2-fscore1**2)**0.5
    writer.add_scalar(case+"/MeanCrossEntropy",total_loss.detach().item(),(i+1)*nloader+1)
    writer.add_scalar(case+"/Accuracy",accuracy1.detach().item(),(i+1)*nloader+1)
    writer.add_scalar(case+"/Recall",recall1.detach().item(),(i+1)*nloader+1)
    writer.add_scalar(case+"/Precision",precision1.detach().item(),(i+1)*nloader+1)
    writer.add_scalar(case+"/Fscore",fscore1.detach().item(),(i+1)*nloader+1)
    writer.add_scalar(case+"/Accuracy_std",acc_std.detach().item(),(i+1)*nloader+1)
    writer.add_scalar(case+"/Recall_std",rec_std.detach().item(),(i+1)*nloader+1)
    writer.add_scalar(case+"/Precision_std",prec_std.detach().item(),(i+1)*nloader+1)
    writer.add_scalar(case+"/Fscore_std",f_std.detach().item(),(i+1)*nloader+1)

def build_csv(folderJsonpath: str,build=True):
    """Builds csv for training, validation and testing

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
    UTKMLFOLDER       = folders["UTKMLFOLDER"]
    UTKMLCSVPATH      = folders["UTKMLCSVPATH"]
    PHISHINGFOLDER    = folders["PHISHINGFOLDER"]
    PHISHINGCSVPATH   = folders["PHISHINGCSVPATH"]
    TELEGRAMFOLDER    = folders["TELEGRAMFOLDER"]
    TELEGRAMCSVPATH   = folders["TELEGRAMCSVPATH"]
    HUNTERFOLDER      = folders["HUNTERFOLDER"]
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
        [os.path.join(ENRONPATH,"enron1","spam"),"spam"],
        [os.path.join(ENRONPATH,"enron1","ham"),"ham"],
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

def loadJSON(jsonpath: str)-> dict:
    """Loads a JSON

    Args:
        jsonpath (str): JSON path

    Returns:
        dict: Dictionary with the JSON info
    """
    with open(jsonpath, 'r') as openfile:
        json_object = json.load(openfile)
    return json_object