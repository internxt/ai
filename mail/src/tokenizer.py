import numpy as np
import torch as to
from collections import Counter
import string
from tqdm import trange
from constants import PUNCTUATION, PUNCTUATIONR, BOW, BOWSIZE

def remove_control_chars(stri: str)-> str:
    """Removes non printable strings

    Args:
        stri (str): string to be modified

    Returns:
        str: modified string
    """
    return ''.join(cha for cha in stri if cha in string.printable)

def tokenize_en(text: str)->list:
    """ A simple tokenizer that removes numbers and separates words,
    returns a list with all relevants words from the text in lowcase

    Args:
        text (str): input text string
        max_len (int, optional): In case of training models, the len of 
        the output list is fixed to a certain longitude. Defaults to 400.
        training (bool, optional): If training is being performed. Defaults to True.

    Returns:
        list: list of words
    """
    text = remove_control_chars(text)
    text = text.lower()
    text = text.replace("\n"," ")
    for i in range(10):
        text = text.replace(str(i), " "+str(i)+" ")
    for punct in PUNCTUATION:
        text = text.replace(punct," "+punct+" ")
    for punct in PUNCTUATIONR:
        text = text.replace(punct," ")
    text = " ".join(text.split())
    textlist = text.split(" ")
    return textlist

def extract_pairs(full_words: list)-> dict:
    """ From a list of broken words, returns all the possible 
    pairs of words and their number of appeareances

    Args:
        broken_words (list): list of broken works

    Returns:
        dict: dictionary with pairs and their frequency
    """
    couple = ()
    counts = Counter(zip(full_words[:-1],full_words[1:]))
    cont = True
    sortedcount = counts.most_common()
    i =0
    while(cont and i<len(sortedcount)):
        ccouple = sortedcount[i][0]
        if "</w>" not in ccouple[1]  and  "</w>" not in ccouple[0]:
            cont=False
            couple=ccouple
        i+=1
    return couple

def bpeTokenizer_train(text:str, breaks: int = 25)-> list:
    """ Executes the byte pair encoding. returns the tokens and the
    Vocabulary from the tokenization process 

    Args:
        text (str): text to be processed 
        max_len (int): max length of tokens
        final (bool, optional): if true, tokens are fixed to have max_len. 

    Returns:
        list: at [0] a vcoabulary list at [1] the learned rules for merging at [2] the rules in csv format
    """
    
    text_list = tokenize_en(text)
    broken_words = [list(word)+["</w>"] for word in text_list]
    full_words = []
    for bword in broken_words:
        full_words+=bword
    vocabulary = list(set(full_words))
    merge_rules = {}
    merge_rules_csv = []
    fvocab = len(vocabulary)
    k=0
    npf = np.array(full_words,dtype="U20")
    for _ in trange(breaks-fvocab-2):
        merge_pair = extract_pairs(full_words)
        if merge_pair == ():
            break
        merge_rules[merge_pair[0]+" "+merge_pair[1]] = merge_pair[0]+merge_pair[1]
        merge_rules_csv.append([k,merge_pair[0]+" "+merge_pair[1]])
        k +=1
        vocabulary +=  [merge_pair[0]+merge_pair[1]]
        block = npf[:-1]+npf[1:]
        index = np.argwhere(block == merge_pair[0]+merge_pair[1])
        npf[index] = merge_pair[0]+merge_pair[1]
        npf = np.delete(npf,index+1)
        full_words = npf.tolist()
    
    return [vocabulary,merge_rules,merge_rules_csv]

def bpeTokenizer_forward(text:str,max_len:int, vocab:dict, rules:dict)-> list:
    """ Executes the byte pair encoding. returns the tokens and the
    Vocabulary from the tokenization process 

    Args:
        text (str): text to be processed 
        max_len (int): max length of tokens
        vocab (dict): dictionary of the BOW
        rules (dict): rules to merge 

    Returns:
        list: tokens 
    """
    text_list = tokenize_en(text)
    broken_words = [list(word)+["</w>"] for word in text_list]
    full_words = []
    for bword in broken_words:
        full_words+=bword
    npf = np.array(full_words,dtype="U20")
    for _, merge in enumerate(rules):
        atoms = np.array(merge.split(" "),dtype="U20")
        block = npf[:-1]+npf[1:]
        index = np.argwhere(block == atoms[0]+atoms[1])
        if len(index) != 0:
            npf[index] = atoms[0]+atoms[1]
            npf = np.delete(npf,index+1)
    index = np.argwhere(npf=="</w>")
    full_words = np.delete(npf,index).tolist()

    tokens = []
    for _, token in enumerate(full_words):
        if len(tokens) == max_len:
            break
        if token in vocab:
            tokens += [vocab[token]]
        else:
            tokens += [vocab["[UNK]"]]


    if len(tokens)<max_len:
        toadd = max_len-len(tokens)
        tokens += [vocab["</w>"]]*toadd
    else:
        tokens = tokens[:max_len]
    return tokens

def svm_tokens(text:str,max_len:int, vocab:dict, rules:dict, tokenized :bool = True):
    """Generates a vector with the word density of the text on the BoW set

    Args:
        text (str): text to be processed 
        max_len (int): max length of tokens
        vocab (dict): dictionary of the BOW
        rules (dict): rules to merge 
        tokenized (bool): Is the text tokenized

    Returns:
        to.Tensor: vector density 
    """
    if tokenized == False:
        tokens = np.array(bpeTokenizer_forward(text,max_len,vocab,rules))
    else:
        splittext  = text.split(" ")[:-1]
        tokens = np.array(splittext).astype(int)
    whitetok = BOW["</w>"]
    index = np.argwhere(tokens==whitetok)
    clear_tokens = np.delete(tokens,index)
    clen = len(clear_tokens)
    den_vector = to.zeros(BOWSIZE)
    for i in range(clen):
        den_vector[clear_tokens[i]] += 1
    den_vector /=clen
    return den_vector    
