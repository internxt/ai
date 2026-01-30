import numpy as np
from collections import Counter
import string
import regex
from tqdm import trange
from tokenizers import ByteLevelBPETokenizer
from .constants import PUNCTUATION

def is_emoji(s):
    return bool(regex.fullmatch(r'\p{Emoji}+', s))

def remove_control_chars(stri: str) -> str:
    """Removes non printable strings

    Args:
        stri (str): string to be modified

    Returns:
        str: modified string
    """
    return"".join(cha for cha in stri if ord(cha) >= 128 or cha in string.printable)


def normalize(text: str) -> list:
    """A simple tokenizer that removes numbers and separates words,
    returns a list with all relevants words from the text in lowcase

    Args:
        text (str): input text string

    Returns:
        list: list of words
    """
    text = remove_control_chars(text)
    
    text = text.lower()
    text = text.replace("\n", " ")
    text = text.replace("\"", "")
    for i in range(10):
        text = text.replace(str(i), " " + str(i) + " ")
    for punct in PUNCTUATION:
        text = text.replace(punct, " " + punct + " ")
    text = " ".join(text.split())
    textlist = text.split(" ")
    return textlist


def extract_pairs(full_words: list) -> dict:
    """From a list of broken words, returns all the possible
    pairs of words and their number of appeareances

    Args:
        broken_words (list): list of broken works

    Returns:
        dict: dictionary with pairs and their frequency
    """
    couple = ()
    counts = Counter(zip(full_words[:-1], full_words[1:]))
    cont = True
    sortedcount = counts.most_common()
    i = 0
    while cont and i < len(sortedcount):
        ccouple = sortedcount[i][0]
        if "</w>" not in ccouple[1] and "</w>" not in ccouple[0]:
            cont = False
            couple = ccouple
        i += 1
    return couple


def bpeTokenizer_train(text: str, breaks: int = 25) -> list:
    """Executes the byte pair encoding. returns the tokens and the
    Vocabulary from the tokenization process

    Args:
        text (str): text to be processed
        breaks (int): max length of tokens

    Returns:
        list: at [0] a vocabulary list at [1] the learned rules for merging at [2] the rules in csv format
    """
    text_list = normalize(text)
    broken_words = [list(word) + ["</w>"] for word in text_list]
    for i ,_ in enumerate(broken_words):
        if is_emoji(broken_words[i]):
            broken_words[i] = "<emoji>"
    full_words = []
    
    for bword in broken_words:
        full_words += bword
    vocabulary = list(set(full_words))
    merge_rules_csv = []
    fvocab = len(vocabulary)
    k = 0
    npf = np.array(full_words, dtype="U20")
    for _ in trange(breaks - fvocab - 6):
        merge_pair = extract_pairs(full_words)
        if merge_pair == ():
            break
        k += 1
        merge_rules_csv.append([merge_pair[0], merge_pair[1]])
        vocabulary += [merge_pair[0] + merge_pair[1]]
        block = npf[:-1] + npf[1:]
        index = np.argwhere(block == merge_pair[0] + merge_pair[1])
        npf[index] = merge_pair[0] + merge_pair[1]
        npf = np.delete(npf, index + 1)
        full_words = npf.tolist()
    vocabulary.remove("</w>")
    return [vocabulary, merge_rules_csv]


def bpeTokenizer_forward(text: str, max_len: int, vocab: dict, rules: list) -> list:
    """Executes the byte pair encoding. returns the tokens and the
    Vocabulary from the tokenization process

    Args:
        text (str): text to be processed
        max_len (int): max length of tokens
        vocab (dict): dictionary of the BOW
        rules (dict): rules to merge

    Returns:
        list: tokens
    """
    text_list = normalize(text)
    broken_words = [list(word) + ["</w>"] for word in text_list]
    for i ,_ in enumerate(broken_words):
        if is_emoji(broken_words[i]):
            broken_words[i] = "<emoji>"
    full_words = []
    full_words = []
    for bword in broken_words:
        full_words += bword
    npf = np.array(full_words, dtype="U20")
    for _, merge in enumerate(rules):
        atoms = np.array(merge.split(" "), dtype="U20")
        block = npf[:-1] + npf[1:]
        index = np.argwhere(block == atoms[0] + atoms[1])
        if len(index) != 0:
            npf[index] = atoms[0] + atoms[1]
            npf = np.delete(npf, index + 1)
    index = np.argwhere(npf == "</w>")
    full_words = np.delete(npf, index).tolist()

    tokens = [vocab["<s>"]]
    for _, token in enumerate(full_words):
        if len(tokens) == max_len:
            break
        if token in vocab:
            tokens += [vocab[token]]
        else:
            tokens += [vocab["<unk>"]]

    if len(tokens) < max_len:
        tokens += [vocab["</s>"]]

    if len(tokens) < max_len:
        toadd = max_len - len(tokens)
        tokens += [vocab["<pad>"]] * toadd
    else:
        tokens = tokens[:max_len]
    return tokens


def train_huggingFace_token(training_file: str, output_dir: str, size: int):
    """Train a huffingFace tokenizer

    Args:
        training_file (str): input .txt file, each row should be a document
        output_dir (str): dir where the merges and vocab will be saved
        size (int): size of vocab
    """
    tokenizer = ByteLevelBPETokenizer()

    tokenizer.train(
        files=[training_file],
        vocab_size=size,
        min_frequency=2,
        special_tokens=[
            "<s>",
            "<pad>",
            "</s>",
            "<unk>",
            "<mask>",
        ],
    )
    tokenizer.save_model(output_dir)
