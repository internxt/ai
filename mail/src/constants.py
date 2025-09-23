import os
import json
import torch as to
DEVICE = "cuda:0" if to.cuda.is_available() else "cpu"
try:
    BOWPATH = os.environ("BOWPATH")
except:
    BOWPATH = "/your/path/to/vocab.json"
try:
    BOWRULESPATH = os.environ("BOWRULESPATH")
except:
    BOWRULESPATH = "/your/path/to/vocab/rules.json"
try:
    with open(BOWPATH, 'r') as openfile:
        json_object = json.load(openfile)
        BOW = json_object
        BOWSIZE = len(list(BOW))
except:
    BOW = {}
    BOWSIZE = 0
try:
    with open(BOWRULESPATH, 'r') as openfile:
        json_object = json.load(openfile)
        BOWRULES = json_object
except:
    BOWRULES = {}
PUNCTUATION = ["!",",",".","?","¿","¡","-",";","/","%",":","[","]","(",")","^","_","\\",">","<","=","+","*","&","·","@","$","#","~"]
APOSTROPHES = ["'s","'es","'d","'est","'ed","'nt","'ll","'t","'n","'st"]
