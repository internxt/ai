import torch as to
DEVICE = "cuda" if to.cuda.is_available() else "cpu"
PUNCTUATION = ["!",",",".","?","¿","¡",";","/","%",":","[","]","(",")","_","\\","=","+","*","&","·","@","$","#","~"]
PUNCTUATIONR = ["-","^",">","<"]