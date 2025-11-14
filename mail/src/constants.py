import torch as to
DEVICE = "cuda:0" if to.cuda.is_available() else "cpu"
PUNCTUATION = ["!",",",".","?","¿","¡",";","/","%",":","[","]","(",")","_","\\","=","+","*","&","·","@","$","#","~"]
PUNCTUATIONR = ["-","^",">","<"]
APOSTROPHES = ["'s","'es","'d","'est","'ed","'nt","'ll","'t","'n","'st"]
print("USING DEVICE: ", DEVICE)