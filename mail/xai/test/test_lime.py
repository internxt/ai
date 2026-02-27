import torch as to
from xai.src.LIME import LIME
from xai.src.base import BERT, BERT_class
from xai.test.mocks import *

def test_lime():
    encodings = ["alibi", "cos", "rope", "abs"]
    for enc in encodings:
        aux_model = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc=enc)
        model = BERT_class(aux_model, NCLAYERS, NCLASS)
        lim = LIME(model)
        sal = lim.saliencies(INPUT_TOKENS, INPUT_ATTENTION)
        assert sal.shape == to.Size([BATCH,NCLASS,LENGTH])

    
