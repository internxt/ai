import torch as to
from xai.src.AtMan import AtMan
from xai.src.base import BERT, BERT_class
from xai.test.mocks import *

def test_atman():
    encodings = ["alibi", "cos", "rope", "abs"]
    for enc in encodings:
        aux_model = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc=enc)
        model = BERT_class(aux_model, NCLAYERS, NCLASS)
        subject = AtMan(model)
        r = subject.saliencies(INPUT_TOKENS,INPUT_ATTENTION, TARGET)

        assert r.shape == to.Size([BATCH,LENGTH])
