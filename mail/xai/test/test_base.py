import torch as to
from xai.src.base import BERT_class, BERT
from xai.test.mocks import *


def test_base():
    encodings = ["alibi", "cos", "rope", "abs"]
    for enc in encodings:
        subject_aux1 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, enc)
        subject1 = BERT_class(subject_aux1, NCLAYERS, NCLASS)
        r1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
        assert r1.shape == to.Size([BATCH, NCLASS])
        fm1 = subject1.get_feature_maps(INPUT_TOKENS, INPUT_ATTENTION)
        assert fm1.shape == to.Size([NLAYERS, BATCH, LENGTH, HIDDEN])
        att1 = subject1.get_attention(INPUT_TOKENS, INPUT_ATTENTION)
        assert att1.shape == to.Size([NLAYERS, BATCH, HEADS, LENGTH, LENGTH])
        patt1 = subject1.get_pre_attention(INPUT_TOKENS, INPUT_ATTENTION)
        assert patt1.shape == to.Size([NLAYERS, BATCH, HEADS, LENGTH, LENGTH])
