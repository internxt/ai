import torch as to
from xai.src.TTAME import TTAME, TTAMELoss, TTAMETrainWrapp
from xai.src.base import BERT, BERT_class
from xai.test.mocks import *


def test_ttame_train():
    embeddings = ["cos","alibi","abs", "rope"]
    for en in embeddings:
        subject_aux = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, en)
        subject = BERT_class(subject_aux, NCLAYERS, NCLASS)
        tt = TTAMETrainWrapp(subject)
        s = tt(INPUT_TOKENS, INPUT_ATTENTION)
        assert s[0].shape == to.Size([BATCH, NCLASS, LENGTH])
        assert s[1].shape == to.Size([BATCH, NCLASS])
        assert s[2].shape == to.Size([BATCH, NCLASS])


def test_ttame_loss():
    loss = TTAMELoss()
    embeddings = ["cos","alibi","abs", "rope"]
    for en in embeddings:
        subject_aux = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, en)
        subject = BERT_class(subject_aux, NCLAYERS, NCLASS)
        tt = TTAMETrainWrapp(subject)
        s = tt(INPUT_TOKENS, INPUT_ATTENTION)
        ls = loss(*s)
        assert ls > 0

