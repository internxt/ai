import torch as to
from xai.src.rollout import RollOut
from xai.src.base import BERT, BERT_class
from xai.test.mocks import *

def test_rollout():
    embeddings = ["cos","alibi","abs", "rope"]
    for enb in embeddings:
        subject_aux = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, enb)

        subject = BERT_class(subject_aux, NCLAYERS, NCLASS)

        subject = RollOut(subject)

        out = subject.saliencies(INPUT_TOKENS, INPUT_ATTENTION)

        assert out.shape == to.Size([BATCH, LENGTH])
    