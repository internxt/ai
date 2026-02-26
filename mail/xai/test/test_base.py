import torch as to
from paper.src.base import BERT_class, BERT
from paper.test.mocks import *


def test_base():
    subject_aux1 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "cos")
    subject_aux2 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "alibi")
    subject_aux3 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "abs")
    subject_aux4 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "rope")

    subject1 = BERT_class(subject_aux1, NCLAYERS, NCLASS)
    subject2 = BERT_class(subject_aux2, NCLAYERS, NCLASS)
    subject3 = BERT_class(subject_aux3, NCLAYERS, NCLASS)
    subject4 = BERT_class(subject_aux4, NCLAYERS, NCLASS)

    r1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
    r2 = subject2(INPUT_TOKENS, INPUT_ATTENTION)
    r3 = subject3(INPUT_TOKENS, INPUT_ATTENTION)
    r4 = subject4(INPUT_TOKENS, INPUT_ATTENTION)

    assert r1.shape == to.Size([BATCH, 2])
    assert r2.shape == to.Size([BATCH, 2])
    assert r3.shape == to.Size([BATCH, 2])
    assert r4.shape == to.Size([BATCH, 2])

    fm1 = subject1.get_feature_maps(INPUT_TOKENS, INPUT_ATTENTION)
    fm2 = subject2.get_feature_maps(INPUT_TOKENS, INPUT_ATTENTION)
    fm3 = subject3.get_feature_maps(INPUT_TOKENS, INPUT_ATTENTION)
    fm4 = subject4.get_feature_maps(INPUT_TOKENS, INPUT_ATTENTION)

    assert fm1.shape == to.Size([NLAYERS, BATCH, LENGTH, HIDDEN])
    assert fm2.shape == to.Size([NLAYERS, BATCH, LENGTH, HIDDEN])
    assert fm3.shape == to.Size([NLAYERS, BATCH, LENGTH, HIDDEN])
    assert fm4.shape == to.Size([NLAYERS, BATCH, LENGTH, HIDDEN])

    att1 = subject1.get_attention(INPUT_TOKENS, INPUT_ATTENTION)
    att2 = subject2.get_attention(INPUT_TOKENS, INPUT_ATTENTION)
    att3 = subject3.get_attention(INPUT_TOKENS, INPUT_ATTENTION)
    att4 = subject4.get_attention(INPUT_TOKENS, INPUT_ATTENTION)

    assert att1.shape == to.Size([NLAYERS, BATCH, HEADS, LENGTH, LENGTH])
    assert att2.shape == to.Size([NLAYERS, BATCH, HEADS, LENGTH, LENGTH])
    assert att3.shape == to.Size([NLAYERS, BATCH, HEADS, LENGTH, LENGTH])
    assert att4.shape == to.Size([NLAYERS, BATCH, HEADS, LENGTH, LENGTH])

    patt1 = subject1.get_pre_attention(INPUT_TOKENS, INPUT_ATTENTION)
    patt2 = subject2.get_pre_attention(INPUT_TOKENS, INPUT_ATTENTION)
    patt3 = subject3.get_pre_attention(INPUT_TOKENS, INPUT_ATTENTION)
    patt4 = subject4.get_pre_attention(INPUT_TOKENS, INPUT_ATTENTION)

    assert patt1.shape == to.Size([NLAYERS, BATCH, HEADS, LENGTH, LENGTH])
    assert patt2.shape == to.Size([NLAYERS, BATCH, HEADS, LENGTH, LENGTH])
    assert patt3.shape == to.Size([NLAYERS, BATCH, HEADS, LENGTH, LENGTH])
    assert patt4.shape == to.Size([NLAYERS, BATCH, HEADS, LENGTH, LENGTH])


