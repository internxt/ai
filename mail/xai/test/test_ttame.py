import torch as to
from paper.src.TTAME import TTAME, TTAMELoss, TTAMETrainWrapp
from paper.src.base import BERT, BERT_class
from paper.test.mocks import *


def test_ttame_train():
    
    subject_aux1 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "cos")
    subject_aux2 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "alibi")
    subject_aux3 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "abs")
    subject_aux4 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "rope")

    subject1 = BERT_class(subject_aux1, NCLAYERS, NCLASS)
    subject2 = BERT_class(subject_aux2, NCLAYERS, NCLASS)
    subject3 = BERT_class(subject_aux3, NCLAYERS, NCLASS)
    subject4 = BERT_class(subject_aux4, NCLAYERS, NCLASS)

    tt1 = TTAMETrainWrapp(subject1)
    tt2 = TTAMETrainWrapp(subject2)
    tt3 = TTAMETrainWrapp(subject3)
    tt4 = TTAMETrainWrapp(subject4)

    s1 = tt1(INPUT_TOKENS, INPUT_ATTENTION)
    s2 = tt2(INPUT_TOKENS, INPUT_ATTENTION)
    s3 = tt3(INPUT_TOKENS, INPUT_ATTENTION)
    s4 = tt4(INPUT_TOKENS, INPUT_ATTENTION)

    assert s1[0].shape == to.Size([BATCH, NCLASS, LENGTH])
    assert s2[0].shape == to.Size([BATCH, NCLASS, LENGTH])
    assert s3[0].shape == to.Size([BATCH, NCLASS, LENGTH])
    assert s4[0].shape == to.Size([BATCH, NCLASS, LENGTH])

    assert s1[1].shape == to.Size([BATCH, NCLASS])
    assert s2[1].shape == to.Size([BATCH, NCLASS])
    assert s3[1].shape == to.Size([BATCH, NCLASS])
    assert s4[1].shape == to.Size([BATCH, NCLASS])

    assert s1[2].shape == to.Size([BATCH, NCLASS])
    assert s2[2].shape == to.Size([BATCH, NCLASS])
    assert s3[2].shape == to.Size([BATCH, NCLASS])
    assert s4[2].shape == to.Size([BATCH, NCLASS])


def test_ttame_loss():
    loss = TTAMELoss()

    subject_aux1 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "cos")
    subject_aux2 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "alibi")
    subject_aux3 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "abs")
    subject_aux4 = BERT(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "rope")

    subject1 = BERT_class(subject_aux1, NCLAYERS, NCLASS)
    subject2 = BERT_class(subject_aux2, NCLAYERS, NCLASS)
    subject3 = BERT_class(subject_aux3, NCLAYERS, NCLASS)
    subject4 = BERT_class(subject_aux4, NCLAYERS, NCLASS)

    tt1 = TTAMETrainWrapp(subject1)
    tt2 = TTAMETrainWrapp(subject2)
    tt3 = TTAMETrainWrapp(subject3)
    tt4 = TTAMETrainWrapp(subject4)

    s1 = tt1(INPUT_TOKENS, INPUT_ATTENTION)
    s2 = tt2(INPUT_TOKENS, INPUT_ATTENTION)
    s3 = tt3(INPUT_TOKENS, INPUT_ATTENTION)
    s4 = tt4(INPUT_TOKENS, INPUT_ATTENTION)

    l1 = loss(*s1)
    l2 = loss(*s2)
    l3 = loss(*s3)
    l4 = loss(*s4)

    assert l1 > 0
    assert l2 > 0
    assert l3 > 0
    assert l4 > 0
