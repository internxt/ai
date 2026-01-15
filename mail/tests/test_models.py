from src.models import *
from .mocks import *


def test_relevancies():
    """Test the relevancies models"""
    subject = relevancies(LENGTH)
    output = subject(INPUT_EMBEDDED, INPUT_ATTENTION)
    batch, leng = output.shape
    assert batch == BATCH
    assert leng == LENGTH

    subject2 = antirelevancies()
    output2 = subject2(INPUT_EMBEDDED, INPUT_ATTENTION)
    batch2, leng2 = output2.shape
    assert batch2 == BATCH
    assert leng2 == LENGTH
    assert to.sum(to.abs(output2)) == 0


def test_spamdetectornaive():
    """Checks whether the model output shapes are valid"""
    subject1 = spamDetectorNaive(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="cos")
    subject2 = spamDetectorNaive(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="abs")
    subject3 = spamDetectorNaive(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="alibi")
    subject4 = spamDetectorNaive(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="rope")
    subject5 = spamDetectorNaive(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="cos",relevant=True)
    subject6 = spamDetectorNaive(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="abs",relevant=True)
    subject7 = spamDetectorNaive(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="alibi",relevant=True)
    subject8 = spamDetectorNaive(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="rope",relevant=True)

    output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
    output2 = subject2(INPUT_TOKENS, INPUT_ATTENTION)
    output3 = subject3(INPUT_TOKENS, INPUT_ATTENTION)
    output4 = subject4(INPUT_TOKENS, INPUT_ATTENTION)
    output5 = subject5(INPUT_TOKENS, INPUT_ATTENTION)
    output6 = subject6(INPUT_TOKENS, INPUT_ATTENTION)
    output7 = subject7(INPUT_TOKENS, INPUT_ATTENTION)
    output8 = subject8(INPUT_TOKENS, INPUT_ATTENTION)

    assert output1.shape == to.Size([BATCH, 2])
    assert output2.shape == to.Size([BATCH, 2])
    assert output3.shape == to.Size([BATCH, 2])
    assert output4.shape == to.Size([BATCH, 2])
    assert output5.shape == to.Size([BATCH, 2])
    assert output6.shape == to.Size([BATCH, 2])
    assert output7.shape == to.Size([BATCH, 2])
    assert output8.shape == to.Size([BATCH, 2])


def test_spamtransformer():
    """Checks whether the model output shapes are valid"""
    subject1 = spamTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="cos")
    subject2 = spamTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="abs")
    subject3 = spamTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="alibi")
    subject4 = spamTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="rope")

    output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
    output2 = subject2(INPUT_TOKENS, INPUT_ATTENTION)
    output3 = subject3(INPUT_TOKENS, INPUT_ATTENTION)
    output4 = subject4(INPUT_TOKENS, INPUT_ATTENTION)

    assert output1.shape == to.Size([BATCH, 2])
    assert output2.shape == to.Size([BATCH, 2])
    assert output3.shape == to.Size([BATCH, 2])
    assert output4.shape == to.Size([BATCH, 2])

def test_huggingface():
    """ Test the huggingFace models, pretrained and not pretrained"""
    subject1 = RobertaForSpamClassification(LENGTH, NLAYERS, 2, HIDDEN, HEADS, BOW_L,pretrain=False)
    subject2 = RobertaForSpamClassification(512, NLAYERS, 2, 768, pretrain=True)

    output1 = subject1(INPUT_TOKENS,INPUT_ATTENTION)
    output2 = subject2(INPUT_TOKENS_HF,INPUT_ATTENTION_HF)

    assert output1.shape == to.Size([BATCH, 2])
    assert output2.shape == to.Size([BATCH, 2])
