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
    subject1 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="cos", relevant=False
    )
    subject2 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="abs", relevant=False
    )
    subject3 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="alibi", relevant=False
    )
    subject4 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="rope", relevant=False
    )
    subject5 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="cos", relevant=True
    )
    subject6 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="abs", relevant=True
    )
    subject7 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="alibi", relevant=True
    )
    subject8 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="rope", relevant=True
    )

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
    """Test the huggingFace models, pretrained and not pretrained"""
    subject1 = RobertaForSpamClassification(
        LENGTH, NLAYERS, 2, HIDDEN, HEADS, BOW_L, pretrain=False
    )
    subject2 = RobertaForSpamClassification(512, NLAYERS, 2, 768, pretrain=True)

    output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
    output2 = subject2(INPUT_TOKENS_HF, INPUT_ATTENTION_HF)

    assert output1.shape == to.Size([BATCH, 2])
    assert output2.shape == to.Size([BATCH, 2])


def test_HRM():
    """Test the HRM model"""
    subject1 = HRM(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="cos")
    subject2 = HRM(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="abs")
    subject3 = HRM(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="alibi")
    subject4 = HRM(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="rope")

    output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
    output2 = subject2(INPUT_TOKENS, INPUT_ATTENTION)
    output3 = subject3(INPUT_TOKENS, INPUT_ATTENTION)
    output4 = subject4(INPUT_TOKENS, INPUT_ATTENTION)

    assert output1.shape == to.Size([BATCH, 2])
    assert output2.shape == to.Size([BATCH, 2])
    assert output3.shape == to.Size([BATCH, 2])
    assert output4.shape == to.Size([BATCH, 2])


def test_torchtr():
    """Test the torch transformer model"""
    subject = spamDetector(NLAYERS, LENGTH, HIDDEN, HEADS, BOW_L)

    output = subject(INPUT_TOKENS)
    assert output.shape == to.Size([BATCH, 2])


def test_premodelsNaive():
    """Test the models used for pte-training"""
    subject1 = preEncoderNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "cos", relevant=True
    )
    subject2 = preEncoderNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "abs", relevant=True
    )
    subject3 = preEncoderNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "alibi", relevant=True
    )
    subject4 = preEncoderNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "rope", relevant=True
    )
    subject5 = preEncoderNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "cos", relevant=False
    )
    subject6 = preEncoderNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "abs", relevant=False
    )
    subject7 = preEncoderNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "alibi", relevant=False
    )
    subject8 = preEncoderNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "rope", relevant=False
    )
    output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
    output2 = subject2(INPUT_TOKENS, INPUT_ATTENTION)
    output3 = subject3(INPUT_TOKENS, INPUT_ATTENTION)
    output4 = subject4(INPUT_TOKENS, INPUT_ATTENTION)
    output5 = subject5(INPUT_TOKENS, INPUT_ATTENTION)
    output6 = subject6(INPUT_TOKENS, INPUT_ATTENTION)
    output7 = subject7(INPUT_TOKENS, INPUT_ATTENTION)
    output8 = subject8(INPUT_TOKENS, INPUT_ATTENTION)

    assert output1.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output2.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output3.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output4.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output5.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output6.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output7.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output8.shape == to.Size([BATCH, LENGTH, BOW_L])


def test_premodelsTransformer():
    """Test the models used for pte-training"""

    subject1 = preEncoder(NLAYERS, BOW_L, HIDDEN, HEADS)
    output1 = subject1(INPUT_TOKENS)

    assert output1.shape == to.Size([BATCH, LENGTH, BOW_L])


def test_prehuggignFace():
    """Test huggingface pretrain model"""

    subject1 = preRobertaForSpamClassification(LENGTH, NLAYERS, HIDDEN, HEADS, BOW_L)
    output1 = subject1(INPUT_TOKENS_HF, INPUT_ATTENTION_HF)

    assert output1.shape == to.Size([BATCH, 512, BOW_L])


def test_torchpretr():
    """Test pretrainer model for torch predefined model"""

    subject1 = preTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "cos", True)
    subject2 = preTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "abs", True)
    subject3 = preTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "alibi", True)
    subject4 = preTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "rope", True)
    subject5 = preTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "cos", False)
    subject6 = preTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "abs", False)
    subject7 = preTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "alibi", False)
    subject8 = preTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, "rope", False)

    output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
    output2 = subject2(INPUT_TOKENS, INPUT_ATTENTION)
    output3 = subject3(INPUT_TOKENS, INPUT_ATTENTION)
    output4 = subject4(INPUT_TOKENS, INPUT_ATTENTION)
    output5 = subject5(INPUT_TOKENS, INPUT_ATTENTION)
    output6 = subject6(INPUT_TOKENS, INPUT_ATTENTION)
    output7 = subject7(INPUT_TOKENS, INPUT_ATTENTION)
    output8 = subject8(INPUT_TOKENS, INPUT_ATTENTION)

    assert output1.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output2.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output3.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output4.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output5.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output6.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output7.shape == to.Size([BATCH, LENGTH, BOW_L])
    assert output8.shape == to.Size([BATCH, LENGTH, BOW_L])

def test_spamnavfeatures():

    parent1 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="cos", relevant=True
    )
    parent2 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="abs", relevant=True
    )
    parent3 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="alibi", relevant=True
    )
    parent4 = spamDetectorNaive(
        NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc="rope", relevant=True
    )

    subject1 = spamDetectorNaiveFeatures(parent1)
    subject2 = spamDetectorNaiveFeatures(parent2)
    subject3 = spamDetectorNaiveFeatures(parent3)
    subject4 = spamDetectorNaiveFeatures(parent4)

    output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
    output2 = subject2(INPUT_TOKENS, INPUT_ATTENTION)
    output3 = subject3(INPUT_TOKENS, INPUT_ATTENTION)
    output4 = subject4(INPUT_TOKENS, INPUT_ATTENTION)

    assert output1[0].shape == to.Size([BATCH, 2])
    assert output2[0].shape == to.Size([BATCH, 2])
    assert output3[0].shape == to.Size([BATCH, 2])
    assert output4[0].shape == to.Size([BATCH, 2])

    assert output1[1].shape == to.Size([BATCH, LENGTH])
    assert output2[1].shape == to.Size([BATCH, LENGTH])
    assert output3[1].shape == to.Size([BATCH, LENGTH])
    assert output4[1].shape == to.Size([BATCH, LENGTH])

