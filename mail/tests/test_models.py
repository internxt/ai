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
    encodings =  ["cos","abs","alibi","rope"]
    relevants = [True, False]
    for enb in encodings:
        for rel in relevants:
            subject1 = spamDetectorNaive(
                NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc=enb, relevant=rel
            )
            output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
            assert output1.shape == to.Size([BATCH, 2])



def test_spamtransformer():
    """Checks whether the model output shapes are valid"""
    encodings =  ["cos","abs","alibi","rope"]
    for enb in encodings:
        subject1 = spamTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc=enb)
        output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
        assert output1.shape == to.Size([BATCH, 2])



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
    encodings =  ["cos","abs","alibi","rope"]
    for enb in encodings:
        subject1 = HRM(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc=enb)
        output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
        assert output1.shape == to.Size([BATCH, 2])


def test_torchtr():
    """Test the torch transformer model"""
    subject = spamDetector(NLAYERS, LENGTH, HIDDEN, HEADS, BOW_L)

    output = subject(INPUT_TOKENS)
    assert output.shape == to.Size([BATCH, 2])


def test_premodelsNaive():
    """Test the models used for pte-training"""
    encodings =  ["cos","abs","alibi","rope"]
    relevants = [True, False]
    for enb in encodings:
        for rel in relevants:
            subject1 = preEncoderNaive(
                NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, enb, relevant=rel
            )
            output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
            assert output1.shape == to.Size([BATCH, LENGTH, BOW_L])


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
    encodings =  ["cos","abs","alibi","rope"]
    relevants = [True, False]
    for enb in encodings:
        for rel in relevants:
            subject1 = preTransformer(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, enb, rel)
            output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
            assert output1.shape == to.Size([BATCH, LENGTH, BOW_L])


def test_spamnavfeatures():
    encodings =  ["cos","abs","alibi","rope"]
    relevants = [True, False]
    for enb in encodings:
        for rel in relevants:
            parent1 = spamDetectorNaive(
                NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH, posEnc=enb, relevant=rel
            )
            subject1 = spamDetectorNaiveFeatures(parent1)
            output1 = subject1(INPUT_TOKENS, INPUT_ATTENTION)
            assert output1[0].shape == to.Size([BATCH, 2])
            assert output1[1].shape == to.Size([BATCH, LENGTH])


