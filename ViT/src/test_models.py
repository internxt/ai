import torch as to
from torch.utils.data import DataLoader

from vit_models import *
from vit_dataloader import sixteenDL
from test_mocks import *

HEIGHT=512
WIDTH=HEIGHT
DIVISION=16
BATCH=10
HIDDEN = 256
HEADS = 4
LAYERS = 2
CLASSES = 10
LANGUAGESIZE = 7000
datamanager = sixteenDL("data/images/test_dataloader.csv", HEIGHT, DIVISION)
PATCHES =  datamanager.npatches
loader = DataLoader(datamanager,batch_size=BATCH)
INPUT = next(iter(loader))
INPUT2 = to.randint(0,LANGUAGESIZE,[BATCH,PATCHES]).long()

def test_relevancies():
    """ Test to check the expected dimensions of the model relevancies
    """
    subject = relevancies(PATCHES,HIDDEN)
    output = subject(INPUT[0])
    assert output.shape[0] == BATCH
    assert output.shape[1] == PATCHES
    assert to.sum(output >= 0) == BATCH*PATCHES
    assert to.sum(output <= 1) == BATCH*PATCHES


def test_visualEmbedding():
    """ Test to check the expected dimensions of the model visualEmbedding
    """
    subject = visualEmbedding(PATCHES,DIVISION,4,HIDDEN)
    output = subject(INPUT[0])
    assert output.shape[0] == BATCH
    assert output.shape[1] == PATCHES
    assert output.shape[2] == HIDDEN

    relev =  subject.get_saliencies(INPUT[0])
    assert relev.shape[0] == BATCH
    assert relev.shape[1] == PATCHES
    assert to.sum(relev >= 0) == BATCH*PATCHES
    assert to.sum(relev <= 1) == BATCH*PATCHES

def test_languageEmbedding():
    """ Test to check the expected dimensions of the model visualEmbedding
    """
    subject = languageEmbedding(LANGUAGESIZE,PATCHES,HIDDEN)
    output = subject(INPUT2)
    assert output.shape[0] == BATCH
    assert output.shape[1] == PATCHES
    assert output.shape[2] == HIDDEN

    relev =  subject.get_saliencies(INPUT2)
    assert relev.shape[0] == BATCH
    assert relev.shape[1] == PATCHES
    assert to.sum(relev >= 0) == BATCH*PATCHES
    assert to.sum(relev <= 1) == BATCH*PATCHES

def test_feedForward():
    """ Test the behaviour of feedForward, checks the output shape
    """
    subject = feedForward(HIDDEN)
    embeddder = visualEmbedding(PATCHES,DIVISION,4,HIDDEN)
    embedded_input = embeddder(INPUT[0])
    output = subject(embedded_input)
    assert output.shape[0] == BATCH
    assert output.shape[1] == PATCHES
    assert output.shape[2] == HIDDEN

def test_tranEncoderx1():
    """Test the behaviour of the tranEncoderx1, checks the output shape
    """
    subject = tranEncoderx1(HIDDEN,HEADS)
    subject_prob = tranEncoderx1(HIDDEN,HEADS,True)
    embeddder = visualEmbedding(PATCHES,DIVISION,4,HIDDEN)
    embedded_input = embeddder(INPUT[0])
    output = subject(embedded_input)
    output_prob = subject_prob(embedded_input)
    assert output.shape[0] == BATCH
    assert output.shape[1] == PATCHES
    assert output.shape[2] == HIDDEN

    assert output_prob.shape[0] == BATCH
    assert output_prob.shape[1] == PATCHES
    assert output_prob.shape[2] == HIDDEN

def test_tranDecoderx1():
    """Test the behaviour of the tranDecoderx1, checks the output shape
    """
    subject = tranDecoderx1(HIDDEN,HEADS)
    subject_prob = tranDecoderx1(HIDDEN,HEADS,True)
    embedder_visual = visualEmbedding(PATCHES,DIVISION,4,HIDDEN)
    embedder_text = languageEmbedding(LANGUAGESIZE,PATCHES,HIDDEN)
    embedded_input = embedder_visual(INPUT[0])
    embedded_input2 = embedder_text(INPUT2)
    output = subject(embedded_input,embedded_input2)
    output_prob = subject_prob(embedded_input,embedded_input2)
    assert output.shape[0] == BATCH
    assert output.shape[1] == PATCHES
    assert output.shape[2] == HIDDEN

    assert output_prob.shape[0] == BATCH
    assert output_prob.shape[1] == PATCHES
    assert output_prob.shape[2] == HIDDEN

def test_ViT():
    """Test the behaviour of the ViT, checks the output shape
    """
    subject = ViT(LAYERS,PATCHES,DIVISION,4,HIDDEN,HEADS)
    subject_bool = ViT(LAYERS,PATCHES,DIVISION,4,HIDDEN,HEADS)
    output = subject(INPUT[0],INPUT2)
    output_bool = subject_bool(INPUT[0],INPUT2)
    assert output.shape[0] == BATCH
    assert output.shape[1] == PATCHES
    assert output.shape[2] == HIDDEN

    assert output_bool.shape[0] == BATCH
    assert output_bool.shape[1] == PATCHES
    assert output_bool.shape[2] == HIDDEN

def test_VIT_BERT():
    """Test the behaviour of the ViT_BERT, checks the output shape
    """
    subject = ViT_BERT(LAYERS,PATCHES,DIVISION,4,HIDDEN,HEADS)
    subject_bool = ViT_BERT(LAYERS,PATCHES,DIVISION,4,HIDDEN,HEADS,True)
    output = subject(INPUT[0])
    output_bool = subject_bool(INPUT[0])
    assert output.shape[0] == BATCH
    assert output.shape[1] == PATCHES
    assert output.shape[2] == HIDDEN

    assert output_bool.shape[0] == BATCH
    assert output_bool.shape[1] == PATCHES
    assert output_bool.shape[2] == HIDDEN

def test_ViTClassifier():
    """Test the behaviour of the ViT_BERTclass, checks the output shape
    """
    subject = ViT_BERTclass(LAYERS,HEADS,PATCHES,DIVISION,4,HIDDEN,CLASSES)
    output = subject(INPUT[0])

    assert output.shape[0] == BATCH
    assert output.shape[1] == CLASSES
