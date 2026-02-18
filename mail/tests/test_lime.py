from src.models import spamDetectorNaive
from src.pydanticmodels import LIMEpy
from mail.src.paper.LIME import lime_bert
from .mocks import *


def test_lime():
    """ 
    Lets check that LIME returns a vector with the weights of each input 
    """
    model = spamDetectorNaive(NLAYERS, BOW_L, HIDDEN , HEADS, LENGTH ,2, posEnc="alibi")
    config_lime = LIMEpy( device="cuda", length = LENGTH, niteration=10)
    xinput = to.randint(0,BOW_L,[LENGTH])
    attention = to.zeros(LENGTH)
    weight = lime_bert(xinput, attention, model, config_lime)
    assert weight.shape == to.Size([2,LENGTH])
