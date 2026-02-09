from src.quantization import *
from src.models import spamDetectorNaive, spamDetectorNaiveFeatures
from .mocks import *

def test_spamnavquan():
    model = spamDetectorNaive(NLAYERS,BOW_L,HIDDEN,HEADS,LENGTH,posEnc="alibi")
    wrapped = spamDetectorNaiveFeatures(model)
    m = quantize_spamnav(wrapped, CONFIGFILE)
    inp = INPUT_TOKENS
    att = INPUT_ATTENTION
    output = m(inp,att) 
    assert output[0].shape == to.Size([BATCH, 2])
