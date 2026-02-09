import torch as to
from src.pydanticmodels import *
from src.utils import loadJSON

BATCH = 2
HIDDEN = 256
LENGTH = 64
BOW_L = 1000
NLAYERS = 2
HEADS = 16


INPUT_TOKENS = to.randint(0,BOW_L,[BATCH,LENGTH])
INPUT_TOKENS_HF = to.randint(0,BOW_L,[BATCH,512])
INPUT_ATTENTION = to.zeros([BATCH,LENGTH])
INPUT_ATTENTION_HF = to.zeros([BATCH,512])
INPUT_ATTENTION[:,50:] = -1e10
INPUT_EMBEDDED = to.rand([BATCH,LENGTH,HIDDEN])
INPUT_EMBEDDED_HF = to.rand([BATCH,LENGTH,768])

configjson = loadJSON("/home/esteban/Documentos/CDTI/code/ai/mail/tests/data/config_mock.json")
CONFIGFILE = configall(**configjson)
CONFIGFILE.hidden_dim = HIDDEN
CONFIGFILE.length = LENGTH
CONFIGFILE.nlayers = NLAYERS
CONFIGFILE.number_heads = HEADS
