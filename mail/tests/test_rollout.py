from .mocks import *
from src.paper.rollout import *
from src.models import spamDetectorNaive
def test_rollout():
    model = spamDetectorNaive(NLAYERS, BOW_L, HIDDEN, HEADS, LENGTH,relevant=False)
    x = INPUT_TOKENS
    a = INPUT_ATTENTION
    attentions = model.get_attention(INPUT_TOKENS, INPUT_ATTENTION)
    print(attentions)
    output = rollout(x, a, model)
    print(output)

