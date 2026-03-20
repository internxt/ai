from src.models import *
from .mocks import *


def test_MHAttention():
    subject = MHAttention(HIDDEN, HEADS)
    result = subject(INPUT_EMBEDDED, INPUT_EMBEDDED, INPUT_EMBEDDED, INPUT_ATTENTION)
    bat, leng, dim = result.shape
    assert bat == BATCH
    assert leng == LENGTH
    assert dim == HIDDEN


def test_MHAttention_alibi():
    subject = MHAttention_Alibi(HIDDEN, HEADS, LENGTH)
    result = subject(INPUT_EMBEDDED, INPUT_EMBEDDED, INPUT_EMBEDDED, INPUT_ATTENTION)
    bat, leng, dim = result.shape
    assert bat == BATCH
    assert leng == LENGTH
    assert dim == HIDDEN


def test_MHAttention_rope():
    subject = MHAttention_RoPE(HIDDEN, HEADS, LENGTH)
    result = subject(INPUT_EMBEDDED, INPUT_EMBEDDED, INPUT_EMBEDDED, INPUT_ATTENTION)
    bat, leng, dim = result.shape
    assert bat == BATCH
    assert leng == LENGTH
    assert dim == HIDDEN
