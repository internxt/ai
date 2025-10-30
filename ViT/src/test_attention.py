import torch as to
from .vit_attention import *
from .test_mocks import *

def test_sdpa_attention():
    subject = SDPAttention()
    sample = EMBEDDED_input_generator(10,256,512,4)
    output = subject.forward(sample,sample,sample,512)
    output_shape = output.shape
    assert output_shape[0] == 10

    

    
