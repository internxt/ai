#%%
import torch as to
from torch import nn
import torchvision as tv
from torchvision.io import ImageReadMode

def encode_image_as_in_stream(test_image_path : str)->to.Tensor:
    """Transform an RGBA image into a one dimension array as it is done in the
    browser to emulate the input for the model. The browser sends packets of pixels
    as [R11,G11,B11,A11,R12,G12,B12,A12,...]

    Args:
        test_image_path (str): path of the image to be transformed

    Returns:
        to.Tensor: one dimensional vector with the image 
    """
    x = tv.io.read_image(test_image_path,ImageReadMode.RGB_ALPHA)
    x = x.permute(2,1,0)
    return x.flatten()

def test_encodeImageAsInStream():
    """ Creates the image from the stream in a loop and vectorial way
    checks if the recosntruction matches the original figure
    """
    path = '../figures/rat.png'
    x_test = encode_image_as_in_stream(path)
    assert len(x_test.shape) == 1
    x_original = tv.io.read_image(path,ImageReadMode.RGBA)
    height = x_original.shape[1]
    width = x_original.shape[2]
    reconstruct = to.zeros([4,height,width])
    for i in range(width):
        for j in range(height):
            for k in range(4):
                reconstruct[k,j,i] = x_test[i*4*height+j*4+k]
    assert to.sum(to.abs(reconstruct-x_original)) == 0
    reconstruct2 = x_test.reshape([width,height,4])
    reconstruct2 = reconstruct2.permute(2,1,0)
    assert to.sum(to.abs(reconstruct2-x_original)) == 0
