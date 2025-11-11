import torch as to
import matplotlib.pyplot as plt
import torchvision as tv
from torchvision.io import ImageReadMode

 #This method is very slow since it uses a double for, a 'tensorial' solution must be found
def cut_image(image: to.Tensor, division: int =16, flatten: bool = False)-> to.Tensor:
    """Cuts image in equal size batches, if input is [C,H,W], the output
    will have dimension [npatches,C,partion,division]

    Args:
        image (to.Tensor): Image in torch.Tensor form
        division (int): Size of each cut 

    Returns:
        to.Tensor: Fragmented image
    """
    channels, height, width = image.shape
    width_remainder = width%division
    height_remainder = height%division
    padded_image = 255*to.ones([channels,height+height_remainder,width+width_remainder])
    padded_image[:,:height,:width] = image
    nwidth = (width+width_remainder)//division
    nheight = (height+height_remainder)//division
    npatches = nwidth*nheight
    nimage = to.zeros([npatches,channels,division,division])
    for i in range(nwidth):
        for j in range(nheight):
            nimage[i+nwidth*j] = padded_image[:,j*division:(j+1)*division,i*division:(i+1)*division]
    if flatten:
        nimage = nimage.reshape(npatches,int(channels*division**2))
    return nimage 

def pos_encode(partitions:int ,hidden:int):
    """ Creates the positional encoding required by the transformer

    Args:
        length (int): lenght of the input sequence
        hidden (int): model hidden dimension

    Returns:
        to.Tensor: Positional embedding
    """
    position = to.arange(1,partitions+1,1)
    positionalEnbedding= to.stack([to.sin(position/(1e4**(i/hidden)))if i%2 == 0
                                   else to.cos(position/(1e4**((i-1)/hidden)))
                                   for i in range(hidden)]).transpose(0,1)
    return positionalEnbedding