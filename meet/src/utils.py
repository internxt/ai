import os
import torch as to
from torch import nn
import torchvision as tv
from torch.nn import functional as F
from torchvision.io import ImageReadMode

from constants import DEVICE, SSIM_WINDOW_SIZE, VGGFACE2_PATH

def encode_image_as_in_stream(test_image_path : str, transform)->to.Tensor:
    """Transform an RGBA image into a one dimension array as it is done in the
    browser to emulate the input for the model. The browser sends packets of pixels
    as [R11,G11,B11,A11,R12,G12,B12,A12,...]

    Args:
        test_image_path (str): path of the image to be transformed
        transform (function): function to be applied to the image

    Returns:
        to.Tensor: one dimensional vector with the image 
    """
    test_image_path = os.path.join(VGGFACE2_PATH,test_image_path)
    if test_image_path.lower().endswith(".jpg") or test_image_path.lower().endswith(".jpeg"):
        x = tv.io.read_image(test_image_path,ImageReadMode.RGB)
        width = x.shape[2]
        heigth = x.shape[1]
        x = to.concat([x,255*to.ones([1,heigth,width])])
    elif test_image_path.lower().endswith(".png") or test_image_path.lower().endswith(".gif"):
        x = tv.io.read_image(test_image_path,ImageReadMode.RGB_ALPHA)
    if transform is not None:
        assert callable(transform)
        x = transform(x)
    # return x.flatten()
    return x

def gamma_correction(image: to.Tensor,gamma: float)->to.Tensor:
    """ Performs a gamma correction

    Args:
        image (to.Tensor): _description_

    Returns:
        to.Tensor: _description_
    """
    image = 1.0*image
    image = 255*(image/255)**gamma
    image = image.to("cpu").detach()
    return to.Tensor(image)

def brightness(image: to.Tensor)-> float:
    """ Computes the brightness of an image 

    Args:
        image (to.Tensor): _description_

    Returns:
        float: _description_
    """
    image = to.Tensor(image)
    weights = to.Tensor([[[0.2126,0.7152,0.0722]]])
    wimg    = to.sum(to.mean(to.mean(image*weights,dim=0),dim=0))
    return wimg.to("cpu").item()

def SSIM(imagen1: to.Tensor,imagen2: to.Tensor):
    """ SSIM between two images
    1 implies perfect match
    0 no match
    -1 implies antiperfect match (one is the negative of the other)

    Args:
        imagen1 (to.Tensor): Image 1  with size (B,4,H,W)
        imagen2 (to.Tensor): Image 2  with size (B,4,H,W)
    
    Returns:
        float: SSIM value
    """
    k1    = 0.01
    k2    = 0.03
    ll     = 2**8-1
    c1    = (k1*ll)**2
    c2    = (k2*ll)**2
    kernel = (to.ones(4, 1,SSIM_WINDOW_SIZE, SSIM_WINDOW_SIZE) / (SSIM_WINDOW_SIZE**2)).to(DEVICE)
    mean_image_x  =  F.conv2d(imagen1, kernel, padding=SSIM_WINDOW_SIZE//2,groups=4)
    mean_image_y  =  F.conv2d(imagen2, kernel, padding=SSIM_WINDOW_SIZE//2,groups=4)
    var_image_x   =  F.conv2d(imagen1**2, kernel, padding=SSIM_WINDOW_SIZE//2,groups=4)-mean_image_x**2
    var_image_y   =  F.conv2d(imagen2**2, kernel, padding=SSIM_WINDOW_SIZE//2,groups=4)-mean_image_y**2
    var_image_xy  =  F.conv2d(imagen2*imagen1, kernel, padding=SSIM_WINDOW_SIZE//2,groups=4) - mean_image_x*mean_image_y
    ssim_image    =  (2*mean_image_x*mean_image_y+c1)*(2*var_image_xy+c2)/((mean_image_x**2+mean_image_y**2+c1)*(var_image_x+var_image_y+c2))
    del kernel
    return to.mean(ssim_image)

def save_model(model: nn.Module, path: str):
    to.save(model.state_dict(), path)
    
def load_model(model: nn.Module, path: str):
    model.load_state_dict(to.load(path, weights_only=True))
    return model