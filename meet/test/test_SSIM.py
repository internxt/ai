import torch as to
from torch.nn import functional as F
SSIM_WINDOW_SIZE =11
DEVICE = "cpu"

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
    return to.mean(ssim_image)

def test_SSIM():
    image1 = to.ones([1,4,25,250])*255
    image2 = to.zeros([1,4,250,250])
    ssim = SSIM(image1,image1)
    assert ssim == 1
    ssim2 = SSIM(image1,image2)
    assert ssim2 < 1e-3
