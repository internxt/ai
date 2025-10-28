import torch as to
from torch import nn
from torch.nn import functional as F
from vit_constants import DEVICE, SSIM_WINDOW_SIZE

class SSIM_loss(nn.Module):
    def __init__(self):
        super(SSIM_loss,self).__init__()

    def forward(self,image_test: to.Tensor, image_target:to.Tensor):
        """ Computes the asb(1-SSIM) (Structural similarity index measure).
        if it 0 implies perfect match, 1 implies no match. It is done pixelwise using 
        convolutions and the L2 norm between the expected gamma value and the given gamma

        Args:
            image_test (to.Tensor): test image
            image_target (to.Tensor): ground truth image

        Returns:
            to.Tensor: a weight sum of the SSIM loss and the L2 difference of gamma values
        """
        k1     = 0.01
        k2     = 0.03
        ll     = 2**8-1
        c1     = (k1*ll)**2
        c2     = (k2*ll)**2
        kernel = (to.ones(4, 1,SSIM_WINDOW_SIZE, SSIM_WINDOW_SIZE) / (SSIM_WINDOW_SIZE**2)).to(DEVICE)
        mean_image_x  =  F.conv2d(image_test, kernel, padding=SSIM_WINDOW_SIZE//2,groups=4)
        mean_image_y  =  F.conv2d(image_target, kernel, padding=SSIM_WINDOW_SIZE//2,groups=4)
        var_image_x   =  F.conv2d(image_test**2, kernel, padding=SSIM_WINDOW_SIZE//2,groups=4)-mean_image_x**2
        var_image_y   =  F.conv2d(image_target**2, kernel, padding=SSIM_WINDOW_SIZE//2,groups=4)-mean_image_y**2
        var_image_xy  =  F.conv2d(image_target*image_test, kernel, padding=SSIM_WINDOW_SIZE//2,groups=4) - mean_image_x*mean_image_y
        ssim_image    =  to.abs(1 -(2*mean_image_x*mean_image_y+c1)*(2*var_image_xy+c2) /
                                ((mean_image_x**2+mean_image_y**2+c1)*(var_image_x+var_image_y+c2)))
        return to.mean(ssim_image)
