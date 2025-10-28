import torch as to
import torchvision as tv
from torch import nn
import torchvision.transforms.functional as F
from torchvision.transforms import InterpolationMode
from constants import DEVICE, KERNEL_SIZE, PADDING

class GammaDecoder(nn.Module):
    """ Determines the lightning correction gamma factor

    Args:
        nn (Module): Pytorch module
    """
    def __init__(self):
        super(GammaDecoder,self).__init__()
        self.gamma_decoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(8*8*4,8*8*3),
            nn.ReLU(),
            nn.Linear(8*8*3,8*8*2),
            nn.ReLU(),
            nn.Linear(8*8*2,8*8),
            nn.ReLU(),
            nn.Linear(8*8,8),
            nn.ReLU(),
            nn.Linear(8,1),
        )

    def forward(self,x: to.Tensor)->to.Tensor:
        """ Assumes that the input comes from the encoder model

        Args:
            x (to.Tensor): batch of encoded images 

        Returns:
            to.Tensor: gamma correction factors for each imagen in the batch
        """
        x = tv.transforms.Resize((8,8),
                                 antialias=False,interpolation=InterpolationMode.NEAREST)(x)
        return self.gamma_decoder(x)

class Encoder_CNN(nn.Module):
    def __init__(self):
        super(Encoder_CNN, self).__init__()

    def forward(self,x):
        height = x.shape[2]
        width  = x.shape[3]
        x = tv.transforms.Resize((height//2,width//2),
                                 antialias=False,interpolation=InterpolationMode.BILINEAR)(x)
        return to.floor(x)

class Decoder_CNN(nn.Module):

    def __init__(self):
        super(Decoder_CNN, self).__init__()
        self.upstream = nn.Sequential(
            # nn.Conv2d(4,3,KERNEL_SIZE,padding=PADDING),
            # nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2,mode="bilinear"),
            # nn.Conv2d(4,4,KERNEL_SIZE,padding=PADDING),
            # nn.LeakyReLU(0.2)
            )

    def forward(self,x):
        x =  self.upstream(x/255)
        return 255*x

class Encoder_CNN_WRAP(nn.Module):

    def __init__(self, encoder : Encoder_CNN):
        super(Encoder_CNN_WRAP,self).__init__()
        self.model = encoder
        

    def forward(self,x):
        x = x.transpose(3,2).transpose(2,1)
        x = self.model(x)
        x = x.transpose(1,2).transpose(2,3)
        return x

class Decoder_CNN_WRAP(nn.Module):

    def __init__(self, decoder : Decoder_CNN,gamma: GammaDecoder):
        super(Decoder_CNN_WRAP,self).__init__()
        self.model = decoder
        self.enhance = gamma

    def forward(self,x):
        x = x.transpose(3,2).transpose(2,1)
        lamb = self.enhance(x)
        x = 255*(x/255)**lamb
        x = self.model(x)
        x = x.transpose(1,2).transpose(2,3)
        return x

class AutoEncoder_CNN(nn.Module):

    def __init__(self):
        super(AutoEncoder_CNN, self).__init__()
        self.encoder = Encoder_CNN()
        self.decoder = Decoder_CNN()

    def forward(self,x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

class Encoder_VAE(nn.Module):
    """Encoder of an image, it reduces its weight

    Args:
        nn (Module): Pytorch module
    """
    def __init__(self,):
        super(Encoder_VAE,self).__init__()
        self.downstream = nn.Sequential(
            nn.Conv2d(4,6,KERNEL_SIZE,padding=PADDING),
            nn.LeakyReLU(0.2),
            nn.AvgPool2d(2),
            nn.Conv2d(6,8,KERNEL_SIZE,padding=PADDING),
            nn.LeakyReLU(0.2),
            nn.AvgPool2d(2),
            )
        self.mean_layer = nn.Sequential(nn.Conv2d(8,3,KERNEL_SIZE,padding=PADDING))
        self.var_layer = nn.Sequential(nn.Conv2d(8,3,KERNEL_SIZE,padding=PADDING))

    def reparameterization(self, mean : to.Tensor, var: to.Tensor)->to.Tensor:
        """ Reparameterization trick to sample from a normal distribution

        Args:
            mean (to.Tensor): mean of the distribution
            var (to.Tensor): variance of the distribution

        Returns:
            to.Tensor: sample from the distribution
        """
        epsilon = to.randn_like(var).to(next(self.parameters()).device)
        z = mean + var*epsilon
        return z

    def forward(self,x:to.Tensor)-> to.Tensor:
        """ Batch of images to be encoded, they must be RGBA with size heightxwidth
        In other words x.shape -> (B,4,height,width)

        Args:
            x (to.Tensor): batch of images to be encoded

        Returns:
            to.Tensor: Encoded image
        """
        x = self.downstream(x/255)
        means = self.mean_layer(x)
        var   = self.var_layer(x)
        z = self.reparameterization(means,var)
        return z

class Decoder_VAE(nn.Module):
    """ Decoder of an image, tries to recover it

    Args:
        nn (Module): Pytorch module
    """
    def __init__(self):
        super(Decoder_VAE,self).__init__()
        self.upstream = nn.Sequential(
            nn.Conv2d(3,8,KERNEL_SIZE,padding=PADDING),
            nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2,mode="bilinear"),
            nn.Conv2d(8,6,KERNEL_SIZE,padding=PADDING),
            nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2,mode="bilinear"),
            nn.Conv2d(6,4,KERNEL_SIZE,padding=PADDING),
            nn.LeakyReLU(0.2)
            )

    def forward(self,x:to.Tensor)->to.Tensor:
        """ Assumes that the input comes from the encoder model wih size (B,16,H/16,W/16) and decodes the image

        Args:
            x (to.Tensor): batch of images to de decoded

        Returns:
            to.Tensor: Decoced image
        """
        return self.upstream(x)

class AutoEncoder_VAE(nn.Module):
    """ Encodes, decodes and computes the brightness correction factors for a batch of images

    Args:
        nn (Module): Pytorch module
    """
    def __init__(self):
        super(AutoEncoder_VAE,self).__init__()
        self.encoder = Encoder_VAE()
        self.decoder = Decoder_VAE()

    def forward(self, x:to.Tensor):
        """_summary_

        Args:
            x (to.Tensor): _description_
            width (int, optional): _description_. Defaults to 250.
            height (int, optional): _description_. Defaults to 250.

        Returns:
            _type_: _description_
        """
        height = x.shape[2]
        width = x.shape[3]
        x = self.encoder(x)
        x = self.decoder(x)
        x = F.resize(x*255,[height,width],interpolation=InterpolationMode.NEAREST,antialias=False)
        x = (x/255)**1
        return 255*x

class Gamma(nn.Module):
    """Module to determine the optime gamma correction factor depending on
    the desired brightness level in [0-255]

    Args:
        nn (Module): Pytorch module
    """

    def __init__(self,nimages:int):
        """Constructor of the gamma optimizer model

        Args:
            nimages (int): number of images
        """
        super(Gamma,self).__init__()
        self.gamma = nn.Parameter(to.ones([nimages]))

    def forward(self, x:to.Tensor)->to.Tensor:
        """Does the gamma correction and computes the brightness of the corrected image

        Args:
            x (to.Tensor): image with shape (nimages,C,H,W)

        Returns:
            to.Tensor: gamma value
        """
        image   = 1.0*x.to(DEVICE)
        image   = 255*(image/255)**self.gamma[:,None,None,None]
        weights = (to.Tensor([0.2126,0.7152,0.0722])[None,:,None,None]).to(DEVICE)
        wimg    = to.sum(to.mean(image*weights,dim=[2,3]),dim=1)
        return wimg
