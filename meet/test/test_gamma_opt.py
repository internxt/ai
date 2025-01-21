import torchvision as tv
from torchvision.io import ImageReadMode
from ..src.utils import gamma_correction, brightness
from ..src.trainer import optimize_gamma
import matplotlib.pyplot as plt
from ..src.constants import DEVICE

def test_opt_gamma():
    imagen = "../figures/catphoto2.jpeg"
    x = tv.io.read_image(imagen,ImageReadMode.RGB).to(DEVICE)
    cbright = brightness(x.permute(2,1,0))
    gopt = optimize_gamma(x,80,1e-1,1e-8,100)
    x = gamma_correction(x,gopt)
    fbright = brightness(x.permute(2,1,0))
    x = x.permute(2,1,0)
    plt.imshow(x.numpy().astype("uint8"))
    print("initial bright:", cbright,"\n","final bright; ", fbright )
    assert fbright- 80 < 5