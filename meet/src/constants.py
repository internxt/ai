import torch as to
DEVICE = "cuda:0" if to.cuda.is_available() else "cpu"
VGGFACE2_PATH = "/home/suigeneris/Documents/VGGFace2/"
SSIM_WINDOW_SIZE = 11
PADDING = 1
KERNEL_SIZE = 3