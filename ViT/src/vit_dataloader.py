import torch as to
import torchvision as tv
import pandas as pd
from torchvision.io import ImageReadMode
from torch.utils.data import Dataset

from vit_utils import *

class sixteenDL(Dataset):

    def __init__(self, filescsv: str ,resolution:int = 512,division:int=16, masking:bool=False,transform = None, channels:int = 4):
        self.img_csv = pd.read_csv(filescsv)
        self.transform = transform
        self.resolution = int(resolution)
        self.division = int(division)
        self.masking = masking
        self.channels = int(channels)
        resolution_remainder = resolution%division
        nresolution = (resolution+resolution_remainder)//division
        self.npatches = nresolution**2

    def __len__(self):
        return len(self.img_csv)

    def __getitem__(self, index):
        path = self.img_csv.iloc[index]["path"]
        label = self.img_csv.iloc[index]["label"]
        img = to.zeros([int(self.channels),int(self.resolution),int(self.resolution)])
        if self.channels == 1:
            img =  tv.io.read_image(path,ImageReadMode.GRAY)
        if self.channels == 2:
            img =  tv.io.read_image(path,ImageReadMode.GRAY_ALPHA)
        if self.channels == 3:
            img =  tv.io.read_image(path,ImageReadMode.RGB)
        if self.channels == 4:
            img = tv.io.read_image(path,ImageReadMode.RGBA)
        img = tv.transforms.Resize([self.resolution,self.resolution])(img)
        if self.transform is not None:
            img = self.transform(img)
        img = cut_image(img,self.division,True)
        return img, label
