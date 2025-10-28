import os
import numpy as np
import torch as to
import torchvision as tv
import pandas as pd
from torchvision.io import ImageReadMode
from torch.utils.data import Dataset

from vit_utils import *

class sixteenDL(Dataset):

    def __init__(self, filescsv: str ,resolution:int = 512,division:int=400, masking:bool=False,transform = None, channels:int = None):
        self.img_csv = pd.read_csv(filescsv)
        self.transform = transform
        self.resolution = resolution
        self.division = division
        self.masking = masking
        self.channels = channels

    def __len__(self):
        return len(self.img_csv)

    def __getitem__(self, index):
        path = self.img_csv.iloc[index]["path"]
        label = self.img_csv.iloc[index]["label"]
        img = to.zeros([self.channels,self.resolution,self.resolution])
        if self.channels == 3:
            img =  tv.io.read_image(path,ImageReadMode.RGB)
        if self.channels == 4:
            img = tv.io.read_image(path,ImageReadMode.RGBA)
        img = tv.transforms.Resize([self.resolution,self.resolution])
        if self.transform is not None:
            img = self.transform(img)
        img = cut_image(img,self.division,True)
        nlabel = -1
        if label == "ham":
            nlabel = -1
        elif label == "spam":
            nlabel = 1
        return img, nlabel
