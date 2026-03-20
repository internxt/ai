import torchvision as tv
import torch as to
from torch.utils.data import Dataset
import pandas as pd
from models import Encoder_VAE

from utils import encode_image_as_in_stream

class FacesDataset(Dataset):

    def __init__(self, imagecsv: str ,transform = None):
        self.img_csv = pd.read_csv(imagecsv)
        self.transform = transform

    def __len__(self):
        return len(self.img_csv)
    
    def __getitem__(self, index):
        path = self.img_csv.iloc[index]["path"]
        to_image = encode_image_as_in_stream(path,self.transform)
        return to_image
    
class EncodedDataset(Dataset):

    def __init__(self, imagecsv: str,transform = None):
        self.img_csv = pd.read_csv(imagecsv)
        self.transform = transform

    def __len__(self):
        return len(self.img_csv)

    def __getitem__(self, index):
        path = self.img_csv.iloc[index]["path"]
        to_image = encode_image_as_in_stream(path,self.transform)
        gamma = to.Tensor([self.img_csv.iloc[index]["gamma"]])
        return gamma, to_image

class GammaDataset(Dataset):

    def __init__(self, images_list: str ,transform = None):
        self.img_list = images_list
        self.transform = transform
        self.weights = (to.Tensor([0.2126,0.7152,0.0722])[None,:,None,None])

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, index):
        path = self.img_list[index]
        image = tv.io.read_image(path)
        if self.transform is not None:
            image = self.transform(image)
        bright = to.sum(to.mean(image*self.weights,dim=[2,3]),dim=1)
        return path, image , bright
