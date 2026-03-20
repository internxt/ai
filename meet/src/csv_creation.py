# dataset available at https://www.kaggle.com/datasets/hearfool/vggface2
# It is 2.32GB of data, 198k images
import os
import pandas as pd
import numpy as np
import torch as to
import click
from tqdm import tqdm
from torch.utils.data import DataLoader
import torchvision as tv

from trainer import optimize_gamma
from datareader import GammaDataset
from constants import VGGFACE2_PATH, DEVICE

@click.command()
@click.option('--m',help = "Mode of operation", type=click.Choice(["train","test","full"]))
@click.option('--l', default = 100, help = "Bright level to deduce gammas")
@click.option('--s', default = 64, help = "Size of the images for training")
@click.option('--b', default = 500, help = "Batch size for training")
@click.option('--lr', default= 1e-1, help = "Learning rate")
@click.option('--e', default = 2000,  help = "Number of epochs for training")
@click.option('--r', default=  1e-7, help= "Error stoping criterion")
def main(m: str,l:float,s:int,b:int,lr: float,e:int,r:float):
    cutting_point = len(VGGFACE2_PATH)
    weights = (to.Tensor([0.2126,0.7152,0.0722])[None,:,None,None]).to(DEVICE)
    if m == "train" or m== "full":
        os.makedirs("data/csvs/training",exist_ok=True)
        train_path = os.path.join(VGGFACE2_PATH,"train")
        folders = os.listdir(train_path)
        folders.sort()
        i = 0
        for folder in tqdm(folders):
            train_small = []
            ffolder = os.path.join(train_path,folder)
            images_m  = os.listdir(ffolder)
            images  = [os.path.join(ffolder,img) for img in images_m]
            images.sort()
            read_image = DataLoader(GammaDataset(images, tv.transforms.Resize([s,s])),batch_size=b)
            for i, data in enumerate(read_image):
                paths, images, bright  = data
                images = images.to(DEVICE)
                bright = bright.to(DEVICE)
                gamma: to.Tensor = optimize_gamma(images,bright,l,nimages=len(paths),lr=lr,its=e,epsilon=r)
                imagesg   = 255*(images/255)**(to.Tensor(gamma[:,None,None,None]).to(DEVICE))
                wimg_pre    = to.sum(to.mean(images*weights,dim=[2,3]),dim=1).to("cpu")
                wimg_pos    = to.sum(to.mean(imagesg*weights,dim=[2,3]),dim=1).to("cpu")
                npaths = len(paths)
                for i in range(npaths):
                    train_small.append([paths[i][cutting_point:],gamma[i],wimg_pre[i].item(),wimg_pos[i].item()])
            pd_train_i = pd.DataFrame(train_small,columns=["path","gamma","brightness","post_brightness"])
            pd_train_i.to_csv("data/csvs/training/training_csv_{}.csv".format(folder),index=False)
            i = i+1
            pd_train = pd.concat([pd.read_csv(os.path.join("data/csvs/training",x)) for x in os.listdir("data/csvs/training")])
        np.random.seed(42)
        indices = np.random.sample(len(pd_train))
        pd_tr  = pd_train.iloc[indices<0.8].reset_index().drop(labels=["index"],axis=1).dropna()
        pd_val = pd_train.iloc[indices>=0.8].reset_index().drop(labels=["index"],axis=1).dropna()
        pd_tr.to_csv("data/csvs/training_csv.csv",index=False)
        pd_val.to_csv("data/csvs/validation_csv.csv",index=False)

    if m == "test" or m== "full":
        os.makedirs("data/csvs/testing",exist_ok=True)
        test_path  = os.path.join(VGGFACE2_PATH,"val")
        folders = os.listdir(test_path)
        folders.sort()
        i=0
        for folder in tqdm(folders):
            test_small = []
            ffolder = os.path.join(test_path,folder)
            images  = os.listdir(ffolder)
            images  = [os.path.join(ffolder,img) for img in images]
            images.sort()
            read_image = DataLoader(GammaDataset(images, tv.transforms.Resize([s,s])),batch_size=b)
            for i, data in enumerate(read_image):
                paths, images, bright  = data
                images = images.to(DEVICE)
                bright = bright.to(DEVICE)
                gamma: to.Tensor = optimize_gamma(images,bright,l,nimages=len(paths),lr=lr,its=e,epsilon=r)
                npaths = len(paths)
                for i in range(npaths):
                    test_small.append([paths[i][cutting_point:],gamma[i]])
            pd_test_i = pd.DataFrame(test_small,columns=["path","gamma"])
            pd_test_i.to_csv("data/csvs/testing/testing_csv_{}.csv".format(folder),index=False)
            i = i+1
        pd_test  = pd.concat([pd.read_csv(os.path.join("data/csvs/testing",x)) for x in os.listdir("data/csvs/testing")]).dropna()
        pd_test.to_csv("data/csvs/testing_csv.csv",index=False)

if __name__ == "__main__":
    main()
