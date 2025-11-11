import torch as to
from torch.utils.data import DataLoader
from test_mocks import *
from vit_dataloader import *


def test_26dl():
    """ Test to check the expected behaviour from the dataloader
    """
    subject = sixteenDL("data/images/test_dataloader.csv", 512,16)
    objeto = subject[0]
    fimage, classe = objeto
    npatches = ((512+512%16)//16)**2
    assert len(subject) == 10000 # The len of the dataset is the size of the corresponding csv
    assert fimage.shape[0] == npatches # The number of patches must be deterministic with ((resolution+resolution%partition)//partition)**2
    assert fimage.shape[1] == 4*16**2 # The length of each flattened patch must be 4*partition**2
    assert classe is not to.nan

    subject2 = sixteenDL("data/images/test_dataloader.csv",400,11)
    objeto2 = subject2[0]
    fimage2, classe2 = objeto2
    npatches2 = ((400+400%11)//11)**2
    assert len(subject2) == 10000 # The len of the dataset is the size of the corresponding csv
    assert fimage2.shape[0] == npatches2 # The number of patches must be deterministic with ((resolution+resolution%partition)//partition)**2
    assert fimage2.shape[1] == 4*11**2 # The length of each flattened patch must be 4*partition**2
    assert classe2 is not to.nan
