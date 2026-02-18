import torch as to
from tqdm import trange
from torch import nn
from ..pydanticmodels import LIMEpy
from ..models import spamDetectorNaive

class logisticRegression(nn.Module):

    def __init__(self, nfeatures: int, nclasses: int):
        super(logisticRegression,self).__init__()
        self.nfeatures = nfeatures
        self.nclasses = nclasses
        self.classifier =  nn.Linear(nfeatures, nclasses)

    def forward(self, x: to.Tensor):
        x = to.mean(x,dim=2)
        return self.classifier(x)

class lossLime(nn.Module):

    def __init__(self,model: logisticRegression):
        super(lossLime,self).__init__()
        self.model = model

    def ds(self,x,z,sigma=1e-1):
        return to.exp(-to.sum((x-z)**2,dim=(1,2))/sigma**2)

    def forward(self,x,z,fx,fz):
        w = self.ds(x,z)
        return to.sum(w*to.sum((fx-fz)**2,dim=1))+to.sqrt(to.sum(self.model.classifier.weight**2))
        

def sample(x: to.Tensor, nsamples: int, device : str) -> to.Tensor:
    """Samples around the embedding x n samples

    Args:
        x (to.Tensor): Two dimension tensor of dim [length, hidden]
        nsamples (int): number of samples
        device (str): device where to store the samples

    Returns:
        to.Tensor: samples or tensor of size [nsamples+1,length, hidden]
    """
    y = (to.clone(x)[None,:]).to(device)
    std = to.Tensor([[1e-1]]).to(device)
    for _ in range(nsamples):
        xsam = to.normal(x,std).to(device)
        y = to.concat([y,xsam[None,:]])
    return y


def model_forward(f: spamDetectorNaive, x_in: to.Tensor, a_in: to.Tensor):
    """_summary_

    Args:
        f (spamDetectorNaive): _description_
        x_in (to.Tensor): _description_
        a_in (to.Tensor): _description_

    Returns:
        _type_: _description_
    """
    y = f.relevant(x_in, a_in)[:, :, None]
    x_in = x_in * y
    for layer in f.layers:
        x_in = layer(x_in, a_in) *y
    x_in = f.classifier(x_in)
    return x_in


def lime_bert(x: to.Tensor, a: to.Tensor, f : spamDetectorNaive, pyd: LIMEpy):
    """ lime routine to provide explanations for a classification model based on bert

    Args:
        x (to.Tensor): Instance that needs to be checked
        f (nn.Module): Model used for inference
        pyd (LimePy): configuration object

    Returns:
        _type_: _description_
    """
    f.to(pyd.device)
    x = x.to(pyd.device)
    a = a.to(pyd.device)
    with to.no_grad():
        x_enbed = f.embedding(x)
    modelo = logisticRegression(pyd.length, pyd.nclasses).to(pyd.device)
    loss_func = lossLime(modelo)
    optimizer = to.optim.AdamW(modelo.parameters(), pyd.lr)
    x_in = sample(x_enbed, pyd.nsamples, pyd.device)
    a_in = a.repeat([pyd.nsamples+1, 1])
    modelo.train()
    score = to.Tensor([1e10]).to(pyd.device)
    for _ in trange(pyd.niterations):
        optimizer.zero_grad()
        with to.no_grad():
            y_target = model_forward(f, x_in, a_in)
        y_pred = modelo(x_in)
        loss = loss_func(x_in,x_enbed[None,:],y_pred,y_target)
        loss.backward()
        optimizer.step()
        eps = to.abs(score-loss)
        if eps < pyd.tolerance:
            break
    return modelo.classifier.weight
