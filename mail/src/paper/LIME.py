import torch as to
from tqdm import trange
from torch import nn
from base import BERT, BERT_class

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
      

class LIME(nn.Module):


    def __init__(self, model_path: str, n_samples: int = 100, device = "cuda", lr :float= 5e-5, iterations:int = 1e3, epsilon: float = 1e-7):
        bertbase = BERT(1,10,1,1,1)
        modelo_aux = BERT_class(bertbase,1,1)
        self.modelo: BERT_class = modelo_aux.load_state_dict(to.load(model_path, weights_only=True))
        self.nsamples = n_samples
        self.device = device
        self.lr = lr
        self.niterations = iterations
        self.tolerance = epsilon


    def sample(self, x: to.Tensor) -> to.Tensor:
        """Samples around the embedding x n samples

        Args:
            x (to.Tensor): Two dimension tensor of dim [length, hidden]
            nsamples (int): number of samples
            device (str): device where to store the samples

        Returns:
            to.Tensor: samples or tensor of size [nsamples+1,length, hidden]
        """
        y = (to.clone(x)[None,:])
        std = to.Tensor([[1e-1]])
        for _ in range(self.nsamples):
            xsam = to.normal(x,std)
            y = to.concat([y,xsam[None,:]])
        return y


    def model_forward(self, x_in: to.Tensor, a_in: to.Tensor):
        """_summary_

        Args:
            f (spamDetectorNaive): _description_
            x_in (to.Tensor): _description_
            a_in (to.Tensor): _description_

        Returns:
            _type_: _description_
        """
        x_in = self.modelo(x_in,a_in)
        return x_in


    def saliencies(self, x: to.Tensor, a: to.Tensor):
        """ lime routine to provide explanations for a classification model based on bert

        Args:
            x (to.Tensor): Instance that needs to be checked
            f (nn.Module): Model used for inference
            pyd (LimePy): configuration object

        Returns:
            _type_: _description_
        """
        self.model.to(self.device)
        x = x.to(self.device)
        a = a.to(self.device)
        with to.no_grad():
            x_enbed = self.model.embedding(x)
        aixmod = logisticRegression(self.modelo.ntokens, self.modelo.nclasses).to(self.device)
        loss_func = lossLime(aixmod)
        optimizer = to.optim.AdamW(aixmod.parameters(), self.lr)
        x_in = self.sample(x_enbed, self.nsamples, self.device)
        a_in = a.repeat([self.nsamples+1, 1])
        aixmod.train()
        score = to.Tensor([1e10]).to(self.device)
        for _ in trange(self.niterations):
            optimizer.zero_grad()
            with to.no_grad():
                y_target = self.model_forward(x_in, a_in)
            y_pred = aixmod(x_in)
            loss = loss_func(x_in,x_enbed[None,:],y_pred,y_target)
            loss.backward()
            optimizer.step()
            eps = to.abs(score-loss)
            if eps < self.tolerance:
                break
        return aixmod.classifier.weight
