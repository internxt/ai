import torch as to
from tqdm import trange
from torch import nn
from xai.src.base import BERT, BERT_class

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

    def __init__(self, modelo: BERT_class, n_samples: int = 100, device = "cuda", lr :float= 5e-5, iterations:int = 1e3, epsilon: float = 1e-7):
        super(LIME,self).__init__()
        self.model: BERT_class = modelo
        self.nsamples = n_samples
        self.device = device
        self.lr = lr
        self.niterations = int(iterations)
        self.tolerance = epsilon


    def sample(self, x: to.Tensor) -> to.Tensor:
        """Samples around the embedding x, takes n samples

        Args:
            x (to.Tensor): Two dimension tensor of dim [length, hidden]
            nsamples (int): number of samples
            device (str): device where to store the samples

        Returns:
            to.Tensor: samples or tensor of size [nsamples+1,length, hidden]
        """
        y = to.clone(x)[None,:]
        std = to.Tensor([[1e-1]]).to(self.device)
        for _ in range(self.nsamples):
            xsam = to.normal(x,std)
            y = to.concat([y,xsam[None,:]])
        return y


    def model_forward(self, x_in: to.Tensor, a_in: to.Tensor)-> to.Tensor:
        """ Model  with embeds instead of tokens

        Args:
            x_in (to.Tensor): embeds-inputs
            a_in (to.Tensor): attention-mask-input

        Returns:
            to.Tensor: logits
        """
        x_in = self.model.forward_embeds(x_in, a_in)
        return x_in


    def saliencies(self, x: to.Tensor, a: to.Tensor):
        """ lime routine to provide explanations for a classification model based on bert

        Args:
            x (to.Tensor): Instance that needs to be checked
            a (to.Tensor): mask for the inputs

        Returns:
            : _description_
        """
        batchsize = x.shape[0]
        self.model.to(self.device)
        x = x.to(self.device)
        a = a.to(self.device)
        with to.no_grad():
            x_enbed = self.model.embedding(x)
        sali = []
        for i in range(batchsize):
            with to.no_grad():
                x_in = self.sample(x_enbed[i])
                a_in = a[i].repeat([self.nsamples+1, 1])
                y_target = self.model_forward(x_in, a_in)
            aixmod = logisticRegression(self.model.ntokens, self.model.nclasses).to(self.device)
            loss_func = lossLime(aixmod)
            optimizer = to.optim.AdamW(aixmod.parameters(), self.lr)
            aixmod.train()
            score = to.Tensor([1e10]).to(self.device)
            for _ in trange(self.niterations):
                optimizer.zero_grad()
                y_pred = aixmod(x_in)
                loss = loss_func(x_in, (x_enbed[i])[None,:], y_pred, y_target)
                loss.backward()
                optimizer.step()
                eps = to.abs(score-loss)
                score = loss
                if eps < self.tolerance:
                    break
            sali.append(aixmod.classifier.weight)
        return to.abs(to.stack(sali))
