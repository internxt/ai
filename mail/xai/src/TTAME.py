import torch as to
from torch import nn
from .base import BERT_class
from torch.nn import functional as F


class TTAMELoss(nn.Module):
    """Loss function for training T-TAME."""
    
    def __init__(self, lambda1=1.5, lambda2=2.0, lambda3=0.005, lambda4=0.3):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.lambda4 = lambda4
        self.ce = nn.CrossEntropyLoss()
        

    def total_variation_loss(self, explanations: to.Tensor)->to.Tensor:
        """Total Variation

        Args:
            explanations (to.Tensor): explanations shape [B,L,L]

        Returns:
            to.tensor: Total variation 
        """
        e_loss = to.mean(explanations**self.lambda4)
        diff_l = explanations[:, :, 1:]-explanations[:, :, :-1]
        v_loss = to.mean(diff_l**2)
        return e_loss+self.lambda3*v_loss


    def forward(self, explanations: to.Tensor, masked_logits: to.Tensor, targets: to.Tensor):
        """
        Args:
            explanations: Subset of explanation maps used for masking
            masked_logits: Logits from backbone with masked input
            targets: Predicted class indices
        """
        celoss = self.ce(masked_logits, targets)
        tvloss = self.total_variation_loss(explanations)
        return self.lambda1*celoss+self.lambda2* tvloss


class FeatureBranch(nn.Module):
    """Single feature branch processing one feature map."""


    def __init__(self, hidden: int):
        super(FeatureBranch,self).__init__()
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.bn = nn.BatchNorm1d(hidden)
        self.relu = nn.ReLU()


    def forward(self, x : to.Tensor):
        x = x.transpose(1,2)
        y = self.conv(x)
        y = self.bn(y)
        y =  self.relu(y + x)
        return y


class FusionModule(nn.Module):
    """Fuses attention maps from all feature branches."""


    def __init__(self, hidden, nlayers, nclasses):
        super(FusionModule, self).__init__()
        self.nlayers = nlayers
        self.branch = nn.ModuleList([FeatureBranch(hidden) for _ in range(self.nlayers)])
        self.conv = nn.Conv1d(hidden*nlayers, nclasses, kernel_size=1)
        self.sigmoid = nn.Sigmoid()


    def forward(self, fmaps: to.Tensor):
        """ Uses feature maps as inputs fro head attention, returns the maps merged 

        Args:
            fmaps (to.Tensor): feature maps

        Returns:
            _type_: _description_
        """
        x = to.concat([
            self.branch[i](fmaps[i]) for i in range(self.nlayers)
            ],dim=1)
        x = self.conv(x)
        x = self.sigmoid(x)
        return x


class TTAMETrainWrapp(nn.Module):


    def __init__(self, model : BERT_class):
        super(TTAMETrainWrapp,self).__init__()
        self.backbone = model.requires_grad_(False)
        self.length = model.length
        self.nlayers = model.nlayers
        self.nclasses = model.nclasses
        self.hidden = model.nhidden
        self.fusion = FusionModule(self.hidden,self.nlayers,self.nclasses)
        self.embed = model.embedding


    def forward(self, x : to.Tensor, a: to.Tensor)-> list:
        """ Compute a forward pass 

        Args:
            x (to.Tensor): input tensor shape [B,L]
            a (to.Tensor): input tensor shape [B,L]

        Returns:
            list: [explanation maps, perturbed outputs, base outputs]
        """
        fmaps = self.backbone.get_feature_maps(x, a)
        y = self.backbone(x, a)
        emaps = self.fusion(fmaps)
        ym = to.argmax(y,dim=1)
        ym = to.stack([emaps[i][yi] for i, yi in enumerate(ym) ])
        a = a + to.log(to.clip(ym,-1e6))
        x = self.backbone(x, a)
        return emaps, x, y


class TTAME(nn.Module):

    def __init__(self, model : TTAMETrainWrapp):
        super(TTAME,self).__init__()
        self.model = model

    def forward(self,x : to.Tensor, a: to.Tensor):
        y, fmaps = self.model.backbone.get_feature_maps(x, a)
        emaps = self.model.fusion(fmaps)
        ym = to.argmax(y,dim=1)
        ym = to.stack([emaps[i][yi] for i, yi in enumerate(ym) ])
        a = a + to.log(to.clip(ym,-1e6))
        return  x, a, y
