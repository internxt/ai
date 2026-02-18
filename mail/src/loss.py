import torch as to
from torch import nn
from .models import spamDetectorNaive

class CELpen(nn.Module):

    def __init__(self, model : spamDetectorNaive, lamb: int = 1.5 ):
        super(CELpen,self).__init__()
        self.model = model
        self.lamb = lamb
        self.score = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(self, y_pred, y_target):
        return self.score(y_pred, y_target) + self.lamb*to.sqrt(to.sum(self.model.relevant.weights.weight**2))
