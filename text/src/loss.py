import torch as to
from torch import nn


class smoothedCE(nn.Module):
    def __init__(self, weight: to.Tensor = None, smoothing: float = 0.1):
        super(smoothedCE, self).__init__()
        self.register_buffer("weight", weight)
        self.smoothing = smoothing

    def forward(self, y_pred, y_target):
        logp = nn.functional.log_softmax(y_pred, dim=1)
        nll = nn.functional.nll_loss(logp, y_target, weight=self.weight)
        return (1 - self.smoothing) * nll - self.smoothing * logp.mean(dim=1).mean()
