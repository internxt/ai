import torch as to
from torch import nn

class vitEMbedding(nn.Module):

    def __init__(self,partition: int, channels: int, hidden: int):
        super(vitEMbedding,self).__init__()
        self.linear = nn.Sequential(
            nn.Flatten(2),
            nn.Linear(partition**2*channels,hidden))

    def forward(self,x: to.Tensor)-> to.Tensor:
        """Embeds images batches

        Args:
            x (to.Tensor): batch of images with shape [B,nPatches,C,partition,partition]

        Returns:
            to.Tensor: Bath of embedded images 
        """
        return self.linear(x)