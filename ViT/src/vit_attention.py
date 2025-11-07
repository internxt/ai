import torch as to
from torch import nn

class RelevanciesHidden(nn.Module):
    def __init__(self, length: int, hidden:int):
        super(RelevanciesHidden,self).__init__()
        self.length = length
        self.hidden = hidden
        self.weights = nn.Linear(length,length,bias=False)

    def forward(self,x: to.Tensor) -> to.Tensor:
        """x it is assumed to be the input for a transformer, ie, [batch,length,hidden] is the shape of the input

        Args:
            x (to.Tensor): input for the transformer

        Returns:
            to.Tensor: relevancies in shape [batch,length]
        """
        x = self.weights(x.transpose(1,2))
        return 1-to.exp(-x**2)

class ProbAttention(nn.Module):

    def __init__(self):
        super(ProbAttention,self).__init__()

    def forward(self, Q : to.Tensor, K : to.Tensor, V : to.Tensor, DK : float):
        """  Probabilistic attention mechanism

        Args:
            Q (to.Tensor): Queries 
            K (to.Tensor): Keys
            V (to.Tensor): Values
            DK (float): Reduced hidden dimension 
        """
        K = K.permute(0,1,3,2)
        x = to.matmul(Q,K)/DK**0.5
        x = 1-to.exp(-x**2)
        x = to.matmul(x,V)
        return x

class SDPAttention(nn.Module):

    def __init__(self):
        super(SDPAttention,self).__init__()
        self.softmax = nn.Softmax(-1)

    def forward(self, Q : to.Tensor,K : to.Tensor ,V : to.Tensor, DK : float):
        """ Scaled dot product attention mechanism 

        Args:
            Q (to.Tensor): Queries, expected shape BxHxBOWSxDK
            K (to.Tensor): Keys, expected shape BxHxBOWSxDK
            V (to.Tensor): Values, expected shape BxHxBOWSxDK

        Returns:
            to.Tensor: Attention output, expected shape BxHxDKx1
        """
        K = K.permute(0,1,3,2)
        x = to.matmul(Q,K)/DK**0.5
        x = to.matmul(self.softmax(x),V)
        return x
    
class MHAttention(nn.Module):

    def __init__(self, model_dimension: int, nheads: int, prob: bool):
        super(MHAttention,self).__init__()
        if prob:
            self.attention = ProbAttention()
        else:
            self.attention = SDPAttention()
        self.nheads = nheads
        self.dimension = model_dimension
        self.ldim = int(model_dimension//nheads)
        assert self.ldim*nheads == self.dimension
        self.Wq = nn.Parameter(to.rand([nheads,self.dimension,self.ldim])*2*(self.dimension)**-2-(self.dimension)**-2)
        self.Wk = nn.Parameter(to.rand([nheads,self.dimension,self.ldim])*2*(self.dimension)**-2-(self.dimension)**-2)
        self.Wv = nn.Parameter(to.rand([nheads,self.dimension,self.ldim])*2*(self.dimension)**-2-(self.dimension)**-2)
        self.Wo = nn.Linear(model_dimension, model_dimension,bias=False)

    def forward(self, V: to.Tensor, K: to.Tensor, Q: to.Tensor):
        """ Scaled dot product attention mechanism 

        Args:
            V (to.Tensor): Values in batch os size B, expected shape BxBOWSxDMODEL
            K (to.Tensor): Keys in batch os size B, expected shape BxBOWSxDMODEL
            Q (to.Tensor): Queries in batch os size B, expected shape BxBOWSxDMODEL

        Returns:
            to.Tensor: Attention output 1xDMODEL
        """
        BQ, TQ, _ = Q.shape
        BK, TK, _ = K.shape
        BV, TV, _ = V.shape
        Q = Q.reshape(BQ,1,TQ,self.dimension)
        V = V.reshape(BV,1,TV,self.dimension)
        K = K.reshape(BK,1,TK,self.dimension)
        Q_proj = to.matmul(Q,self.Wq)
        K_proj = to.matmul(K,self.Wk)
        V_proj = to.matmul(V,self.Wv)
        x = self.attention(Q_proj, K_proj, V_proj,self.ldim)
        x = x.transpose(1,2).reshape([BV,TV,self.dimension])
        return self.Wo(x)
