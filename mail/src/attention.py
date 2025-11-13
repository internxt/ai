import torch as to
from torch import nn

class SDPAttention(nn.Module):

    def __init__(self):
        super(SDPAttention,self).__init__()
        self.softmax = nn.Softmax(-1)

    
    def forward(self, Q : to.Tensor,K : to.Tensor ,V : to.Tensor, A: to.Tensor, DK : float):
        """ Scaled dot product attention mechanism 

        Args:
            Q (to.Tensor): Queries, expected shape BxHxLxDK
            K (to.Tensor): Keys, expected shape BxHxLxDK
            V (to.Tensor): Values, expected shape BxHxLxDK
            A (to.Tensor): Attention mask, expecter shape BxHxLxL

        Returns:
            to.Tensor: Attention output, expected shape BxHxDKx1
        """
        K = K.permute(0,1,3,2)
        x = to.matmul(Q,K)/DK**0.5 + A
        x = to.matmul(self.softmax(x),V)
        return x
    
class MHAttention(nn.Module):

    def __init__(self, model_dimension: int,nheads: int):
        super(MHAttention,self).__init__()
        self.attention = SDPAttention()
        self.nheads = nheads
        self.dimension = model_dimension
        self.ldim = int(model_dimension//nheads)
        assert self.ldim*nheads == self.dimension
        self.Wq = nn.Parameter(to.rand([nheads,self.dimension,self.ldim])*2*(self.dimension)**-2-(self.dimension)**-2)
        self.Wk = nn.Parameter(to.rand([nheads,self.dimension,self.ldim])*2*(self.dimension)**-2-(self.dimension)**-2)
        self.Wv = nn.Parameter(to.rand([nheads,self.dimension,self.ldim])*2*(self.dimension)**-2-(self.dimension)**-2)
        self.Wo = nn.Linear(model_dimension, model_dimension,bias=False)

    def forward(self, V: to.Tensor, K: to.Tensor, Q: to.Tensor, A: to.Tensor):
        """ Scaled dot product attention mechanism 

        Args:
            V (to.Tensor): Values in batch os size B, expected shape BxLxDMODEL
            K (to.Tensor): Keys in batch os size B, expected shape BxLxDMODEL
            Q (to.Tensor): Queries in batch os size B, expected shape BxLxDMODEL
            A (to.Tensor): Attention mask, expecter shape BxL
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
        A = A.repeat([1,TQ]).reshape([BQ,TQ,TQ]).transpose(1,2)[:,None,:,:]
        x = self.attention(Q_proj, K_proj, V_proj,A,self.ldim)
        x = x.transpose(1,2).reshape([BV,TV,self.dimension])
        return self.Wo(x)
