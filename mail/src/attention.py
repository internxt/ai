import torch as to
from torch import nn


class MHAttention(nn.Module):
    def __init__(self, model_dimension: int, nheads: int):
        super(MHAttention, self).__init__()
        self.nheads = nheads
        self.dimension = model_dimension
        self.ldim = int(model_dimension // nheads)
        self.softmax = nn.Softmax(-1)
        self.dropout = nn.Dropout(0.1)
        assert self.ldim * nheads == self.dimension
        self.Wq = nn.Linear(model_dimension, model_dimension, bias=False)
        self.Wk = nn.Linear(model_dimension, model_dimension, bias=False)
        self.Wv = nn.Linear(model_dimension, model_dimension, bias=False)
        self.Wo = nn.Linear(model_dimension, model_dimension, bias=False)


    def get_pre_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor):
        BQ, TQ, _ = Q.shape
        BK, TK, _ = K.shape
        BA, TA = A.shape
        Q_proj = self.Wq(Q).view(BQ, TQ, self.nheads, self.ldim).transpose(1, 2)
        K_proj = self.Wk(K).view(BK, TK, self.nheads, self.ldim).transpose(1, 2)
        A = A.repeat([1, TA]).reshape([BA, TA, TA]).transpose(1, 2)[:, None, :, :]
        K_proj = K_proj.permute(0, 1, 3, 2)
        x = to.matmul(Q_proj, K_proj) / self.ldim**0.5 + A
        return x


    def get_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor):
        x = self.get_pre_attention(K, Q, A)
        return self.softmax(x)


    def forward(self, V: to.Tensor, K: to.Tensor, Q: to.Tensor, A: to.Tensor):
        """Scaled dot product attention mechanism

        Args:
            V (to.Tensor): Values in batch os size B, expected shape BxLxDMODEL
            K (to.Tensor): Keys in batch os size B, expected shape BxLxDMODEL
            Q (to.Tensor): Queries in batch os size B, expected shape BxLxDMODEL
            A (to.Tensor): Attention mask, expecter shape BxL
        Returns:
            to.Tensor: Attention output 1xDMODEL
        """
        BQ, TQ, _ = Q.shape
        BV, TV, _ = V.shape
        BK, TK, _ = K.shape
        BA, TA = A.shape
        Q_proj = self.Wq(Q).view(BQ, TQ, self.nheads, self.ldim).transpose(1, 2)
        K_proj = self.Wk(K).view(BK, TK, self.nheads, self.ldim).transpose(1, 2)
        V_proj = self.Wv(V).view(BV, TV, self.nheads, self.ldim).transpose(1, 2)
        A = A.repeat([1, TA]).reshape([BA, TA, TA]).transpose(1, 2)[:, None, :, :]
        K_proj = K_proj.permute(0, 1, 3, 2)
        x = to.matmul(Q_proj, K_proj) / self.ldim**0.5 + A
        x = to.matmul(self.dropout(self.softmax(x)), V_proj)
        x = x.transpose(1, 2).reshape([BA, TA, self.dimension])
        return self.Wo(x)


class MHAttention_Alibi(nn.Module):
    def __init__(self, model_dimension: int, nheads: int, length: int):
        super(MHAttention_Alibi, self).__init__()
        self.nheads = nheads
        self.dimension = model_dimension
        self.length = length
        self.ldim = int(model_dimension // nheads)
        self.softmax = nn.Softmax(-1)
        self.dropout = nn.Dropout(0.1)
        assert self.ldim * nheads == self.dimension
        self.slope = nn.Parameter(
            self.slopes(self.nheads, self.length), requires_grad=False
        )
        self.Wq = nn.Linear(model_dimension, model_dimension, bias=False)
        self.Wk = nn.Linear(model_dimension, model_dimension, bias=False)
        self.Wv = nn.Linear(model_dimension, model_dimension, bias=False)
        self.Wo = nn.Linear(model_dimension, model_dimension, bias=False)

    def slopes(self, nhead: int, length: int) -> to.Tensor:
        """Computes the slopes to penalize the attention scores

        Args:
            nhead (int): number of heads
            length (int): length of tokens input

        Returns:
            to.Tensor: slopes to penalize the attention
        """
        power_seq = 2 ** (-8 / nhead * to.arange(1, nhead + 1))
        dist = -to.abs(to.stack([to.arange(0, length) - j for j in range(length)]))
        penalties = to.stack([power * dist for power in power_seq])
        return penalties[None, :]


    def get_pre_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor):
        BQ, TQ, _ = Q.shape
        BK, TK, _ = K.shape
        BA, TA = A.shape
        Q_proj = self.Wq(Q).view(BQ, TQ, self.nheads, self.ldim).transpose(1, 2)
        K_proj = self.Wk(K).view(BK, TK, self.nheads, self.ldim).transpose(1, 2)
        A = A.repeat([1, TA]).reshape([BA, TA, TA]).transpose(1, 2)[:, None, :, :]
        K_proj = K_proj.permute(0, 1, 3, 2)
        x = (to.matmul(Q_proj, K_proj) + self.slope) / self.ldim**0.5 + A
        return x


    def get_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor):
        x = self.get_pre_attention(K, Q, A)
        return self.softmax(x)


    def forward(self, V: to.Tensor, K: to.Tensor, Q: to.Tensor, A: to.Tensor):
        """Scaled dot product attention mechanism

        Args:
            V (to.Tensor): Values in batch os size B, expected shape BxLxDMODEL
            K (to.Tensor): Keys in batch os size B, expected shape BxLxDMODEL
            Q (to.Tensor): Queries in batch os size B, expected shape BxLxDMODEL
            A (to.Tensor): Attention mask, expecter shape BxL
        Returns:
            to.Tensor: Attention output 1xDMODEL
        """
        BQ, TQ, _ = Q.shape
        BV, TV, _ = V.shape
        BK, TK, _ = K.shape
        BA, TA = A.shape
        Q_proj = self.Wq(Q).view(BQ, TQ, self.nheads, self.ldim).transpose(1, 2)
        K_proj = self.Wk(K).view(BK, TK, self.nheads, self.ldim).transpose(1, 2)
        V_proj = self.Wv(V).view(BV, TV, self.nheads, self.ldim).transpose(1, 2)
        A = A.repeat([1, TA]).reshape([BA, TA, TA]).transpose(1, 2)[:, None, :, :]
        K_proj = K_proj.permute(0, 1, 3, 2)
        x = (to.matmul(Q_proj, K_proj) + self.slope) / self.ldim**0.5 + A
        x = to.matmul(self.dropout(self.softmax(x)), V_proj)
        x = x.transpose(1, 2).reshape([BA, TA, self.dimension])
        return self.Wo(x)


class MHAttention_RoPE(nn.Module):
    def __init__(self, model_dimension: int, nheads: int, length: int):
        super(MHAttention_RoPE, self).__init__()
        self.nheads = nheads
        self.length = length
        self.dimension = model_dimension
        self.ldim = int(model_dimension // nheads)
        self.softmax = nn.Softmax(-1)
        self.dropout = nn.Dropout(0.1)
        assert self.ldim * nheads == self.dimension
        self.rotation = nn.Parameter(
            self.rotate(self.ldim, self.length), requires_grad=False
        )
        self.Wq = nn.Linear(model_dimension, model_dimension, bias=False)
        self.Wk = nn.Linear(model_dimension, model_dimension, bias=False)
        self.Wv = nn.Linear(model_dimension, model_dimension, bias=False)
        self.Wo = nn.Linear(model_dimension, model_dimension, bias=False)


    def get_pre_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor):
        BQ, TQ, _ = Q.shape
        BK, TK, _ = K.shape
        BA, TA = A.shape
        Q_proj = (
            1j
            * self.Wq(Q).view(BQ, TQ, self.nheads, self.ldim).transpose(1, 2)
            * self.rotation
        )
        K_proj = (
            1j
            * self.Wk(K).view(BK, TK, self.nheads, self.ldim).transpose(1, 2)
            * self.rotation
        )
        A = A.repeat([1, TA]).reshape([BA, TA, TA]).transpose(1, 2)[:, None, :, :]
        K_proj = K_proj.permute(0, 1, 3, 2)
        x = to.matmul(Q_proj, K_proj).real / self.ldim**0.5 + A
        return x


    def get_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor):
        x = self.get_pre_attention(K, Q, A)
        return self.softmax(x)


    def rotate(self, length: int, ldim: int) -> to.Tensor:
        """Returns rotation matrix to rotate vectors when computing
        the attentions of queries and keys

        Args:
            length (int): Length of the token array
            ldim (int): hidden dimension

        Returns:
            to.Tensor: Matrix to rotate the queries and keys
        """
        angles = 1e4 ** (-to.arange(0, ldim))
        mangles = to.stack([m * angles for m in range(1, length + 1)]).T
        cangles = to.cos(mangles) + 1j * to.sin(mangles)
        return cangles[None, None, :]


    def forward(self, V: to.Tensor, K: to.Tensor, Q: to.Tensor, A: to.Tensor):
        """Scaled dot product attention mechanism

        Args:
            V (to.Tensor): Values in batch os size B, expected shape BxLxDMODEL
            K (to.Tensor): Keys in batch os size B, expected shape BxLxDMODEL
            Q (to.Tensor): Queries in batch os size B, expected shape BxLxDMODEL
            A (to.Tensor): Attention mask, expecter shape BxL
        Returns:
            to.Tensor: Attention output 1xDMODEL
        """
        BQ, TQ, _ = Q.shape
        BV, TV, _ = V.shape
        BK, TK, _ = K.shape
        BA, TA = A.shape
        Q_proj = (
            1j
            * self.Wq(Q).view(BQ, TQ, self.nheads, self.ldim).transpose(1, 2)
            * self.rotation
        )
        K_proj = (
            1j
            * self.Wk(K).view(BK, TK, self.nheads, self.ldim).transpose(1, 2)
            * self.rotation
        )
        V_proj = self.Wv(V).view(BV, TV, self.nheads, self.ldim).transpose(1, 2)
        A = A.repeat([1, TA]).reshape([BA, TA, TA]).transpose(1, 2)[:, None, :, :]
        K_proj = K_proj.permute(0, 1, 3, 2)
        x = to.matmul(Q_proj, K_proj).real / self.ldim**0.5 + A
        x = to.matmul(self.dropout(self.softmax(x)), V_proj)
        x = x.transpose(1, 2).reshape([BA, TA, self.dimension])
        return self.Wo(x)
