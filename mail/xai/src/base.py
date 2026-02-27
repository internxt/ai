import torch as to
from torch import nn


def positional_encoding(length: int, model_dimension: int) -> to.Tensor:
    """Creates the positional encoding required by the transformer

    Args:
        length (int): lenght of the input sequence
        model_dimension (int): model dimension

    Returns:
        to.Tensor: Positional embedding
    """
    position = to.arange(1, length + 1, 1)
    positionalEnbedding = to.stack(
        [
            to.sin(position / (1e4 ** (i / model_dimension)))
            if i % 2 == 0
            else to.cos(position / (1e4 ** ((i - 1) / model_dimension)))
            for i in range(model_dimension)
        ]
    ).transpose(0, 1)
    return positionalEnbedding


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


    def get_pre_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor, U: to.Tensor):
        BQ, TQ, _ = Q.shape
        BK, TK, _ = K.shape
        BA, TA = A.shape
        Q_proj = self.Wq(Q).view(BQ, TQ, self.nheads, self.ldim).transpose(1, 2)
        K_proj = self.Wk(K).view(BK, TK, self.nheads, self.ldim).transpose(1, 2)
        A = A.repeat([1, TA]).reshape([BA, TA, TA]).transpose(1, 2)[:, None, :, :]
        K_proj = K_proj.permute(0, 1, 3, 2)
        x = U*to.matmul(Q_proj, K_proj) / self.ldim**0.5 + A
        return x


    def get_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor, U: to.Tensor):
        x = self.get_pre_attention(K, Q, A, U)
        return self.softmax(x)


    def forward(self, V: to.Tensor, K: to.Tensor, Q: to.Tensor, A: to.Tensor, U:to.Tensor):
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
        x = U*to.matmul(Q_proj, K_proj) / self.ldim**0.5 + A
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


    def get_pre_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor, U: to.Tensor):
        BQ, TQ, _ = Q.shape
        BK, TK, _ = K.shape
        BA, TA = A.shape
        Q_proj = self.Wq(Q).view(BQ, TQ, self.nheads, self.ldim).transpose(1, 2)
        K_proj = self.Wk(K).view(BK, TK, self.nheads, self.ldim).transpose(1, 2)
        A = A.repeat([1, TA]).reshape([BA, TA, TA]).transpose(1, 2)[:, None, :, :]
        K_proj = K_proj.permute(0, 1, 3, 2)
        x = U*(to.matmul(Q_proj, K_proj) + self.slope) / self.ldim**0.5 + A
        return x


    def get_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor, U: to.Tensor):
        x = self.get_pre_attention(K, Q, A, U)
        return self.softmax(x)


    def forward(self, V: to.Tensor, K: to.Tensor, Q: to.Tensor, A: to.Tensor, U: to.Tensor):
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
        x = U*(to.matmul(Q_proj, K_proj) + self.slope) / self.ldim**0.5 + A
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


    def get_pre_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor, U: to.Tensor):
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
        x = U*to.matmul(Q_proj, K_proj).real / self.ldim**0.5 + A
        return x


    def get_attention(self, K: to.Tensor, Q: to.Tensor, A: to.Tensor, U: to.Tensor):
        x = self.get_pre_attention(K, Q, A, U)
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


    def forward(self, V: to.Tensor, K: to.Tensor, Q: to.Tensor, A: to.Tensor, U: to.Tensor):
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
        x = U*to.matmul(Q_proj, K_proj).real / self.ldim**0.5 + A
        x = to.matmul(self.dropout(self.softmax(x)), V_proj)
        x = x.transpose(1, 2).reshape([BA, TA, self.dimension])
        return self.Wo(x)


class antirelevancies(nn.Module):

    def __init__(self):
        super(antirelevancies, self).__init__()
        self.relu = nn.ReLU()

    def forward(self, x: to.Tensor, m: to.Tensor) -> to.Tensor:
        """x it is assumed to be the input for a transformer, ie, [batch,length,hidden] returns a vector of zeros of the same size of the input

        Args:
            x (to.Tensor): input for the transformer
            m (to.Tensor): Binary mask

        Returns:
            to.Tensor: relevancies in shape [batch,length]
        """
        return self.relu(-1 * to.abs(m))


class relevancies(nn.Module):
    def __init__(self, length: int):
        super(relevancies, self).__init__()
        self.length = length
        self.weights = nn.Linear(length, length, bias=False)

    def forward(self, x: to.Tensor, m: to.Tensor) -> to.Tensor:
        """x it is assumed to be the input for a transformer, ie, [batch,length,hidden] is the shape of the input

        Args:
            x (to.Tensor): input for the transformer
            m (to.Tensor): Binary mask

        Returns:
            to.Tensor: relevancies in shape [batch,length]
        """
        x = self.weights(x.transpose(1,2))
        x = to.sum(x**2,dim=1)
        x = to.exp(m) * (1-to.exp(-x))
        return x


class languageEmbedding(nn.Module):
    def __init__(
        self,
        language_size: int,
        tokens_lenght: int,
        model_dimension: int,
        posEnc: str = "cos"
    ):
        super(languageEmbedding, self).__init__()
        if "cos" == posEnc:
            self.pE = nn.Parameter(
                positional_encoding(tokens_lenght, model_dimension), requires_grad=False
            )
        elif "abs":
            self.pE = nn.Parameter(
                positional_encoding(tokens_lenght, model_dimension), requires_grad=True
            )
        else:
            self.pE = nn.Parameter(
                to.zeros([tokens_lenght, model_dimension]), requires_grad=False
            )
        self.inputEmbedding = nn.Parameter(
            2 * to.rand([language_size, model_dimension]) - 1
        )

    def forward(self, indexes: to.Tensor):
        return self.inputEmbedding[indexes] + self.pE


class feedForward(nn.Module):
    def __init__(self, model_dimension):
        super(feedForward, self).__init__()
        self.sequence = nn.Sequential(
            nn.Linear(model_dimension, model_dimension * 4),
            nn.GELU(),
            nn.Linear(model_dimension * 4, model_dimension),
        )

    def forward(self, x: to.Tensor):
        return self.sequence(x)


class tranEncoderx1(nn.Module):
    
    def __init__(
        self, model_dimension: int, nheads: int, length: int, posEnc: str = "cos"
    ):
        super(tranEncoderx1, self).__init__()
        if posEnc == "alibi":
            self.multihead = MHAttention_Alibi(model_dimension, nheads, length)
        elif posEnc == "rope":
            self.multihead = MHAttention_RoPE(model_dimension, nheads, length)
        else:
            self.multihead = MHAttention(model_dimension, nheads)
        self.feed = feedForward(model_dimension)
        self.normAttention = nn.LayerNorm(model_dimension)
        self.normfeed = nn.LayerNorm(model_dimension)
        self.dropout1 = nn.Dropout(p=0.3)
        self.dropout2 = nn.Dropout(p=0.3)


    def get_pre_attention(self,x: to.Tensor, a: to.Tensor, u: to.Tensor):
        preAtt = self.multihead.get_pre_attention(x , x, a, u)
        return preAtt


    def get_attention(self,x: to.Tensor, a: to.Tensor, u: to.Tensor):
        att = self.multihead.get_attention(x, x, a, u)
        return att


    def forward(self, x: to.Tensor, a: to.Tensor, u: to.Tensor):
        y = self.multihead(x, x, x, a, u)
        x = self.normAttention(self.dropout1(y) + x)
        y = self.feed(x)
        x = self.normfeed(self.dropout2(y) + x)
        return x


class spamClassifier(nn.Module):
    def __init__(self, model_dimension: int, layers: int = 1,classes: int = 2):
        super(spamClassifier, self).__init__()
        assert model_dimension%2**layers == 0
        self.classifier = nn.ModuleList([
            nn.Sequential(nn.Linear(model_dimension//(2**i),model_dimension//(2**(i+1))),
                          nn.GELU(),
                          nn.Dropout(0.3)
                          )
                          for i in range(layers)])
        self.final = nn.Linear(model_dimension//2**(layers),classes)

    def forward(self, x):
        x = to.mean(x,dim=1)
        for layer in self.classifier:
            x = layer(x)
        return self.final(x)


class BERT(nn.Module):
    def __init__(
        self,
        n_layers: int,
        bow_size: int,
        model_size: int,
        nheads: int,
        tokens_length: int,
        posEnc: str = "cos",
        relevant: bool = True
    ):
        super(BERT, self).__init__()
        if relevant:
            self.relevant = relevancies(tokens_length)
        else:
            self.relevant = antirelevancies()
        self.embedding = languageEmbedding(bow_size, tokens_length, model_size, posEnc)
        self.layers = nn.ModuleList(
            [
                tranEncoderx1(model_size, nheads, tokens_length, posEnc)
                for i in range(n_layers)
            ]
        )
        self.length = tokens_length
        self.nlayers = n_layers
        self.bowsize = bow_size
        self.nhidden = model_size
        self.ntokens = tokens_length
        self.posenc = posEnc
        self.dummy_param = nn.Parameter(to.empty(0))


    def get_pre_attention(self, x: to.Tensor, a: to.Tensor, u: to.Tensor = to.Tensor([1.0])):
        u = u.to(self.dummy_param.device)
        x = self.embedding(x)
        y = self.relevant(x,a)[:, :, None]
        x = x*y
        preAtts = []
        for layer in self.layers:
            x = layer(x, a, u) *y
            preAtts.append(layer.get_pre_attention(x, a, u))
        return to.stack(preAtts)


    def get_attention(self, x: to.Tensor, a: to.Tensor, u: to.Tensor = to.Tensor([1.0])):
        u = u.to(self.dummy_param.device)
        x = self.embedding(x)
        y = self.relevant(x, a)[:, :, None]
        x = x * y
        atts = []
        for layer in self.layers:
            x = layer(x, a, u) * y
            atts.append(layer.get_attention(x, a, u))
        return to.stack(atts)
    

    def get_feature_maps(self, x:to.Tensor, a: to.Tensor, u: to.Tensor = to.Tensor([1.0])):
        u = u.to(self.dummy_param.device)
        x = self.embedding(x)
        y = self.relevant(x,a)[:, :, None]
        x = x * y
        atts = []
        for layer in self.layers:
            x = layer(x, a, u) * y
            atts.append(x)
        return to.stack(atts)


    def forward(self, x: to.Tensor, a: to.Tensor, u: to.Tensor = to.Tensor([1.0])):
        u = u.to(self.dummy_param.device)
        x = self.embedding(x)
        y = self.relevant(x,a)[:, :, None]
        x = x*y
        for layer in self.layers:
            x = layer(x, a, u) *y
        return x


class BERT_class(BERT):
    def __init__(
        self,
        base : BERT,
        clayers : int = 1,
        classe: int = 2,
    ):
        vars(self).update(vars(base))
        self.classifier = spamClassifier(self.nhidden, clayers, classe)
        self.nclasses = classe
        self.nclayers = clayers

    def forward_embeds(self, x: to.Tensor, a: to.Tensor,  u: to.Tensor = to.Tensor([1.0])):
        u = u.to(self.dummy_param.device)
        y = self.relevant(x,a)[:, :, None]
        x = x*y
        for layer in self.layers:
            x = layer(x, a, u) *y
        x = self.classifier(x)
        return x

    def forward(self, x: to.Tensor, a: to.Tensor,  u: to.Tensor = to.Tensor([1.0])):
        u = u.to(self.dummy_param.device)
        x = self.embedding(x)
        y = self.relevant(x,a)[:, :, None]
        x = x*y
        for layer in self.layers:
            x = layer(x, a, u) *y
        x = self.classifier(x)
        return x
