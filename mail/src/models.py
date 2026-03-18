import torch as to
from torch import nn
from .attention import MHAttention, MHAttention_Alibi, MHAttention_RoPE
from .utils import positional_encoding
from transformers import RobertaModel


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


    def get_pre_attention(self,x: to.Tensor, a: to.Tensor):
        preAtt = self.multihead.get_pre_attention(x , x, a)
        return preAtt


    def get_attention(self,x: to.Tensor, a: to.Tensor):
        att = self.multihead.get_attention(x, x, a)
        return att


    def forward(self, x: to.Tensor, a: to.Tensor):
        y = self.multihead(x, x, x, a)
        x = self.normAttention(self.dropout1(y) + x)
        y = self.feed(x)
        x = self.normfeed(self.dropout2(y) + x)
        return x


class tranDecoderx1(nn.Module):
    def __init__(self, model_dimension: int, nheads: int, length: int, posEnc: str):
        super(tranDecoderx1, self).__init__()
        if posEnc == "alibi":
            self.multihead = MHAttention_Alibi(model_dimension, nheads, length)
            self.multihead2 = MHAttention_Alibi(model_dimension, nheads, length)
        elif posEnc == "rope":
            self.multihead = MHAttention_RoPE(model_dimension, nheads, length)
            self.multihead2 = MHAttention_RoPE(model_dimension, nheads, length)
        else:
            self.multihead = MHAttention(model_dimension, nheads)
            self.multihead2 = MHAttention(model_dimension, nheads)
        self.feed = feedForward(model_dimension)
        self.normAttention = nn.LayerNorm(model_dimension)
        self.normAttention2 = nn.LayerNorm(model_dimension)
        self.normfeed = nn.LayerNorm(model_dimension)
        self.dropout1 = nn.Dropout(p=0.3)
        self.dropout2 = nn.Dropout(p=0.3)
        self.dropout3 = nn.Dropout(p=0.3)


    def get_pre_attention(self, x: to.Tensor, y: to.Tensor, ax: to.Tensor, ay: to.Tensor):
        preAtt = self.multihead.get_pre_attention(x , x, ax)
        preAtt2 = self.multihead2.get_pre_attention(y , y, ay)
        return [preAtt, preAtt2]


    def get_attention(self, x: to.Tensor, y: to.Tensor, ax: to.Tensor, ay: to.Tensor):
        att = self.multihead.get_attention(x , x, ax)
        att2 = self.multihead2.get_attention(y , y, ay)
        return [att, att2]

    def forward(self, x: to.Tensor, y: to.Tensor, ax: to.Tensor, ay: to.Tensor):
        w = self.multihead(x, x, x, ax)
        w = self.normAttention(self.dropout1(w) + x)
        x = self.multihead2(y, y, w, ay)
        w = self.normAttention2(self.dropout2(x) + w)
        x = self.feed(w)
        x = self.normfeed(self.dropout3(x) + w)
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


class preEncoderNaive(nn.Module):
    def __init__(
        self,
        n_layers: int,
        bowsize: int,
        model_dimension: int,
        nheads: int,
        tokens_length: int,
        posEnc: str = "cos",
        relevant: bool = True,
    ):
        super(preEncoderNaive, self).__init__()
        self.embedding = languageEmbedding(
            bowsize, tokens_length, model_dimension, posEnc
        )
        if relevant:
            self.relevancies = relevancies(tokens_length)
        else:
            self.relevancies = antirelevancies()
        self.layers = nn.ModuleList(
            [
                tranEncoderx1(model_dimension, nheads, tokens_length, posEnc)
                for i in range(n_layers)
            ]
        )
        self.classifier = nn.Linear(model_dimension, bowsize)

    def forward(self, x: to.Tensor, a: to.Tensor):
        x = self.embedding(x)
        x = x * self.relevancies(x,a)[:, :, None]
        for layer in self.layers:
            x = layer(x, a)
        x = self.classifier(x)
        return x


class spamDetectorNaive(nn.Module):
    def __init__(
        self,
        n_layers: int,
        bow_size: int,
        model_size: int,
        nheads: int,
        tokens_length: int,
        clayers : int = 1,
        classe: int = 2,
        posEnc: str = "cos",
        relevant: bool = True
    ):
        super(spamDetectorNaive, self).__init__()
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
        self.classifier = spamClassifier(model_size, clayers, classe)
        self.length = tokens_length

    def get_pre_attention(self, x: to.Tensor, a: to.Tensor):
        x = self.embedding(x)
        y = self.relevant(x,a)[:, :, None]
        x = x*y
        preAtts = []
        for layer in self.layers:
            x = layer(x, a) *y
            preAtts.append(layer.get_pre_attention(x, a))
        return preAtts


    def get_attention(self, x: to.Tensor, a: to.Tensor):
        x = self.embedding(x)
        y = self.relevant(x,a)[:, :, None]
        x = x*y
        atts = []
        for layer in self.layers:
            x = layer(x, a) *y
            atts.append(layer.get_attention(x, a))
        return atts
    

    def get_feature_maps(self, x:to.Tensor, a: to.Tensor):
        x = self.embedding(x)
        y = self.relevant(x,a)[:, :, None]
        x = x*y
        atts = [x]
        for layer in self.layers:
            x = layer(x, a) *y
            atts.append(x)
        return to.stack(atts)


    def forward(self, x: to.Tensor, a: to.Tensor):
        x = self.embedding(x)
        y = self.relevant(x,a)[:, :, None]
        x = x*y
        for layer in self.layers:
            x = layer(x, a) *y
        x = self.classifier(x) 
        return x


class spamDetectorNaiveFeatures(spamDetectorNaive):
    def __init__(
        self,
        base : spamDetectorNaive
    ):
        vars(self).update(vars(base))

    def forward(self, x: to.Tensor, a: to.Tensor):
        x = self.embedding(x)
        y = self.relevant(x,a)[:, :, None]
        x = x* y
        for layer in self.layers:
            x = layer(x, a) *y
        x = self.classifier(x)
        y = y[:,:,0]
        y = (y-to.min(y))/(to.max(y)-to.min(y))
        return x , y


class preTransformer(nn.Module):
    def __init__(
        self,
        n_layers: int,
        bow_size: int,
        model_size: int,
        nheads: int,
        tokens_length: int,
        posEnc: str = "cos",
        relevant: bool = True,
    ):
        super(preTransformer, self).__init__()
        if relevant:
            self.relevancies = relevancies(tokens_length)
        else:
            self.relevancies = antirelevancies()
        self.embedding = languageEmbedding(bow_size, tokens_length, model_size, posEnc)
        self.memory = nn.Parameter(2 * to.rand([1, tokens_length, model_size]) - 1)
        self.layers_encoder = nn.ModuleList(
            [
                tranEncoderx1(model_size, nheads, tokens_length, posEnc)
                for i in range(n_layers)
            ]
        )
        self.layers_decoder = nn.ModuleList(
            [
                tranDecoderx1(model_size, nheads, tokens_length, posEnc)
                for _ in range(n_layers)
            ]
        )
        self.classifier = nn.Sequential(nn.Linear(model_size, bow_size))

    def forward(self, x: to.Tensor, a: to.Tensor):
        x = self.embedding(x)
        x = x * self.relevancies(x,a)[:, :, None]
        for layer in self.layers_encoder:
            x = layer(x, a)
        y = self.memory
        for layer in self.layers_decoder:
            y = layer(y, x, a, a)
        x = self.classifier(y)
        return x


class spamTransformer(nn.Module):
    def __init__(
        self,
        n_layers: int,
        bow_size: int,
        model_size: int,
        nheads: int,
        tokens_length: int,
        clayers: int = 1,
        classe: int = 2,
        posEnc: str = "cos",
    ):
        super(spamTransformer, self).__init__()
        self.embedding = languageEmbedding(bow_size, tokens_length, model_size, posEnc)
        self.memory = nn.Parameter(2 * to.rand([1, tokens_length, model_size]) - 1)
        self.layers_encoder = nn.ModuleList(
            [
                tranEncoderx1(model_size, nheads, tokens_length, posEnc)
                for _ in range(n_layers)
            ]
        )
        self.layers_decoder = nn.ModuleList(
            [
                tranDecoderx1(model_size, nheads, tokens_length, posEnc)
                for _ in range(n_layers)
            ]
        )
        self.classifier = spamClassifier(model_size, clayers, classe)

    def forward(self, x: to.Tensor, a: to.Tensor):
        x = self.embedding(x)
        for layer in self.layers_encoder:
            x = layer(x, a)
        y = self.memory
        for layer in self.layers_decoder:
            y = layer(y, x, a, a)
        x = self.classifier(y)
        return x


class preEncoder(nn.Module):
    def __init__(self, n_layers: int, bowsize: int, model_dimension: int, nheads: int):
        super(preEncoder, self).__init__()
        self.embedding = nn.Embedding(bowsize, model_dimension)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dimension, nhead=nheads
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.classifier = nn.Sequential(nn.Linear(model_dimension, bowsize))

    def forward(self, x: to.Tensor):
        x = self.embedding(x)
        x = self.transformer(x)
        x = self.classifier(x)
        return x


class spamDetector(nn.Module):
    def __init__(
        self,
        n_layers: int,
        tokens_length: int,
        model_dimension: int,
        nheads: int,
        bowsize: int,
        clayers: int =1,
        classe: int = 2,
    ):
        super(spamDetector, self).__init__()
        self.pE = nn.Parameter(
            positional_encoding(tokens_length, model_dimension), requires_grad=False
        )
        self.embedding = nn.Embedding(bowsize, model_dimension)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dimension, nhead=nheads
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.classifier = spamClassifier(model_dimension, clayers, classe)

    def forward(self, x: to.Tensor):
        x = x.long()
        x = self.embedding(x) + self.pE
        x = self.transformer(x)
        x = self.classifier(x)
        return x


class HRM(nn.Module):
    def __init__(
        self,
        n_layers: int,
        bow_size: int,
        model_size: int,
        nheads: int,
        tokens_length: int,
        lcycle: int = 2,
        hcycle: int = 2,
        clayers: int = 1,
        classe: int = 2,
        posEnc: str = "cos",
    ):
        super(HRM, self).__init__()
        self.embedding = languageEmbedding(bow_size, tokens_length, model_size, posEnc)
        self.hTF = nn.ModuleList(
            [
                tranEncoderx1(model_size, nheads, tokens_length, posEnc)
                for _ in range(n_layers)
            ]
        )
        self.lTF = nn.ModuleList(
            [
                tranEncoderx1(model_size, nheads, tokens_length, posEnc)
                for _ in range(n_layers)
            ]
        )
        self.zh = nn.Parameter(
            to.normal(
                to.zeros([1, tokens_length, model_size]),
                to.ones([1, tokens_length, model_size]),
            ),
            requires_grad=False,
        )
        self.zl = nn.Parameter(
            to.normal(
                to.zeros([1, tokens_length, model_size]),
                to.ones([1, tokens_length, model_size]),
            ),
            requires_grad=False,
        )
        self.classifier = spamClassifier(model_size, clayers, classe)
        self.lcycles = lcycle
        self.hcycles = hcycle

    def forward(self, x: to.Tensor, a: to.Tensor):
        x = self.embedding(x)
        z_L = self.zl
        z_H = self.zh
        with to.no_grad():
            for _H_step in range(self.hcycles):
                for _L_step in range(self.lcycles):
                    if not (
                        (_H_step == self.hcycles - 1) and (_L_step == self.lcycles - 1)
                    ):
                        for layer in self.lTF:
                            z_L = layer(z_L + z_H + x, a)
                if not (_H_step == self.hcycles - 1):
                    for layer in self.hTF:
                        z_H = layer(z_H + z_L, a)

        for layer in self.lTF:
            z_H = layer(z_L + z_H + x, a)
        for layer in self.hTF:
            z_L = layer(z_H + z_L, a)
        with to.no_grad():
            self.zh = nn.Parameter(z_H.detach())
            self.zl = nn.Parameter(z_L.detach())
        return self.classifier(z_H)


class preRobertaForSpamClassification(nn.Module):
    def __init__(
        self,
        length: int = 128,
        nlayers: int = 12,
        hidden: int = 512,
        nheads: int = 8,
        vocab_size: int = 50265,
    ):
        super().__init__()
        config = RobertaModel.from_pretrained("roberta-base").config
        config.vocab_size = vocab_size
        config.hidden_size = hidden
        config.num_attention_heads = nheads
        config.intermediate_size = int(4 * hidden)
        config.num_hidden_layers = nlayers
        config.max_position_embedding = length
        self.roberta = RobertaModel(config)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Sequential(nn.Linear(hidden, vocab_size))

    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        cls_output = outputs.last_hidden_state
        x = self.dropout(cls_output)
        logits = self.classifier(x)
        return logits


class RobertaForSpamClassification(nn.Module):
    def __init__(
        self,
        length: int = 128,
        nlayers: int = 12,
        nclasses: int = 2,
        hidden: int = 512,
        nheads: int = 8,
        vocab_size: int = 50265,
        pretrain: bool = True,
    ):
        super().__init__()
        if pretrain:
            self.roberta = RobertaModel.from_pretrained("roberta-base")
        else:
            config = RobertaModel.from_pretrained("roberta-base").config
            config.vocab_size = vocab_size
            config.hidden_size = hidden
            config.num_attention_heads = nheads
            config.intermediate_size = int(4 * hidden)
            config.num_hidden_layers = nlayers
            config.max_position_embedding = length
            self.roberta = RobertaModel(config)

        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Conv1d(length, 1, 3, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(hidden, nclasses),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        cls_output = outputs.last_hidden_state
        x = self.dropout(cls_output)
        logits = self.classifier(x)
        return logits


class DenseClassifier(nn.Module):
    def __init__(
        self,
        bow_size: int,
        model_size: int,
        tokens_length: int,
        clayers : int = 1,
        classe: int = 2,
        posEnc: str = "cos",
        relevant: bool = True
    ):
        super(DenseClassifier, self).__init__()
        if relevant:
            self.relevant = relevancies(tokens_length)
        else:
            self.relevant = antirelevancies()
        self.embedding = languageEmbedding(bow_size, tokens_length, model_size, posEnc)
        self.classifier = spamClassifier(model_size, clayers, classe)
        self.length = tokens_length
    

    def forward(self, x, a):
        x = self.embedding(x)
        y = self.relevant(x,a)[:, :, None]
        x = x*y
        x = self.classifier(x)
        return x


class DenseClassifierWrapp(DenseClassifier):

    def __init__(self, base: DenseClassifier):
        vars(self).update(vars(base))


    def forward(self, x: to.Tensor, a: to.Tensor):
        x = self.embedding(x)
        y = self.relevant(x,a)[:, :, None]
        x = x*y
        x = self.classifier(x)
        y = y[:,:,0]
        y = (y-to.min(y))/(to.max(y)-to.min(y))
        return x , y