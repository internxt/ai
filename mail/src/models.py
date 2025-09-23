import torch as to
from torch import nn
from attention import MHAttention
from utils import positional_encoding

class languageEmbedding(nn.Module):

    def __init__(self,language_size: int, tokens_lenght: int,model_dimension:int):
        super(languageEmbedding,self).__init__()
        self.pE = nn.Parameter(positional_encoding(tokens_lenght,model_dimension),requires_grad=False)
        self.inputEmbedding = nn.Parameter(2*to.rand([language_size,model_dimension])-1)
    
    def forward(self,indexes: to.Tensor):
        return self.inputEmbedding[indexes]+self.pE

class tranEncoderx1(nn.Module):

    def __init__(self,model_dimension:int, nheads:int, ntokens:int):
        super(tranEncoderx1,self).__init__()
        self.multihead = MHAttention(model_dimension, nheads, ntokens)
        self.feed = feedForward(model_dimension)
        self.normAttention = nn.LayerNorm(model_dimension)
        self.normfeed = nn.LayerNorm(model_dimension)
        self.dropout1 = nn.Dropout(p=0.1)
        self.dropout2 = nn.Dropout(p=0.1)

    def forward(self,x: to.Tensor):
        y = self.multihead(x,x,x)
        x = self.normAttention(self.dropout1(y)+x)
        y = self.feed(x)
        x = self.normfeed(self.dropout2(y)+x)
        return x

class tranDecoderx1(nn.Module):

    def __init__(self,model_dimension:int, nheads:int, ntokens:int):
        super(tranDecoderx1,self).__init__()
        self.multihead = MHAttention(model_dimension, nheads, ntokens)
        self.multihead2 = MHAttention(model_dimension, nheads, ntokens)
        self.feed = feedForward(model_dimension)
        self.normAttention = nn.LayerNorm(model_dimension)
        self.normAttention2 = nn.LayerNorm(model_dimension)
        self.normfeed = nn.LayerNorm(model_dimension)
        self.dropout1 = nn.Dropout(p=0.1)
        self.dropout2 = nn.Dropout(p=0.1)
        self.dropout3 = nn.Dropout(p=0.1)

    def forward(self,x: to.Tensor,y:to.tensor):
        w = self.multihead(x,x,x)
        w = self.normAttention(self.dropout1(w)+x)
        x = self.multihead2(y,y,w)
        w = self.normAttention2(self.dropout2(x)+w)
        x = self.feed(w)
        x = self.normfeed(self.dropout3(x)+w)
        return x

class feedForward(nn.Module):

    def __init__(self,model_dimension):
        super(feedForward,self).__init__()
        self.sequence = nn.Sequential(nn.Linear(model_dimension,model_dimension*4),
                                      nn.GELU(),
                                      nn.Linear(model_dimension*4,model_dimension))

    def forward(self,x: to.Tensor):
        return self.sequence(x)

class spamClassifier(nn.Module):

    def __init__(self,tokens_length:int, model_dimension: int):
        super(spamClassifier,self).__init__()
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Sequential(nn.Conv1d(tokens_length,1,3,padding=1),
                                        nn.GELU(),
                                        nn.Flatten(),
                                        nn.Linear(model_dimension, 2))

    def forward(self,x):
        return self.classifier(self.dropout(x))

class preEncoderNaive(nn.Module):

    def __init__(self,n_layers: int,bowsize:int,model_dimension:int,nheads:int,tokens_length :int ):
        super(preEncoderNaive,self).__init__()
        self.embedding = languageEmbedding(bowsize,tokens_length,model_dimension)
        self.layers = nn.ModuleList([tranEncoderx1(model_dimension,nheads,tokens_length) for i in range(n_layers)])
        self.classifier = nn.Linear(model_dimension,bowsize)
    
    def forward(self,x:to.Tensor):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        x = self.classifier(x)
        return x

class spamDetectorNaive(nn.Module):

    def __init__(self,n_layers: int,bow_size:int,model_size:int, nheads: int, tokens_length:int):
        super(spamDetectorNaive,self).__init__()
        self.embedding = languageEmbedding(bow_size,tokens_length,model_size)
        self.layers = nn.ModuleList([tranEncoderx1(model_size,nheads,tokens_length) for i in range(n_layers)])
        self.classifier = spamClassifier(tokens_length,model_size)
    
    def forward(self,x:to.Tensor):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        x = self.classifier(x)
        return x

class preTransformer(nn.Module):

    def __init__(self,n_layers: int,bow_size:int,model_size:int, nheads: int, tokens_length:int):
        super(preTransformer,self).__init__()
        self.embedding  = languageEmbedding(bow_size,tokens_length,model_size)
        self.memory =  nn.Parameter(2*to.rand([1,tokens_length,model_size])-1)
        self.layers_encoder = nn.ModuleList([tranEncoderx1(model_size,nheads,tokens_length)for i in range(n_layers)])
        self.layers_decoder = nn.ModuleList([tranDecoderx1(model_size,nheads,tokens_length) for _ in range(n_layers)])
        self.classifier = nn.Sequential(nn.Linear(model_size,bow_size))

    def forward(self,x:to.Tensor):
        x = self.embedding(x)
        for layer in self.layers_encoder:
            x = layer(x)
        y = self.memory
        for layer in self.layers_decoder:
            y = layer(y,x)
        x = self.classifier(y)
        return x

class spamDetectorSMS(nn.Module):
    def __init__(self,n_layers: int,bow_size:int,model_size:int, nheads: int, tokens_length:int):
        super(spamDetectorSMS,self).__init__()
        self.embedding  = languageEmbedding(bow_size,tokens_length,model_size)
        self.memory =  nn.Parameter(2*to.rand([1,tokens_length,model_size])-1)
        self.layers_encoder = nn.ModuleList([tranEncoderx1(model_size,nheads,tokens_length)for _ in range(n_layers)])
        self.layers_decoder = nn.ModuleList([tranDecoderx1(model_size,nheads,tokens_length) for _ in range(n_layers)])
        self.classifier = spamClassifier(tokens_length,model_size)
    
    def forward(self,x:to.Tensor):
        x = self.embedding(x)
        for layer in self.layers_encoder:
            x = layer(x)
        y = self.memory
        for layer in self.layers_decoder:
            y = layer(y,x)
        x = self.classifier(y)
        return x

class preEncoder(nn.Module):

    def __init__(self,n_layers: int,bowsize: int, model_dimension: int, nheads:int ):
        super(preEncoder,self).__init__()
        self.embedding = nn.Embedding(bowsize, model_dimension)
        encoder_layer = nn.TransformerEncoderLayer(d_model=model_dimension, nhead=nheads)
        self.transformer =  nn.TransformerEncoder(encoder_layer, num_layers=n_layers) 
        self.classifier = nn.Sequential(nn.Linear(model_dimension,bowsize))
    
    def forward(self,x:to.Tensor):
        x = self.embedding(x)
        x = self.transformer(x)
        x = self.classifier(x)
        return x

class spamDetector(nn.Module):

    def __init__(self,n_layers: int, tokens_length: int, model_dimension:int, nheads:int, bowsize:int):
        super(spamDetector,self).__init__()
        self.pE = nn.Parameter(positional_encoding(tokens_length,model_dimension),requires_grad=False)
        self.embedding = nn.Embedding(bowsize,model_dimension)
        encoder_layer = nn.TransformerEncoderLayer(d_model=model_dimension, nhead=nheads)
        self.transformer =  nn.TransformerEncoder(encoder_layer, num_layers=n_layers) 
        self.classifier = spamClassifier(tokens_length,model_dimension)
    
    def forward(self,x:to.Tensor):
        x = x.long()
        x = self.embedding(x)+self.pE
        x = self.transformer(x)
        x = self.classifier(x)
        return x

class GaussianMixtureI(nn.Module):

    def __init__(self,nclusters: int,nfeatures:int):
        super(GaussianMixtureI,self).__init__()
        self.ncluster = nclusters
        self.nfeatures= nfeatures
        self.weights = to.ones(nclusters)/nclusters
        self.means = 2*to.rand([nclusters,nfeatures])-1
        self.sigmas2 = (1+to.rand([nclusters,nfeatures]))**2
        self.norm = nn.BatchNorm1d(self.nfeatures)

    def logarg(self,x:to.Tensor):
        return to.sum(-0.5*(to.log(2*to.pi*self.sigmas2)+(x[:,None,:]-self.means)**2/self.sigmas2),dim=2) +to.log(self.weights)[None,:]

    def hidden(self,x: to.Tensor):
        args = self.logarg(x)
        logz = args-to.logsumexp(args,dim=1)[:,None]
        return to.exp(logz)

    def logprob_instance(self,x:to.Tensor):
        x = self.norm(x)
        args= self.logarg(x)
        return to.logsumexp(args,dim=1)

    def logprob(self,x:to.Tensor):
        return to.sum(self.logprob_instance(x))

    def update(self,x:to.tensor):
        x = self.norm(x)
        aposteriori = self.hidden(x)
        sumzt = to.sum(aposteriori,dim=0)
        sumxzt = to.sum(x[:,None,:]*aposteriori[:,:,None],dim=0)
        self.weights = sumzt/len(x)
        self.means = sumxzt/sumzt[:,None]
        summzt = to.sum((x[:,None,:]-self.means[None,:,:])**2*aposteriori[:,:,None],dim=0)
        self.sigmas2 = summzt/sumzt[:,None]

    def forward(self,x:to.Tensor):
        x = self.norm(x)
        x = self.logprob_instance(x)
        return to.argmax(x,dim=1)

class SVM(nn.Module):

    def __init__(self, input_dim :int,hidden_dim :int,power: float):
        super(SVM,self).__init__()
        self.base = nn.Parameter(2*to.rand([hidden_dim,input_dim])-1)
        self.bias = nn.Parameter(to.Tensor([0.1]))
        self.coeff = nn.Parameter(2*to.rand([hidden_dim,1])-1)
        self.power = power

    def kernel(self,x):
        return (to.matmul(self.base,x)+1)**self.power

    def forward(self,x):
        x = x.transpose(-1,-2)
        return to.sum(self.coeff*self.kernel(x),dim=0)+self.bias

class prespam_CNN(nn.Module):

    def __init__(self,n_layers: int,bowsize:int,model_dimension:int,nheads:int,tokens_length :int):
        super(prespam_CNN,self).__init__()
        self.embedding  = languageEmbedding(bowsize,tokens_length,model_dimension)
        self.encoder    =  nn.ModuleList([tranEncoderx1(model_dimension,nheads,tokens_length) for i in range(n_layers)])
        self.classi     = nn.Linear(model_dimension,bowsize)
    
    def forward(self,x:to.Tensor):
        x = self.embedding(x)
        for layer in self.encoder:
            x = layer(x)
        x = self.classi(x)
        return x

class spam_CNN(nn.Module):

    def __init__(self,n_layers: int,bow_size:int,model_size:int, nheads: int, tokens_length:int):
        super(spam_CNN,self).__init__()
        self.embedding  = languageEmbedding(bow_size,tokens_length,model_size)
        self.tham  =  nn.ModuleList([tranEncoderx1(model_size,nheads,tokens_length) for i in range(n_layers)])
        self.tspam =  nn.ModuleList([tranEncoderx1(model_size,nheads,tokens_length)for i in range(n_layers)])
        self.rspam = nn.Sequential(nn.Linear(model_size,1,bias=False),
                                    nn.GELU(),
                                    nn.Flatten(1),
                                    nn.Linear(tokens_length,1),
                                    nn.GELU())
        self.rham= nn.Sequential(nn.Linear(model_size,1,bias=False),
                                    nn.GELU(),
                                    nn.Flatten(1),
                                    nn.Linear(tokens_length,1),
                                    nn.GELU())
        
    def forward(self,x: to.Tensor):
        x = self.embedding(x)
        y = to.clone(x)
        for layer in self.tham:
            y = layer(y)
        y = self.rham(y)
        z = to.clone(x)
        for layer in self.tspam:
            z = layer(z)
        z = self.rspam(z)
        return to.concat((y,z),dim=1)

class HRM(nn.Module):

    def __init__(self,n_layers: int,bow_size:int,model_size:int, 
                 nheads: int, tokens_length:int, lcycle : int =2, hcycle: int=2):
        super(HRM,self).__init__()
        self.embedding  = languageEmbedding(bow_size,tokens_length,model_size,True)
        self.hTF = nn.ModuleList([tranEncoderx1(model_size,nheads,tokens_length)for _ in range(n_layers)])
        self.lTF = nn.ModuleList([tranEncoderx1(model_size,nheads,tokens_length)for _ in range(n_layers)])
        self.zh = nn.Parameter(to.normal(
            to.zeros([1,tokens_length,model_size]),
            to.ones([1,tokens_length,model_size]),
        ),requires_grad=False)
        self.zl = nn.Parameter(to.normal(
            to.zeros([1,tokens_length,model_size]),
            to.ones([1,tokens_length,model_size]),
        ),requires_grad=False)
        self.classifier = spamClassifier(tokens_length,model_size)
        self.lcycles =  lcycle
        self.hcycles =  hcycle

    def forward(self,x: to.Tensor):
        x = self.embedding(x)
        z_L = self.zl
        z_H = self.zh
        with to.no_grad():
            for _H_step in range(self.hcycles):
                for _L_step in range(self.lcycles):
                    if not ((_H_step == self.hcycles - 1) and (_L_step == self.lcycles- 1)):
                        for layer in self.lTF:
                            z_L = layer(z_L+z_H + x)
                if not (_H_step == self.hcycles - 1):
                    for layer in self.hTF:
                        z_H = layer(z_H+z_L)
        
        for layer in self.lTF:
            z_H = layer(z_L+ z_H + x)
        for layer in self.hTF:
            z_L = layer(z_H+ z_L)
        with to.no_grad():
            self.zh = nn.Parameter(z_H.detach())
            self.zl = nn.Parameter(z_L.detach())
        return self.classifier(z_H)
