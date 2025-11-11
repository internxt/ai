import torch as to
from torch import nn
from vit_utils import pos_encode
from vit_attention import MHAttention

class relevancies(nn.Module):

    def __init__(self, partitions: int, hidden:int):
        super(relevancies,self).__init__()
        self.partitions = partitions
        self.hidden = hidden
        self.weights = nn.Linear(partitions,partitions,bias=False)

    def forward(self,x: to.Tensor) -> to.Tensor:
        """x it is assumed to be the input for a transformer, ie, [batch,length,hidden] is the shape of the input

        Args:
            x (to.Tensor): input for the transformer

        Returns:
            to.Tensor: relevancies in shape [batch,length]
        """
        x = self.weights(x.transpose(1,2))
        x = to.sum(x**2,dim=1)
        return 1-to.exp(-x)

class visualEmbedding(nn.Module):

    def __init__(self, partitions: int, division: int = 16,channels: int= 4, hidden: int = 256):
        super(visualEmbedding,self).__init__()
        self.length = int(division**2*channels)
        self.embed = nn.Linear(self.length,hidden)
        self.pe = pos_encode(partitions,hidden)
        self.fss = relevancies(self.length,hidden)

    def get_saliencies(self, x: to.Tensor) -> to.Tensor:
        x = self.embed(x)+self.pe
        return self.fss(x)

    def forward(self,x)-> to.Tensor:
        x = self.embed(x)+self.pe
        x = x*self.fss(x)[:,:,None]
        return x
    
class languageEmbedding(nn.Module):

    def __init__(self,language_size: int, tokens_lenght: int,model_dimension:int):
        super(languageEmbedding,self).__init__()
        self.pE = nn.Parameter(pos_encode(tokens_lenght,model_dimension),requires_grad=False)
        self.inputEmbedding = nn.Parameter(2*to.rand([language_size,model_dimension])-1)
        self.fss = relevancies(tokens_lenght,model_dimension)

    def forward(self,indexes: to.Tensor):
        x = self.inputEmbedding[indexes]+self.pE
        x = x*self.fss(x)[:,:,None]
        return x

    def get_saliencies(self,indexes):
        x = self.inputEmbedding[indexes]+self.pE
        return self.fss(x)

class feedForward(nn.Module):

    def __init__(self,model_dimension):
        super(feedForward,self).__init__()
        self.sequence = nn.Sequential(nn.Linear(model_dimension,model_dimension*4),
                                      nn.GELU(),
                                      nn.Linear(model_dimension*4,model_dimension))

    def forward(self,x: to.Tensor):
        return self.sequence(x)

class tranEncoderx1(nn.Module):

    def __init__(self,model_dimension:int, nheads:int, prob: bool = False):
        super(tranEncoderx1,self).__init__()
        self.multihead = MHAttention(model_dimension, nheads, prob)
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

    def __init__(self,model_dimension:int, nheads:int, prob: bool=False):
        super(tranDecoderx1,self).__init__()
        self.multihead = MHAttention(model_dimension, nheads, prob)
        self.multihead2 = MHAttention(model_dimension, nheads, prob)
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

class ViT(nn.Module):

    def __init__(self,n_layers: int, partitions: int, division: int = 16,
                 channels: int= 4, hidden: int = 256, nheads: int = 8,
                 language_size: int = 7000, prob: bool = False):
        super(ViT,self).__init__()
        self.length = int(division**2*channels)
        self.visual_embedding  = visualEmbedding(partitions, division, channels, hidden)
        self.language_embedding = languageEmbedding(language_size,partitions, hidden)
        self.memory =  nn.Parameter(2*to.rand([1,self.length,hidden])-1)
        self.layers_encoder = nn.ModuleList([tranEncoderx1(hidden, nheads, prob)for _ in range(n_layers)])
        self.layers_decoder = nn.ModuleList([tranDecoderx1(hidden, nheads, prob) for _ in range(n_layers)])

    def forward(self, x:to.Tensor, y: to.Tensor) -> to.Tensor:
        x = self.visual_embedding(x)
        y = self.language_embedding(y)
        for layer in self.layers_encoder:
            x = layer(x)
        for layer in self.layers_decoder:
            y = layer(y,x)
        return y
    
class ViT_BERT(nn.Module):

    def __init__(self,n_layers: int, partitions: int, division: int = 16,
                 channels: int= 4, hidden: int = 256, nheads: int = 8,
                 prob: bool = False):
        super(ViT_BERT,self).__init__()
        self.length = int(division**2*channels)
        self.embedding  = visualEmbedding(partitions, division, channels, hidden)
        self.memory =  nn.Parameter(2*to.rand([1,self.length,hidden])-1)
        self.layers_encoder = nn.ModuleList([tranEncoderx1(hidden, nheads, prob)for _ in range(n_layers)])

    def forward(self, x:to.Tensor) -> to.Tensor:
        x = self.embedding(x)
        for layer in self.layers_encoder:
            x = layer(x)
        return x

class ViT_BERTclass(nn.Module):

    def __init__(self, nlayers: int, nheads: int, partition: int,
                 division: int, channels: int, hidden: int, 
                 classes: int, prob: bool = False):
        super(ViT_BERTclass,self).__init__()
        self.partition = partition
        self.hidden = hidden
        self.classes = classes
        self.vitbert = ViT_BERT(nlayers,partition,division,channels,hidden,nheads,prob)
        self.classifier = nn.Sequential(
            nn.Conv1d(self.partition,1,3,1,1),
            nn.Flatten(),
            nn.Linear(hidden,hidden//2),
            nn.ReLU(),
            nn.Linear(hidden//2,2*classes),
            nn.ReLU(),
            nn.Linear(2*classes,classes),
        )

    def forward(self, x: to.Tensor)-> to.Tensor:
        x = self.vitbert(x)
        return self.classifier(x)

class unet(nn.Module): # (W−K+2P)/S+1

    def __init__(self,channels:int = 4):
        super(unet,self).__init__()
        self.level1l = nn.Sequential(
            nn.Conv2d(channels,8,3,padding=1),
            nn.Conv2d(8,8,3,1,1))
        self.level2l = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(8,16,3,1,1),
            nn.Conv2d(16,16,3,1,1))
        self.level3l = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,1,1),
            nn.Conv2d(32,32,3,1,1))
        self.level4l = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,1,1),
            nn.Conv2d(64,64,3,1,1))
        self.down = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,1,1))
        self.level4r = nn.Sequential(
            nn.Conv2d(128,128,3,1,1),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128,64,3,1,1))
        self.level3r = nn.Sequential(
            nn.Conv2d(128,64,3,1,1),
            nn.Conv2d(64,64,3,1,1),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64,32,3,1,1))
        self.level2r = nn.Sequential(
            nn.Conv2d(64,32,3,1,1),
            nn.Conv2d(32,32,3,1,1),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(32,16,3,1,1))
        self.level1r = nn.Sequential(
            nn.Conv2d(32,16,3,1,1),
            nn.Conv2d(16,16,3,1,1),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(16,8,3,1,1),
            nn.Conv2d(8,channels,3,1,1))
        
    def forward(self,x):
        xl1 = self.level1l(x)
        xl2 = self.level2l(xl1)
        xl3 = self.level3l(xl2)
        xl4 = self.level4l(xl3)
        xd = self.down(xl4)
        x = self.level4r(xd)
        x = to.concatenate([xl4,x],dim=1)
        x = self.level3r(x)
        x = to.concatenate([xl3,x],dim=1)
        x = self.level2r(x)
        x = to.concatenate([xl2,x],dim=1)
        x = self.level1r(x)
        return x

