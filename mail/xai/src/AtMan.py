import torch as to
from xai.src.base import BERT_class
from torch import nn
from torch.functional import F


class AtMan(nn.Module):
    """
    AtMan: Understanding Transformer Predictions Through Memory Efficient Attention Manipulation
    
    A perturbation-based XAI method that manipulates attention scores to explain predictions
    without requiring backpropagation (memory efficient).
    """
    
    def __init__(self, model : BERT_class, suppression_factor: float = 0.9, cosine_threshold : float =0.7, loss: nn.Module = nn.CrossEntropyLoss()):
        """
        Args:
            model: Transformer model with accessible attention scores
            suppression_factor: Factor for attention suppression (default: 0.9)
            cosine_threshold: Threshold for cosine similarity (default: 0.7)
            loss: loss nn.Module
        """
        super(AtMan,self).__init__()
        self.model = model
        self.f = suppression_factor
        self.kappa = cosine_threshold
        self.loss = loss
        
    def get_cosine_similarity(self, x : to.Tensor):
        """
        Compute cosine similarity matrix between token embeddings.
        
        Args:
            embeddings(To.Tensor): Token embeddings [batch, seq_len, embed_dim]
        Returns:
            Similarity matrix [batch, seq_len, seq_len]
        """
        embeddings = self.model.embedding(x)
        normalized = F.normalize(embeddings, dim=-1)
        similarity = to.matmul(normalized, normalized.transpose(1,2))
        return similarity
    
    def get_suppression_factors(self, similarity_matrix: to.Tensor, token_idx: int):
        """
        Compute suppression factors for correlated token suppression.
        
        Args:
            similarity_matrix (to.Tensor): Cosine similarity matrix [batch, seq_len, seq_len]
            token_idx (int): Index of token to suppress
        Returns:
            Suppression factor matrix [batch, seq_len, seq_len]
        """
        batch = similarity_matrix.shape[0]
        seq_len = similarity_matrix.shape[1]
        f_i = to.zeros(batch, seq_len, seq_len)
        sim_scores = similarity_matrix[:, token_idx, :]
        mask = (sim_scores >= self.kappa) & (sim_scores <= 1.0)
        f_i[:,token_idx, :] = to.where(mask, sim_scores, to.zeros_like(sim_scores))
        return (1 - f_i)[:,None,:]
    
    def forward_suppressed(self, x: to.Tensor, a: to.Tensor, i: int, y_target: to.Tensor)-> to.Tensor:
        """Forward pass for altered attention at position i

        Args:
            x (to.Tensor): input tokens
            a (to.Tensor): input mask
            i (int): position to alter the attention
            y_target (to.Tensor): targets

        Returns:
            to.Tensor: model output after attention suppression
        """
        with to.no_grad():
            nbatches = x.shape[0]
            similarities = self.get_cosine_similarity(x)
            u = self.get_suppression_factors(similarities, i)
            x = self.model(x, a, u)
            nloss = to.stack([self.loss(x[i][None,:], y_target[i][None,:]) for i in range(nbatches)])
        return nloss
    
    def saliencies(self, x: to.Tensor, a: to.Tensor,  y_target: to.Tensor)-> to.Tensor:
        """ Compute the saliencies for AtMan

        Args:
            x (to.Tensor): input to be described
            a (to.Tensor): attention mask input
            y (to.Tensor): output targets
            loss (nn.Module): used loss-function

        Returns:
            to.Tensor: returns a tensor with the saliencies [batch,ntokens]
        """
        nbatches = x.shape[0]
        with to.no_grad():
            y_base = self.model(x , a)
            base_loss = to.stack([self.loss(y_base[i][None,:], y_target[i][None,:]) for i in range(nbatches)])
            sal = to.stack([self.forward_suppressed(x,a,i,y_target)-base_loss for i in range(self.model.ntokens)])
        return to.abs(sal.transpose(0,1))
