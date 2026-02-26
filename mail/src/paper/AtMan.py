import torch as to
from base import BERT_class
from torch import nn
from torch.functional import F


class AtMan(nn.Module):
    """
    AtMan: Understanding Transformer Predictions Through Memory Efficient Attention Manipulation
    
    A perturbation-based XAI method that manipulates attention scores to explain predictions
    without requiring backpropagation (memory efficient).
    """
    
    def __init__(self, model : BERT_class, suppression_factor: float = 0.9, cosine_threshold : float =0.7):
        """
        Args:
            model: Transformer model with accessible attention scores
            suppression_factor: Factor for attention suppression (default: 0.9)
            cosine_threshold: Threshold for cosine similarity (default: 0.7)
        """
        super(AtMan,self).__init__()
        self.model = model
        self.f = suppression_factor
        self.kappa = cosine_threshold
        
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
        similarity = to.matmul(normalized, normalized.T)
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
        return 1 - f_i
    
    def forward_suppressed(self, x: to.Tensor, a: to.Tensor, i: int)-> to.Tensor:
        """Forward pass for altered attention at position i

        Args:
            x (to.Tensor): input tokens
            a (to.Tensor): input mask
            i (int): position to alter the attention

        Returns:
            to.Tensor: model output after attention suppression
        """
        with to.no_grad():
            similarities = self.get_cosine_similarity(x)
            u = self.get_suppression_factors(similarities, i)
            x = self.model(x, a, u)
        return u
    
    def saliencies(self, x: to.Tensor, a: to.Tensor,  y_target: to.Tensor, loss: nn.Module)-> to.Tensor:
        """ Compute the saliencies for AtMan

        Args:
            x (to.Tensor): input to be described
            a (to.Tensor): attention mask input
            y (to.Tensor): output targets
            loss (nn.Module): used loss-function

        Returns:
            to.Tensor: returns a tensor with the saliencies [batch,ntokens]
        """
        with to.no_grad():
            y_base = self.model(x , a)
            base_loss = loss(y_base, y_target)
            sal = to.stack([self.forward_suppressed(x,a,i)-base_loss for i in range(self.model.ntokens)])
        return sal.transpose(0,1)
