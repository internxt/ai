import torch as to
from torch import nn
from base import BERT_class, BERT

class RollOut(nn.Module):
    
    def __init__(self, modelo_path: str):
        bertbase = BERT(1,10,1,1,1)
        modelo_aux = BERT_class(bertbase,1,1)
        self.modelo = modelo_aux.load_state_dict(to.load(modelo_path, weights_only=True))
        

    def attention_rollout(self, attentions: to.Tensor, discard_ratio: float = 0.9)-> to.Tensor:
        """ Attention Rollout. Check https://arxiv.org/abs/2005.00928

        Args:
            attentions (to.Tensor): tensor listing all the attention maps [Nlayers, Batch, Ntokens, Hidden]
            discard_ratio (float, optional): Portions of Attentions to be discarded. Defaults to 0.9.

        Returns:
            to.Tensor: Final attention rollout [Batch, Ntokens, Ntokens]
        """
        result = to.eye(attentions[0].size(-1))

        for attention in attentions:
            attention_heads_fused = attention.mean(dim=1)
            attention_heads_fused = attention_heads_fused + to.eye(attention_heads_fused.size(-1))
            attention_heads_fused = attention_heads_fused / attention_heads_fused.sum(dim=-1, keepdim=True)
            result = to.matmul(attention_heads_fused, result)
        
        if discard_ratio > 0:
            flat = result.flatten()
            threshold = to.quantile(flat, discard_ratio)
            result[result < threshold] = 0
            result = result / result.sum(dim=-1, keepdim=True)

        return result

    def saliencies(self, x: to.Tensor, a: to.Tensor)->to.Tensor:
        """Perform rollout-attention and returns the [CLS] rollout attention

        Args:
            x (to.Tensor): tokens inputs
            a (to.Tensor): attention mask for inputs
            model (BeRTNaive): backbone model

        Returns:
            to.Tensor: attentions fopr the [cls] token or a tensor of size [B, Ntokens]
        """
        attentions = to.stack(self.model.get_attention(x, a))
        return self.attention_rollout(attentions)[:,0]

