import torch as to
from ..models import spamDetectorNaive

def attention_rollout(attentions: list, discard_ratio: float = 0.9):
    """
    Compute attention rollout
    
    Args:
        attentions: List of attention matrices from each layer
                   Shape: [num_layers, batch, num_heads, num_patches, num_patches]
        discard_ratio: Ratio of lowest attentions to discard (default: 0.9)
    
    Returns:
        Rolled out attention matrix [num_patches, num_patches]
    """
    result = to.eye(attentions[0].size(-1))
    for attention in attentions:
        attention_heads_fused = attention.mean(dim=1)

        # Add identity matrix (residual connections)
        attention_heads_fused = attention_heads_fused + to.eye(attention_heads_fused.size(-1))

        # Re-normalize
        attention_heads_fused = attention_heads_fused / attention_heads_fused.sum(dim=-1, keepdim=True)

        # Multiply with previous layer
        result = to.matmul(attention_heads_fused, result)

    # Discard lowest attentions
    if discard_ratio > 0:
        flat = result.flatten()
        threshold = to.quantile(flat, discard_ratio)
        result[result < threshold] = 0
        result = result / result.sum(dim=-1, keepdim=True)

    return result

def rollout(x: to.Tensor, a: to.Tensor, model: spamDetectorNaive):
    attentions = to.stack(model.get_attention(x, a))
    return attention_rollout(attentions)[0]