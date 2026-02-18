import torch
import torch.nn as nn
import torch.nn.functional as F

class ALTI:
    """
    ALTI: Aggregation of Layer-wise Token-to-token Interactions
    
    Measures information mixing in Transformers by tracking token-to-token
    contributions across layers using Manhattan distance in representation space.
    """
    
    def __init__(self, model):
        self.model = model
        
    def decompose_attention_block(self, x, attention_weights, layer_params):
        """
        Decompose attention block following Kobayashi et al. (2021).
        
        Args:
            x: Input token representations [batch, seq_len, hidden_dim]
            attention_weights: Multi-head attention weights [batch, heads, seq_len, seq_len]
            layer_params: Dict with 'W_O', 'W_V' weight matrices and 'b_O' bias
        
        Returns:
            y: Attention block output [batch, seq_len, hidden_dim]
            T: Transformed vectors [batch, seq_len, seq_len, hidden_dim]
        """
        batch_size, seq_len, hidden_dim = x.shape
        num_heads = attention_weights.shape[1]
        head_dim = hidden_dim // num_heads
        
        W_O = layer_params['W_O']  # [hidden_dim, hidden_dim]
        W_V = layer_params['W_V']  # [num_heads, head_dim, hidden_dim]
        b_O = layer_params['b_O']  # [hidden_dim]
        
        # Compute x_hat (multi-head attention output before residual)
        # x_hat_i = sum_h sum_j A^h_{i,j} W^h_O W^h_V x_j + b_O
        x_hat = torch.zeros_like(x)
        
        # Split W_O into heads: [num_heads, hidden_dim, head_dim]
        W_O_heads = W_O.reshape(num_heads, hidden_dim, head_dim)
        
        for h in range(num_heads):
            # z^h_i = sum_j A^h_{i,j} W^h_V x_j
            # [batch, seq_len, head_dim]
            z_h = torch.matmul(attention_weights[:, h], torch.matmul(x, W_V[h].T))
            
            # Project through W^h_O: [batch, seq_len, hidden_dim]
            x_hat += torch.matmul(z_h, W_O_heads[h].T)
        
        x_hat += b_O
        
        # Apply layer norm: y = LN(x_hat + x)
        y = F.layer_norm(x_hat + x, normalized_shape=[hidden_dim])
        
        # Compute transformed vectors T_i(x_j)
        # T stores contribution of each input token x_j to each output y_i
        T = torch.zeros(batch_size, seq_len, seq_len, hidden_dim)
        
        # Get layer norm parameters for decomposition
        sigma = torch.std(x_hat + x, dim=-1, keepdim=True)
        
        for i in range(seq_len):
            for j in range(seq_len):
                # Contribution of x_j to y_i
                contrib = torch.zeros(batch_size, hidden_dim)
                
                for h in range(num_heads):
                    # A^h_{i,j} W^h_O W^h_V x_j
                    attn_contrib = attention_weights[:, h, i, j].unsqueeze(-1) * \
                                   torch.matmul(torch.matmul(x[:, j], W_V[h].T), W_O_heads[h].T)
                    contrib += attn_contrib
                
                # Apply layer norm scaling
                contrib = contrib / (sigma[:, i] + 1e-5)
                
                # Add residual for diagonal
                if i == j:
                    contrib += x[:, j] / (sigma[:, i] + 1e-5)
                
                T[:, i, j] = contrib
        
        return y, T
    
    def compute_layer_contributions(self, y, T):
        """
        Compute token-to-token contributions using Manhattan distance.
        
        Args:
            y: Attention block output [batch, seq_len, hidden_dim]
            T: Transformed vectors [batch, seq_len, seq_len, hidden_dim]
        
        Returns:
            C: Contribution matrix [batch, seq_len, seq_len]
        """
        batch_size, seq_len, _ = y.shape
        C = torch.zeros(batch_size, seq_len, seq_len)
        
        for i in range(seq_len):
            y_i = y[:, i]  # [batch, hidden_dim]
            y_i_norm = torch.norm(y_i, p=1, dim=-1, keepdim=True)  # L1 norm
            
            for j in range(seq_len):
                T_ij = T[:, i, j]  # [batch, hidden_dim]
                
                # Manhattan distance: d_{i,j} = ||y_i - T_i(x_j)||_1
                d_ij = torch.norm(y_i - T_ij, p=1, dim=-1)
                
                # Contribution: max(0, -d_{i,j} + ||y_i||_1)
                c_ij = torch.clamp(-d_ij + y_i_norm.squeeze(-1), min=0)
                C[:, i, j] = c_ij
            
            # Normalize contributions to sum to 1
            row_sum = C[:, i].sum(dim=-1, keepdim=True)
            C[:, i] = C[:, i] / (row_sum + 1e-10)
        
        return C
    
    def aggregate_contributions(self, contributions_per_layer):
        """
        Aggregate contributions across layers (Attention Rollout style).
        
        Args:
            contributions_per_layer: List of contribution matrices, one per layer
                Each is [batch, seq_len, seq_len]
        
        Returns:
            R: Aggregated relevance matrix [batch, seq_len, seq_len]
               R[i,j] = relevance of input token j to layer L representation of token i
        """
        # R^l = C^l · C^{l-1} · ... · C^1
        R = contributions_per_layer[0]
        
        for C_l in contributions_per_layer[1:]:
            R = torch.bmm(C_l, R)
        
        return R
    
    def get_input_attributions(self, R, target_token_idx):
        """
        Extract input attributions for a specific token (e.g., [CLS]).
        
        Args:
            R: Aggregated relevance matrix [batch, seq_len, seq_len]
            target_token_idx: Index of target token (e.g., 0 for [CLS])
        
        Returns:
            attributions: [batch, seq_len] relevance scores for input tokens
        """
        return R[:, target_token_idx, :]
