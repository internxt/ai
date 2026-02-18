import torch
import torch.nn as nn
import torch.nn.functional as F


class AtMan:
    """
    AtMan: Understanding Transformer Predictions Through Memory Efficient Attention Manipulation
    
    A perturbation-based XAI method that manipulates attention scores to explain predictions
    without requiring backpropagation (memory efficient).
    """
    
    def __init__(self, model, suppression_factor=0.9, cosine_threshold=0.7):
        """
        Args:
            model: Transformer model with accessible attention scores
            suppression_factor: Factor for attention suppression (default: 0.9)
            cosine_threshold: Threshold for cosine similarity (default: 0.7)
        """
        self.model = model
        self.f = suppression_factor
        self.kappa = cosine_threshold
        
    def get_cosine_similarity(self, embeddings):
        """
        Compute cosine similarity matrix between token embeddings.
        
        Args:
            embeddings: Token embeddings [seq_len, embed_dim]
        Returns:
            Similarity matrix [seq_len, seq_len]
        """
        # Normalize embeddings
        normalized = F.normalize(embeddings, p=2, dim=-1)
        # Compute cosine similarity
        similarity = torch.matmul(normalized, normalized.T)
        return similarity
    
    def get_suppression_factors(self, token_idx, similarity_matrix):
        """
        Compute suppression factors for correlated token suppression.
        
        Args:
            token_idx: Index of token to suppress
            similarity_matrix: Cosine similarity matrix [seq_len, seq_len]
        Returns:
            Suppression factor matrix [seq_len, seq_len]
        """
        seq_len = similarity_matrix.shape[0]
        f_i = torch.zeros(seq_len, seq_len)
        
        # Get similarity scores for target token
        sim_scores = similarity_matrix[token_idx, :]
        
        # Apply threshold: only suppress tokens with similarity >= kappa
        mask = (sim_scores >= self.kappa) & (sim_scores <= 1.0)
        f_i[token_idx, :] = torch.where(mask, sim_scores, torch.zeros_like(sim_scores))
        
        return f_i
    
    def manipulate_attention(self, attention_scores, suppression_factors):
        """
        Apply attention manipulation according to Eq. 6 in paper.
        
        H̃ = H ○ ((1 - f) + f(1 - f_i))
        
        Args:
            attention_scores: Pre-softmax attention scores [batch, heads, seq, seq]
            suppression_factors: Factor matrix [seq, seq]
        Returns:
            Modified attention scores
        """
        device = attention_scores.device
        suppression_factors = suppression_factors.to(device)
        
        # Broadcast suppression factors to match attention shape
        # [seq, seq] -> [1, 1, seq, seq]
        f_i = suppression_factors.unsqueeze(0).unsqueeze(0)
        
        # Apply formula: (1 - f) + f(1 - f_i)
        modifier = (1 - self.f) + self.f * (1 - f_i)
        
        return attention_scores * modifier
    
    def compute_loss(self, outputs, target_ids):
        """
        Compute cross-entropy loss for target tokens.
        
        Args:
            outputs: Model outputs (logits)
            target_ids: Target token IDs
        Returns:
            Average cross-entropy loss
        """
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        
        # Compute cross-entropy
        losses = []
        for i, target_id in enumerate(target_ids):
            loss = F.cross_entropy(logits[i, -len(target_ids):], 
                                 torch.tensor([target_id], device=logits.device))
            losses.append(loss.item())
        
        return np.mean(losses)
    
    def explain(self, input_ids, target_ids, embeddings=None, use_correlated=True):
        """
        Generate explanation using AtMan method.
        
        Args:
            input_ids: Input token IDs [seq_len]
            target_ids: Target token IDs to explain
            embeddings: Pre-computed embeddings (optional)
            use_correlated: Whether to use correlated token suppression
        Returns:
            Explanation scores for each input token
        """
        seq_len = len(input_ids)
        
        # Get baseline loss (no suppression)
        with torch.no_grad():
            outputs = self.model(input_ids.unsqueeze(0))
            baseline_loss = self.compute_loss(outputs, target_ids)
        
        # Compute cosine similarity if using correlated suppression
        similarity_matrix = None
        if use_correlated and embeddings is not None:
            similarity_matrix = self.get_cosine_similarity(embeddings)
        
        # Compute influence for each token
        influences = []
        for i in range(seq_len):
            # Get suppression factors
            if use_correlated and similarity_matrix is not None:
                supp_factors = self.get_suppression_factors(i, similarity_matrix)
            else:
                # Single token suppression
                supp_factors = torch.zeros(seq_len, seq_len)
                supp_factors[i, :] = self.f
            
            # Forward pass with manipulated attention
            # (This requires model architecture that exposes attention manipulation)
            # In practice, this would be done via hooks or custom forward pass
            with torch.no_grad():
                # Placeholder: actual implementation needs model-specific attention hooks
                modified_outputs = self._forward_with_manipulation(
                    input_ids.unsqueeze(0), supp_factors
                )
                modified_loss = self.compute_loss(modified_outputs, target_ids)
            
            # Influence is the change in loss
            influence = modified_loss - baseline_loss
            influences.append(influence)
        
        return torch.tensor(influences)
    
    def _forward_with_manipulation(self, input_ids, suppression_factors):
        """
        Placeholder for forward pass with attention manipulation.
        Actual implementation requires hooks into model's attention layers.
        """
        # This is model-specific and would require:
        # 1. Registering hooks on attention modules
        # 2. Applying manipulate_attention() in the hook
        # 3. Running forward pass
        raise NotImplementedError(
            "Model-specific implementation required. "
            "See paper for integration with specific architectures."
        )
