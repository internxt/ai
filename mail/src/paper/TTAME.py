import torch as to
from torch import nn
from src.models import spamDetectorNaive
from torch.nn import functional as F

class TTAMELoss(nn.Module):
    """Loss function for training T-TAME."""
    
    def __init__(self, lambda1=1.5, lambda2=2.0, lambda3=0.005, lambda4=0.3):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.lambda4 = lambda4
        
    def forward(self, explanations, masked_logits, targets):
        """
        Args:
            explanations: Subset of explanation maps used for masking
            masked_logits: Logits from backbone with masked input
            targets: Predicted class indices
        """
        # Cross-entropy loss
        ce_loss = F.cross_entropy(masked_logits, targets)
        
        # Modified total variation loss
        tv_loss = self.total_variation_loss(explanations)
        
        return self.lambda1 * ce_loss + self.lambda2 * tv_loss
    
    def total_variation_loss(self, explanations):
        """Modified total variation loss (Eq. 15-17 in paper)."""
        # E(Ψ): mean of element-wise exponentiation
        e_loss = to.mean(explanations ** self.lambda4)
        
        # V(Ψ): total variation (smoothness)
        diff_h = explanations[:, :, 1:, :] - explanations[:, :, :-1, :]
        diff_w = explanations[:, :, :, 1:] - explanations[:, :, :, :-1]
        v_loss = to.mean(diff_h ** 2) + to.mean(diff_w ** 2)
        
        return e_loss + self.lambda3 * v_loss


    def mask_image_cnn(self, explanation, image):
        """Masking procedure for CNN backbones (Eq. 13)."""
        return to.abs(explanation * image)


    def mask_image_vit(self, explanation, image):
        """Masking procedure for ViT backbones (Eq. 14)."""
        return explanation * to.abs(image)


class FeatureBranch(nn.Module):
    """Single feature branch processing one feature map."""
    
    def __init__(self, length: int):
        super(FeatureBranch,self).__init__()
        self.conv = nn.Conv1d(length, length, kernel_size=1)
        self.bn = nn.BatchNorm1d(length)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        y = self.conv(x)
        y = self.bn(y)
        y = y + x
        y = self.relu(y)
        return y


class FusionModule(nn.Module):
    """Fuses attention maps from all feature branches."""
    
    def __init__(self, length, nlayers, nclasses):
        super(FusionModule, self).__init__()
        self.nlayers = nlayers
        self.branch = nn.ModuleList([FeatureBranch(length) for _ in range(self.nlayers)])
        self.conv = nn.Conv1d(length, nclasses, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, fmaps: to.Tensor):
        x = to.stack([
            self.branch[i](fmaps[:,i]) for i in range(self.nlayers)
            ]).transpose(0,1)
        x = self.conv(x)
        x = self.sigmoid(x)
        return x
