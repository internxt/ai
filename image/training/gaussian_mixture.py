import math
import torch


def ledoit_wolf(x):
    """Covariance of the rows of x, shrunk toward mu * I. Returns.

    The shrinkage amount is the Ledoit-Wolf estimate, the same one sklearn.covariance.LedoitWolf uses:
    the noisier the sample covariance is for the number of samples, the more it moves toward the target.
    """
    n, dim = x.shape
    cov = x.T @ x / n
    target = torch.trace(cov) / dim * torch.eye(dim, dtype=x.dtype)
    distance = ((cov - target) ** 2).sum() / dim 
    noise = (((x ** 2).sum(dim=1) ** 2).sum() / n - (cov ** 2).sum()) / (dim * n)
    shrinkage = float(min(noise, distance) / distance) if distance > 0 else 0.0
    return (1 - shrinkage) * cov + shrinkage * target, shrinkage


class GaussianMixture(torch.nn.Module):
    """forward(descriptors [B, D]) -> log p(x) [B]."""

    def __init__(self, means, covariance, weights):
        super().__init__()
        means, covariance, weights = (torch.as_tensor(t, dtype=torch.float64) for t in (means, covariance, weights))
        self.params = {"means": means, "covariance": covariance, "weights": weights}  # what gets saved

        whitening = torch.linalg.cholesky(torch.linalg.inv(covariance))
        log_normalizer = -0.5 * (means.shape[1] * math.log(2 * math.pi) + torch.logdet(covariance))
        self.register_buffer("means", means.float())
        self.register_buffer("whitening", whitening.float())
        self.register_buffer("log_prior", (weights.log() + log_normalizer).float())

    @classmethod
    def fit(cls, descriptors, labels, num_classes):
        """One Gaussian per class: its mean, the shared covariance and how common it is. Returns (mixture, shrinkage)."""
        x = descriptors.double()
        means = torch.stack([x[labels == k].mean(dim=0) for k in range(num_classes)])
        weights = torch.bincount(labels, minlength=num_classes).double() / len(labels)
        covariance, shrinkage = ledoit_wolf(x - means[labels])
        return cls(means, covariance, weights), shrinkage

    def log_joint(self, x):
        """log pi_k + log N(x | mu_k, Sigma) for every class k: [B, K]."""
        diff = x.unsqueeze(1) - self.means                        # [B, K, D]
        mahalanobis = ((diff @ self.whitening) ** 2).sum(dim=-1)  # [B, K]
        return self.log_prior - 0.5 * mahalanobis

    def forward(self, x):
        return torch.logsumexp(self.log_joint(x), dim=1)
