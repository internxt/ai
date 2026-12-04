"""The network: a small LSTM that reads the MFCC sequence of one window."""
import torch
from torch import nn


class DetectorLSTM(nn.Module):
    def __init__(self, n_mfcc, units, n_classes, dropout=0.0):
        super().__init__()
        # Mean and standard deviation of the training MFCC: they travel inside the model
        self.register_buffer("mean", torch.zeros(n_mfcc))
        self.register_buffer("std", torch.ones(n_mfcc))
        self.lstm = nn.LSTM(n_mfcc, units, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(2 * units, n_classes)

    def forward(self, mfcc):                       # (batch, frames, n_mfcc)
        h, _ = self.lstm((mfcc - self.mean) / self.std)
        # Mean: the overall sound. Max: whatever stands out, even if it is brief.
        summary = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1)
        return self.output(self.dropout(summary))  # one score per class


class WithProbabilities(nn.Module):
    """Wrap the network so that it returns probabilities (they add up to 1)."""

    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, mfcc):
        return torch.softmax(self.network(mfcc), dim=1)


def create_model(cfg, n_classes):
    e = cfg["training"]
    return DetectorLSTM(cfg["mfcc"]["n_mfcc"], e["lstm_units"], n_classes, e["dropout"])
