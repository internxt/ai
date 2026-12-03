import math
import torch as to
from torch import nn
from .constants import LABELS


def noisy_or(scores: to.Tensor, real: to.Tensor, leak: to.Tensor):
    real = real[:, :, None].to(scores.dtype)
    absent = (nn.functional.softplus(leak) + (nn.functional.softplus(scores) * real).sum(dim=1)).clamp(min=1e-6)
    log_odds = absent + to.log(1 - to.exp(-absent))
    return log_odds, to.sigmoid(scores) * real


def inhibited(lexical: to.Tensor, inhibition: to.Tensor) -> to.Tensor:
    log_evidence = -nn.functional.softplus(-lexical) - nn.functional.softplus(inhibition)
    x = -nn.functional.softplus(lexical)
    y = -nn.functional.softplus(-lexical) - nn.functional.softplus(-inhibition)
    log_not_evidence = to.maximum(x, y) + to.log(1 + to.exp(-to.abs(x - y)))
    return log_evidence - log_not_evidence


def evidence_posterior(evidence: to.Tensor, log_odds: to.Tensor) -> to.Tensor:
    return (evidence / to.sigmoid(log_odds)[:, None, :]).clamp(max=1)


def counterfactual(evidence: to.Tensor, leak: to.Tensor, removed: to.Tensor) -> to.Tensor:
    kept = to.log1p(-evidence.clamp(max=1 - 1e-7)) * (1 - removed[:, :, None].to(evidence.dtype))
    return 1 - to.exp(kept.sum(dim=1) - nn.functional.softplus(leak))


class evidenceHead(nn.Module):
    def __init__(self, hidden: int, classes: int = len(LABELS), dropout: float = 0.1, leak: float = 0.01):
        super(evidenceHead, self).__init__()
        self.dense = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.scores = nn.Linear(hidden, classes - 1)
        nn.init.constant_(self.scores.bias, -5.0)
        self.leak = nn.Parameter(to.full([classes - 1], math.log(leak / (1 - leak))))

    def forward(self, hidden: to.Tensor, real: to.Tensor):
        x = self.dropout(nn.functional.gelu(self.dense(self.dropout(hidden))))
        log_odds, evidence = noisy_or(self.scores(x), real, self.leak)
        return to.cat([to.zeros_like(log_odds[:, :1]), log_odds], dim=1), evidence


class localEvidenceHead(nn.Module):
    def __init__(self, embedding: int, hidden: int, classes: int = len(LABELS), dropout: float = 0.1,
                 leak: float = 0.01):
        super(localEvidenceHead, self).__init__()
        self.dense = nn.Linear(embedding, embedding)
        self.dropout = nn.Dropout(dropout)
        self.lexicon = nn.Linear(embedding, classes - 1)
        self.inhibition = nn.Linear(hidden, classes - 1)
        nn.init.constant_(self.lexicon.bias, -5.0)
        nn.init.constant_(self.inhibition.bias, -3.0)
        self.leak = nn.Parameter(to.full([classes - 1], math.log(leak / (1 - leak))))

    def forward(self, embeddings: to.Tensor, hidden: to.Tensor, real: to.Tensor):
        lexical = self.lexicon(self.dropout(nn.functional.gelu(self.dense(self.dropout(embeddings)))))
        inhibition = self.inhibition(self.dropout(hidden))
        log_odds, evidence = noisy_or(inhibited(lexical, inhibition), real, self.leak)
        return (to.cat([to.zeros_like(log_odds[:, :1]), log_odds], dim=1), evidence,
                to.sigmoid(lexical) * real[:, :, None].to(lexical.dtype))


def word_mean(x: to.Tensor, starts: to.Tensor) -> to.Tensor:
    word = to.cumsum(starts, dim=1)
    same = (word[:, :, None] == word[:, None, :]).to(x.dtype)
    return (same / same.sum(dim=2, keepdim=True)) @ x


class evidenceDetector(nn.Module):
    def __init__(self, encoder: nn.Module, special_ids: list, classes: int = len(LABELS), local: bool = False,
                 continues: list = None):
        super(evidenceDetector, self).__init__()
        self.encoder = encoder
        config = encoder.config
        if local:
            self.head = localEvidenceHead(getattr(config, "embedding_size", config.hidden_size), config.hidden_size,
                                          classes)
        else:
            self.head = evidenceHead(config.hidden_size, classes)
        self.local = local
        self.words = continues is not None
        if self.words:
            self.register_buffer("continues", to.tensor(continues, dtype=to.float32), persistent=False)
        self.special_ids = special_ids
        self.evidence = None
        self.lexical = None

    def real_tokens(self, input_ids: to.Tensor, attention_mask: to.Tensor) -> to.Tensor:
        real = attention_mask
        for special in self.special_ids:
            real = real * (input_ids != special).to(attention_mask.dtype)
        return real

    def features(self, input_ids: to.Tensor, attention_mask: to.Tensor, inspect: bool = False):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=inspect,
                           output_attentions=inspect)
        real = self.real_tokens(input_ids, attention_mask)
        if self.local:
            pieces = self.encoder.get_input_embeddings()(input_ids)
            hidden = out.last_hidden_state
            if self.words:
                starts = 1 - self.continues[input_ids]
                pieces, hidden = word_mean(pieces, starts), word_mean(hidden, starts)
                real = real * starts.to(real.dtype)
            logits, evidence, lexical = self.head(pieces, hidden, real)
            return logits, evidence, lexical, out
        logits, evidence = self.head(out.last_hidden_state, real)
        return logits, evidence, None, out

    def forward(self, input_ids: to.Tensor, attention_mask: to.Tensor):
        logits, self.evidence, self.lexical, _ = self.features(input_ids, attention_mask)
        return logits


class inspectedEvidence(nn.Module):
    def __init__(self, detector: evidenceDetector):
        super(inspectedEvidence, self).__init__()
        self.model = detector

    def forward(self, input_ids: to.Tensor, attention_mask: to.Tensor):
        logits, evidence, lexical, out = self.model.features(input_ids, attention_mask, inspect=True)
        cls_layers = to.stack([hidden[:, 0] for hidden in out.hidden_states], dim=1)
        cls_attention = to.stack([attention[:, :, 0].mean(dim=1) for attention in out.attentions], dim=1)
        leak = to.sigmoid(self.model.head.leak).expand(logits.shape[0], -1)
        internals = (leak, out.hidden_states[0], cls_layers, cls_attention)
        return (logits, evidence, lexical) + internals if self.model.local else (logits, evidence) + internals


def sparse_prior(evidence: to.Tensor, scale: float) -> to.Tensor:
    return to.log1p(evidence / scale).sum(dim=(1, 2))


class noisyORLoss(nn.Module):
    def __init__(self, model: evidenceDetector, weight: to.Tensor = None, penalty: float = 0.0, scale: float = 0.01):
        super(noisyORLoss, self).__init__()
        self.model = model
        self.register_buffer("weight", weight)
        self.penalty = penalty
        self.scale = scale

    def forward(self, y_pred, y_target):
        targets = nn.functional.one_hot(y_target, y_pred.shape[1])[:, 1:].to(y_pred.dtype)
        nll = nn.functional.binary_cross_entropy_with_logits(y_pred[:, 1:], targets, reduction="none").sum(dim=1)
        weight = to.ones_like(nll) if self.weight is None else self.weight[y_target]
        evidence = self.model.evidence if self.model.lexical is None else self.model.lexical
        prior = sparse_prior(evidence, self.scale).mean() if self.penalty > 0 else 0.0
        return (weight * nll).sum() / weight.sum() + self.penalty * prior
