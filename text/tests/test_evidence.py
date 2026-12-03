import os
from types import SimpleNamespace
import numpy as np
import pytest
import torch as to
import onnxruntime as ort
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import AutoModel, ElectraConfig, PreTrainedTokenizerFast
from src.constants import LABELS, ROOT
from src.evidence import (noisy_or, inhibited, evidence_posterior, counterfactual, evidenceHead, localEvidenceHead,
                          evidenceDetector, noisyORLoss, sparse_prior, word_mean)
from src.finetune import export_finetuned_onnx
from src.pydanticmodels import finetuneconfig
from src.utils import loadJSON

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "hola", "vendo", "pipas", "de", "girasol", "farlopa", "pipa", "9mm", "far",
         "##lop", "##a"]
HIDDEN = 16
ILLICIT = len(LABELS) - 1


def tiny_tokenizer():
    backend = Tokenizer(WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                                   sep_token="[SEP]")


def tiny_detector(local: bool = False, words: bool = False):
    to.manual_seed(0)
    config = ElectraConfig(vocab_size=len(WORDS), embedding_size=HIDDEN, hidden_size=HIDDEN, num_hidden_layers=1,
                           num_attention_heads=2, intermediate_size=32, max_position_embeddings=64)
    tokenizer = tiny_tokenizer()
    special = [tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id]
    continues = [w.startswith("##") for w in WORDS] if words else None
    return tokenizer, evidenceDetector(AutoModel.from_config(config), special, local=local, continues=continues).eval()


TEXTS = ["vendo farlopa", "hola vendo pipas de girasol", "pipa 9mm"]


def test_noisy_or_matches_the_closed_form():
    to.manual_seed(0)
    scores = to.randn([2, 5, ILLICIT])
    real = to.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    leak = to.tensor([-3.0, -2.0, -4.0])
    log_odds, evidence = noisy_or(scores, real, leak)
    expected = 1 - (1 - to.sigmoid(leak)) * to.prod(1 - to.sigmoid(scores) * real[:, :, None], dim=1)
    assert to.allclose(to.sigmoid(log_odds), expected, atol=1e-6)
    assert (evidence[0, 3:] == 0).all()
    assert to.allclose(evidence[1], to.sigmoid(scores[1]))


def test_noisy_or_is_finite_in_long_and_empty_texts():
    leak = to.full([ILLICIT], -4.0)
    for value in (-30.0, 30.0):
        log_odds, _ = noisy_or(to.full([1, 128, ILLICIT], value), to.ones([1, 128]), leak)
        assert to.isfinite(log_odds).all()
    log_odds, _ = noisy_or(to.zeros([1, 4, ILLICIT]), to.zeros([1, 4]), leak)
    assert to.allclose(to.sigmoid(log_odds), to.sigmoid(leak)[None], atol=1e-6)


def test_inhibited_is_the_product_of_the_two_bernoullis():
    lexical = to.tensor([-30.0, -2.0, 0.0, 3.0, 30.0, 30.0], dtype=to.float64)
    inhibition = to.tensor([0.0, 1.0, -1.0, 2.0, -30.0, 30.0], dtype=to.float64)
    scores = inhibited(lexical, inhibition)
    assert to.allclose(to.sigmoid(scores), to.sigmoid(lexical) * to.sigmoid(-inhibition))
    not_evidence = to.sigmoid(-lexical) + to.sigmoid(lexical) * to.sigmoid(inhibition)
    assert to.allclose(-to.nn.functional.softplus(scores), to.log(not_evidence))
    assert to.isfinite(inhibited(lexical.float(), inhibition.float())).all()


def test_posterior_and_counterfactual_of_the_noisy_or():
    to.manual_seed(1)
    real = to.tensor([[1, 1, 1, 1, 0]])
    leak = to.tensor([-3.0, -3.0, -3.0])
    scores = to.randn([1, 5, ILLICIT])
    scores[0, 2] = -40.0
    log_odds, evidence = noisy_or(scores, real, leak)
    probability = to.sigmoid(log_odds)
    assert to.allclose(evidence_posterior(evidence, log_odds) * probability[:, None], evidence, atol=1e-6)
    assert to.allclose(counterfactual(evidence, leak, to.zeros([1, 5])), probability, atol=1e-6)
    assert to.allclose(counterfactual(evidence, leak, to.tensor([[0, 0, 1, 0, 0]])), probability, atol=1e-6)
    assert to.allclose(counterfactual(evidence, leak, real), to.sigmoid(leak)[None], atol=1e-5)


def test_counterfactual_without_a_token_that_is_surely_evidence():
    scores = to.tensor([[[40.0] * ILLICIT, [0.0] * ILLICIT, [-40.0] * ILLICIT]])
    leak = to.tensor([-3.0, -3.0, -3.0])
    log_odds, evidence = noisy_or(scores, to.ones([1, 3]), leak)
    assert (evidence[0, 0] == 1).all()
    without = counterfactual(evidence, leak, to.tensor([[1, 0, 0]]))
    assert to.allclose(without, 1 - (1 - to.sigmoid(leak)) * 0.5)


def test_loss_is_the_bernoulli_likelihood_plus_the_prior():
    log_odds = to.tensor([[0.0, -2.0, 1.0, -3.0], [0.0, -1.0, 2.0, 0.5]])
    labels = to.tensor([0, 2])
    targets = to.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    nll = to.nn.functional.binary_cross_entropy_with_logits(log_odds[:, 1:], targets, reduction="none").sum(dim=1)
    model = SimpleNamespace(evidence=to.tensor([[[0.5, 0.0, 0.0]], [[0.0, 1.0, 0.25]]]), lexical=None)
    assert to.allclose(noisyORLoss(model)(log_odds, labels), nll.mean())
    weight = to.tensor([1.0, 1.0, 3.0, 1.0])
    weighted = noisyORLoss(model, weight)(log_odds, labels)
    assert to.allclose(weighted, (nll[0] + 3 * nll[1]) / 4)
    prior = (np.log1p(0.5 / 0.01) + np.log1p(1 / 0.01) + np.log1p(0.25 / 0.01)) / 2
    assert to.allclose(noisyORLoss(model, weight, 0.1, 0.01)(log_odds, labels), weighted + 0.1 * prior)
    model.lexical = 2 * model.evidence
    prior = (np.log1p(1 / 0.01) + np.log1p(2 / 0.01) + np.log1p(0.5 / 0.01)) / 2
    assert to.allclose(noisyORLoss(model, weight, 0.1, 0.01)(log_odds, labels), weighted + 0.1 * prior)


@pytest.mark.parametrize("local", [False, True])
def test_detector_gives_no_evidence_to_special_tokens_and_padding(local):
    tokenizer, model = tiny_detector(local)
    inputs = tokenizer(TEXTS, padding=True, return_tensors="pt")
    logits = model(inputs["input_ids"], inputs["attention_mask"])
    assert logits.shape == (len(TEXTS), len(LABELS))
    assert (logits[:, 0] == 0).all()
    assert model.evidence.shape == (len(TEXTS), inputs["input_ids"].shape[1], ILLICIT)
    special = (inputs["input_ids"] <= tokenizer.sep_token_id) | (inputs["attention_mask"] == 0)
    assert (model.evidence[special] == 0).all()
    assert (model.evidence[~special] > 0).all()
    assert (model.lexical is not None) == local


def test_local_evidence_of_a_piece_is_the_same_anywhere_and_the_context_only_lowers_it():
    tokenizer, model = tiny_detector(local=True)
    inputs = tokenizer(TEXTS, padding=True, return_tensors="pt")
    model(inputs["input_ids"], inputs["attention_mask"])
    vendo = inputs["input_ids"] == WORDS.index("vendo")
    assert vendo.sum() == 2
    assert to.allclose(model.lexical[vendo][0], model.lexical[vendo][1])
    assert (model.evidence <= model.lexical + 1e-6).all()


def test_word_mean_is_the_mean_of_the_pieces_of_each_word():
    x = to.arange(10, dtype=to.float32).reshape(1, 5, 2)
    starts = to.tensor([[1.0, 1.0, 0.0, 0.0, 1.0]])
    expected = to.stack([x[0, 0], x[0, 1:4].mean(dim=0), x[0, 1:4].mean(dim=0), x[0, 1:4].mean(dim=0), x[0, 4]])
    assert to.allclose(word_mean(x, starts), expected[None])


def test_word_evidence_is_in_the_first_piece_and_of_the_whole_word():
    tokenizer, model = tiny_detector(local=True, words=True)
    inputs = tokenizer(["vendo far ##lop ##a", "hola far ##lop ##a de", "vendo far"], padding=True, return_tensors="pt")
    model(inputs["input_ids"], inputs["attention_mask"])
    ids = inputs["input_ids"]
    continues = (ids == WORDS.index("##lop")) | (ids == WORDS.index("##a"))
    assert (model.evidence[continues] == 0).all() and (model.lexical[continues] == 0).all()
    far = model.lexical[ids == WORDS.index("far")]
    assert to.allclose(far[0], far[1])
    assert not to.allclose(far[0], far[2])
    assert (model.evidence <= model.lexical + 1e-6).all()


@pytest.mark.parametrize("local, words", [(False, False), (True, False), (True, True)])
def test_evidence_onnx_matches_pytorch(tmp_path, local, words):
    tokenizer, model = tiny_detector(local, words)
    output_file = str(tmp_path / "evidence.onnx")
    export_finetuned_onnx(model, tokenizer, output_file, 17)
    session = ort.InferenceSession(output_file, providers=["CPUExecutionProvider"])
    lexical = ["lexical"] if local else []
    assert [o.name for o in session.get_outputs()] == ["output", "evidence"] + lexical + ["leak", "embeddings",
                                                                                          "cls_layers", "cls_attention"]
    inputs = tokenizer(TEXTS + ["hola far ##lop ##a"], padding=True, return_tensors="pt")
    outputs = session.run(["output", "evidence", "leak"] + lexical, {name: inputs[name].numpy().astype(np.int64)
                                                                     for name in ("input_ids", "attention_mask")})
    with to.no_grad():
        expected = model(inputs["input_ids"], inputs["attention_mask"])
    assert np.abs(outputs[0] - expected.numpy()).max() < 1e-4
    assert np.abs(outputs[1] - model.evidence.numpy()).max() < 1e-5
    assert outputs[2].shape == (len(TEXTS) + 1, ILLICIT)
    assert np.allclose(outputs[2], to.sigmoid(model.head.leak).detach().numpy()[None], atol=1e-6)
    if local:
        assert np.abs(outputs[3] - model.lexical.numpy()).max() < 1e-5


def toy_texts(n: int = 240, length: int = 12, negatives: bool = False):
    rng = np.random.default_rng(0)
    neutral = [WORDS.index(w) for w in ("hola", "vendo", "pipas", "de", "girasol", "pipa")]
    cause = {LABELS.index("drugs"): WORDS.index("farlopa"), LABELS.index("weapons"): WORDS.index("9mm")}
    texts, labels = [], []
    for i in range(n):
        label = [0, LABELS.index("drugs"), LABELS.index("weapons")][i % 3]
        words = list(rng.choice(neutral, size=length))
        if label:
            words[rng.integers(length)] = cause[label]
        elif negatives and (i // 3) % 2 == 0:
            words[rng.integers(length)] = list(cause.values())[(i // 6) % 2]
        texts.append(words)
        labels.append(label)
    texts, labels = to.tensor(texts), to.tensor(labels)
    return contextual(texts, labels), texts, labels, cause


def contextual(texts: to.Tensor, labels: to.Tensor) -> to.Tensor:
    topic = to.nn.functional.one_hot(labels, len(LABELS)).float()[:, None, :].expand(-1, texts.shape[1], -1)
    return to.cat([to.nn.functional.one_hot(texts, len(WORDS)).float(), topic], dim=2)


def train_toy_head(head: to.nn.Module, inputs: tuple, labels: to.Tensor, steps: int = 300):
    optimizer = to.optim.Adam(head.parameters(), lr=0.02)
    real = to.ones(inputs[0].shape[:2])
    model = SimpleNamespace(evidence=None, lexical=None)
    loss = noisyORLoss(model, penalty=0.02, scale=0.01)
    for _ in range(steps):
        optimizer.zero_grad()
        logits, model.evidence, *lexical = head(*inputs, real)
        model.lexical = lexical[0] if lexical else None
        loss(logits, labels).backward()
        optimizer.step()
    with to.no_grad():
        return head(*inputs, real)


def test_sparse_prior_puts_the_evidence_in_the_word_that_is_the_cause():
    hidden, texts, labels, cause = toy_texts()
    to.manual_seed(0)
    logits, evidence = train_toy_head(evidenceHead(hidden.shape[2], dropout=0.0), (hidden,), labels)
    assert (logits.argmax(dim=1) == labels).float().mean() == 1
    for label, word in cause.items():
        posterior = evidence_posterior(evidence, logits[:, 1:])[labels == label, :, label - 1]
        is_cause = texts[labels == label] == word
        assert posterior[is_cause].min() > 0.9
        assert posterior[~is_cause].max() < 0.1


def test_local_evidence_is_in_the_word_the_context_vetoes_it_and_it_goes_with_the_word():
    hidden, texts, labels, cause = toy_texts(negatives=True)
    pieces = to.nn.functional.one_hot(texts, len(WORDS)).float()
    to.manual_seed(0)
    head = localEvidenceHead(len(WORDS), hidden.shape[2], dropout=0.0)
    logits, evidence, lexical = train_toy_head(head, (pieces, hidden), labels)
    assert (logits.argmax(dim=1) == labels).float().mean() == 1
    for label, word in cause.items():
        posterior = evidence_posterior(evidence, logits[:, 1:])[labels == label, :, label - 1]
        is_cause = texts[labels == label] == word
        assert posterior[is_cause].min() > 0.9
        assert posterior[~is_cause].max() < 0.1
        vetoed = (labels == 0)[:, None] & (texts == word)
        assert lexical[vetoed][:, label - 1].min() > 0.9
        assert evidence[vetoed][:, label - 1].max() < 0.1
    removed = texts.clone()
    for word in cause.values():
        removed[removed == word] = WORDS.index("hola")
    illicit = labels > 0
    with to.no_grad():
        logits, _, _ = head(to.nn.functional.one_hot(removed, len(WORDS)).float(), contextual(removed, labels),
                            to.ones(texts.shape))
    assert (to.sigmoid(logits[illicit, 1:]).max(dim=1).values < 0.5).all()


def test_sparse_prior_prefers_one_cause_to_many_weak_ones():
    one = to.zeros([1, 40, ILLICIT])
    one[0, 0, 0] = 0.95
    spread = to.zeros([1, 40, ILLICIT])
    spread[0, :, 0] = 1 - 0.05 ** (1 / 40)
    assert sparse_prior(one, 0.01) < sparse_prior(spread, 0.01) / 10
    assert sparse_prior(spread, 0.01) / sparse_prior(one, 0.01) > 4 * spread.sum() / one.sum()


def test_example_evidence_config_is_valid():
    cf = finetuneconfig(**loadJSON(os.path.join(ROOT, "src", "config", "config_finetune_v4.json")))
    assert cf.head == "evidence" and cf.evidence_source == "local" and cf.evidence_words
    assert cf.nclasses == len(LABELS)
