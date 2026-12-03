import pytest
import torch as to
from src.constants import LABELS


@pytest.mark.parametrize("select, saved", [("loss", [0, 1]), ("f1", [0, 1, 2])])
def test_fit_saves_the_best_epoch_of_the_criterion(tmp_path, monkeypatch, select, saved):
    from src import trainers
    from src.pydanticmodels import traintic
    monkeypatch.setattr(trainers, "CHECKPOINT_DIR", str(tmp_path / "pt"))
    monkeypatch.setattr(trainers, "RUNS_DIR", str(tmp_path / "runs"))
    val = [{"loss": 0.3, "accuracy": 0.8, "f1": 0.80}, {"loss": 0.2, "accuracy": 0.8, "f1": 0.85},
           {"loss": 0.25, "accuracy": 0.9, "f1": 0.90}]
    epoch = -1

    def model_epoch(model, loss_fun, dataloader, train, *args):
        nonlocal epoch
        if train:
            epoch += 1
            return {"loss": 1.0 - epoch / 10, "accuracy": 0.9, "f1": 0.9}, None, None
        return val[epoch], None, None

    saves = []
    monkeypatch.setattr(trainers, "model_epoch", model_epoch)
    monkeypatch.setattr(trainers.to, "save", lambda state, path: saves.append(epoch))
    training = traintic(epochs=3, name="select", select=select)
    trainers.fit(to.nn.Linear(4, 2), None, [None] * 10, [None], training, "cpu")
    assert saves == saved


def test_fit_trains_the_head_at_its_learning_rate(tmp_path, monkeypatch):
    from src import trainers
    from src.pydanticmodels import traintic
    monkeypatch.setattr(trainers, "CHECKPOINT_DIR", str(tmp_path / "pt"))
    monkeypatch.setattr(trainers, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(trainers, "model_epoch", lambda *args: ({"loss": 1.0, "accuracy": 0.9, "f1": 0.9}, None, None))
    monkeypatch.setattr(trainers.to, "save", lambda state, path: None)
    optimizers = []
    schedule = trainers.cosine_schedule
    monkeypatch.setattr(trainers, "cosine_schedule", lambda optimizer, *args: optimizers.append(optimizer)
                        or schedule(optimizer, *args))
    model = to.nn.Module()
    model.encoder = to.nn.Linear(4, 4)
    model.head = to.nn.Linear(4, 2)
    trainers.fit(model, None, [None] * 10, [None], traintic(epochs=1, name="head", lr=1e-4, head_lr=1e-3), "cpu")
    trainers.fit(model, None, [None] * 10, [None], traintic(epochs=1, name="nohead", lr=1e-4), "cpu")
    with_head, without = optimizers
    assert [len(g["params"]) for g in with_head.param_groups] == [2, 2]
    assert [g["initial_lr"] for g in with_head.param_groups] == [1e-4, 1e-3]
    assert [g["initial_lr"] for g in without.param_groups] == [1e-4]


def test_smoothed_ce_only_weighs_the_true_label():
    from src.loss import smoothedCE
    logits = to.randn([8, len(LABELS)])
    labels = to.tensor([0, 1, 2, 3, 0, 1, 2, 0])
    expected = to.nn.CrossEntropyLoss(label_smoothing=0.1)(logits, labels)
    assert to.allclose(smoothedCE(None, 0.1)(logits, labels), expected, atol=1e-6)
    weight = to.tensor([1.0, 1.0, 1.0, 22.0])
    logp = to.log_softmax(logits, dim=1)
    nll = to.nn.functional.nll_loss(logp, labels, weight=weight)
    assert to.allclose(smoothedCE(weight, 0.1)(logits, labels), 0.9 * nll - 0.1 * logp.mean(), atol=1e-6)
