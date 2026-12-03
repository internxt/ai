import pandas as pd
import pytest

from bench import data


def _spec(tmp_path, monkeypatch, rows, **extra):
    path = tmp_path / "raw.csv"
    pd.DataFrame(rows, columns=["texto", "etiqueta"]).to_csv(path, index=False)
    monkeypatch.setattr(data, "_download", lambda spec, filename: str(path))
    return {"repo": "x/y", "files": {"all": "raw.csv"}, "text": "texto", "label": "etiqueta",
            "label_map": {"OFG": 1, "NO": 0}, "split": {"train": 0.7, "val": 0.1, "test": 0.2, "seed": 1}, **extra}


def test_labels_and_columns_are_never_guessed(tmp_path, monkeypatch):
    rows = [("hola a @pepe http://x.es", "NO"), ("adiós", "OFG")]
    frame = data.load_raw("d", _spec(tmp_path, monkeypatch, rows))["all"]
    assert frame.text[0] == "hola a @usuario url" and frame.label.tolist() == [0, 1]
    with pytest.raises(ValueError, match="etiquetas sin mapear"):
        data.load_raw("d", _spec(tmp_path, monkeypatch, rows + [("eh", "OTRA")]))
    with pytest.raises(ValueError, match="faltan las columnas"):
        data.load_raw("d", _spec(tmp_path, monkeypatch, rows, text="comment"))


def test_splits_are_disjoint_stratified_and_frozen(tmp_path, monkeypatch):
    rows = [(f"mensaje {i}", "OFG" if i % 4 == 0 else "NO") for i in range(400)]
    rows += [("Mensaje 1!", "NO"), ("mensaje 4", "NO")]
    spec = _spec(tmp_path, monkeypatch, rows)
    monkeypatch.setattr(data, "DATA", tmp_path / "data")
    splits, manifest = data.prepare_splits("d", spec)
    assert manifest["limpieza"] == {"duplicados": 1, "contradictorios": 2}
    texts = [set(s.text) for s in splits.values()]
    assert sum(map(len, texts)) == len(set.union(*texts)) == 399
    assert all(abs(s.label.mean() - 0.25) < 0.02 for s in splits.values())
    assert data.prepare_splits("d", spec)[0]["test"].equals(splits["test"])
    with pytest.raises(SystemExit):
        data.prepare_splits("d", {**spec, "split": {**spec["split"], "seed": 2}})
