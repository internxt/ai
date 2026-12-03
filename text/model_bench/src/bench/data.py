import json
import re
import unicodedata

import pandas as pd
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
from sklearn.model_selection import train_test_split

from .config import DATA, fingerprint, read_json, write_json


class DatasetUnavailable(RuntimeError):
    pass


def _download(spec, filename):
    try:
        return hf_hub_download(spec["repo"], filename, repo_type="dataset", revision=spec.get("revision"))
    except GatedRepoError as e:
        raise DatasetUnavailable(
            f"{spec['repo']} es de acceso restringido. Acepta las condiciones en "
            f"https://huggingface.co/datasets/{spec['repo']} e inicia sesión con `hf auth login`.") from e
    except RepositoryNotFoundError as e:
        raise DatasetUnavailable(f"{spec['repo']} no existe o no es accesible sin iniciar sesión.") from e


def _read(path):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            return pd.DataFrame([json.loads(line) for line in f if line.strip()])
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if path.endswith(".tsv") else ",", dtype=str, keep_default_na=False)


def clean_text(text):
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"https?://\S+|www\.\S+", "url", text)
    text = re.sub(r"(?<!\w)@\w+", "@usuario", text)
    return re.sub(r"\s+", " ", text).strip()


def load_raw(name, spec):
    frames = {}
    for split, filename in spec["files"].items():
        raw = _read(_download(spec, filename))
        needed = [spec["text"], spec["label"], *spec.get("keep", []), *([spec["id"]] if "id" in spec else [])]
        missing = [c for c in needed if c not in raw.columns]
        if missing:
            raise ValueError(f"{name}/{filename}: faltan las columnas {missing}. Las reales son {list(raw.columns)}. "
                             "Corrige configs/datasets.yaml.")
        labels = raw[spec["label"]].astype(str).str.strip()
        unknown = sorted(set(labels) - set(spec["label_map"]))
        if unknown:
            raise ValueError(f"{name}/{filename}: etiquetas sin mapear {unknown}. Añádelas a label_map.")
        df = pd.DataFrame({
            "id": raw[spec["id"]].astype(str) if "id" in spec else [f"{split}-{i}" for i in range(len(raw))],
            "text": raw[spec["text"]].map(clean_text),
            "label": labels.map(spec["label_map"]).astype(int),
        })
        for c in spec.get("keep", []):
            df[c] = raw[c].fillna("").astype(str).values
        frames[split] = df[df.text != ""].reset_index(drop=True)
    return frames


def _key(text):
    return text.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()


def _drop_duplicates(df):
    key = _key(df.text)
    conflicting = df.groupby(key)["label"].transform("nunique") > 1
    out = df[~conflicting & ~key.duplicated()].reset_index(drop=True)
    return out, {"duplicados": int((~conflicting & key.duplicated()).sum()), "contradictorios": int(conflicting.sum())}


def prepare_splits(name, spec):
    folder = DATA / "splits" / name
    manifest_path = folder / "manifest.json"
    signature = fingerprint(spec)
    names = ["train", "val", "test"] if set(spec["files"]) != {"test"} else ["test"]
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["signature"] != signature:
            raise SystemExit(f"Las particiones guardadas en {folder} se crearon con otra configuración. "
                             "Bórralas a mano si de verdad quieres rehacerlas: cambian todos los resultados.")
        return {s: _read_split(folder, s) for s in names}, manifest

    frames = load_raw(name, spec)
    notes = {}
    if "all" in frames:
        df, notes["limpieza"] = _drop_duplicates(frames["all"])
        s = spec["split"]
        rest, test = train_test_split(df, test_size=s["test"], stratify=df.label, random_state=s["seed"])
        train, val = train_test_split(rest, test_size=s["val"] / (s["train"] + s["val"]), stratify=rest.label,
                                      random_state=s["seed"])
        frames = {"train": train, "val": val, "test": test}
    elif set(frames) != {"test"}:
        test_keys = set(_key(frames["test"].text))
        val_leak = _key(frames["val"].text).isin(test_keys)
        frames["val"] = frames["val"][~val_leak]
        train_leak = _key(frames["train"].text).isin(test_keys | set(_key(frames["val"].text)))
        frames["train"] = frames["train"][~train_leak]
        notes["fugas_eliminadas"] = {"train": int(train_leak.sum()), "val": int(val_leak.sum())}

    folder.mkdir(parents=True, exist_ok=True)
    for s in names:
        frames[s].to_csv(folder / f"{s}.csv", index=False)
    manifest = {"dataset": name, "signature": signature, "repo": spec["repo"], "revision": spec.get("revision"),
                "license": spec.get("license"), "label_map": spec["label_map"], **notes,
                "tamaños": {s: len(frames[s]) for s in names},
                "positivos": {s: int(frames[s].label.sum()) for s in names}}
    write_json(manifest_path, manifest)
    return {s: _read_split(folder, s) for s in names}, manifest


def _read_split(folder, split):
    df = pd.read_csv(folder / f"{split}.csv", dtype=str, keep_default_na=False)
    df["label"] = df.label.astype(int)
    return df


def subsample(df, n, seed):
    if not n or n >= len(df):
        return df
    return train_test_split(df, train_size=n, stratify=df.label, random_state=seed)[0].reset_index(drop=True)


def load_lexicon(spec):
    path = _download(spec, next(iter(spec["files"].values())))
    with open(path, encoding="utf-8") as f:
        return sorted({line.strip() for line in f if line.strip()})


def load_ner(spec):
    out = {}
    for split, filename in spec["files"].items():
        df = _read(_download(spec, filename))
        rows = [(list(t), [spec["tags"][i] for i in tags]) for t, tags in zip(df.tokens, df.ner_tags) if len(t)]
        out[split] = rows
    return out
