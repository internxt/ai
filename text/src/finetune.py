import os
import re
import numpy as np
import pandas as pd
import torch as to
from torch import nn
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from .constants import LABELS
from .loss import smoothedCE
from .evidence import evidenceDetector, inspectedEvidence, noisyORLoss
from .baseline import read_split
from .pydanticmodels import finetuneconfig
from .trainers import class_weights, fit
from .spelling import normalize_text, misspell

EMOJI_MODIFIERS = re.compile("[\U0001F3FB-\U0001F3FF︎️]")


def read_emojis(emojis_path: str) -> list:
    with open(emojis_path, "r", encoding="utf-8") as f:
        return [emoji for line in f for emoji in line.split("#")[0].split()]


class finetunedDetector(nn.Module):
    def __init__(self, model: nn.Module):
        super(finetunedDetector, self).__init__()
        self.model = model

    def forward(self, input_ids: to.Tensor, attention_mask: to.Tensor):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


class inspectedDetector(nn.Module):
    def __init__(self, detector: finetunedDetector):
        super(inspectedDetector, self).__init__()
        self.model = detector.model

    def forward(self, input_ids: to.Tensor, attention_mask: to.Tensor):
        out = self.model.electra(input_ids=input_ids, attention_mask=attention_mask,
                                 output_hidden_states=True, output_attentions=True)
        classifier = self.model.classifier
        head = classifier.activation(classifier.dense(out.hidden_states[-1][:, 0]))
        cls_layers = to.stack([hidden[:, 0] for hidden in out.hidden_states], dim=1)
        cls_attention = to.stack([attention[:, :, 0].mean(dim=1) for attention in out.attentions], dim=1)
        return classifier.out_proj(head), out.hidden_states[0], cls_layers, cls_attention, head


def export_finetuned_onnx(model: nn.Module, tokenizer, output_file: str, opset: int):
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    example = encode_texts(tokenizer, ["hola", "un texto más largo que el primero"], 16)
    batch, tokens = {0: "batch"}, {0: "batch", 1: "tokens"}
    axes = {"input_ids": tokens, "attention_mask": tokens, "output": batch, "embeddings": tokens,
            "cls_layers": batch, "cls_attention": {0: "batch", 2: "tokens"}}
    if isinstance(model, evidenceDetector):
        inspected = inspectedEvidence(model)
        outputs = ["output", "evidence"] + (["lexical"] if model.local else []) + ["leak", "embeddings", "cls_layers",
                                                                                   "cls_attention"]
        axes.update({name: tokens for name in ("evidence", "lexical") if name in outputs})
        axes["leak"] = batch
    else:
        inspected = inspectedDetector(model)
        outputs = ["output", "embeddings", "cls_layers", "cls_attention", "head"]
        axes["head"] = batch
    to.onnx.export(
        inspected.cpu().eval(),
        (example["input_ids"], example["attention_mask"]),
        output_file,
        input_names=["input_ids", "attention_mask"],
        output_names=outputs,
        opset_version=opset,
        dynamic_axes=axes,
        dynamo=False,
    )


def load_finetuned(cf: finetuneconfig):
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    accents = {} if cf.strip_accents is None else {"strip_accents": cf.strip_accents}
    tokenizer = AutoTokenizer.from_pretrained(cf.model, **accents)
    tokenizer.add_tokens(read_emojis(cf.emojis))
    if cf.head == "evidence":
        encoder = AutoModel.from_pretrained(cf.model)
        encoder.resize_token_embeddings(len(tokenizer))
        special = [tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id]
        continues = None
        if cf.evidence_words:
            continues = [token.startswith("##") for token in tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))]
        return tokenizer, evidenceDetector(encoder, special, cf.nclasses, cf.evidence_source == "local", continues)
    model = AutoModelForSequenceClassification.from_pretrained(cf.model, num_labels=cf.nclasses)
    model.resize_token_embeddings(len(tokenizer))
    return tokenizer, finetunedDetector(model)


def prepare_texts(texts: list, normalize: bool) -> list:
    texts = [EMOJI_MODIFIERS.sub("", str(t)) for t in texts]
    return [normalize_text(t) for t in texts] if normalize else texts


def encode_texts(tokenizer, texts: list, length: int, normalize: bool = False) -> dict:
    return tokenizer(prepare_texts(texts, normalize), padding="max_length", truncation=True, max_length=length,
                     return_tensors="pt")


def read_texts(cf: finetuneconfig, split: str) -> pd.DataFrame:
    df = read_split(os.path.join(cf.data_dir, split + ".csv"))
    return df[df["lang"].isin(cf.langs)].reset_index(drop=True)


class encodedDataset(Dataset):
    def __init__(self, tokenizer, df: pd.DataFrame, length: int, normalize: bool = False):
        encoded = encode_texts(tokenizer, df["text"].tolist(), length, normalize)
        self.input_ids = encoded["input_ids"]
        self.attention_mask = encoded["attention_mask"]
        self.labels = to.as_tensor(df["label"].to_numpy(), dtype=to.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.input_ids[index], self.attention_mask[index], self.labels[index]


def train_finetuned(model: nn.Module, tokenizer, cf: finetuneconfig, device: str):
    model.to(device)
    train = read_texts(cf, "train")
    for path in cf.synthetic:
        synthetic = read_split(path)
        synthetic = synthetic[synthetic["lang"].isin(cf.langs)]
        print(f"Texts of {path} added to train: {len(synthetic)}")
        train = pd.concat([train, synthetic], ignore_index=True)
    if cf.augment > 0:
        rng = np.random.default_rng(0)
        copies = train.sample(frac=cf.augment, random_state=0)
        copies = copies.assign(text=[misspell(str(t), lang, rng) for t, lang in zip(copies["text"], copies["lang"])])
        print(f"Misspelled copies added to train: {len(copies)}")
        train = pd.concat([train, copies], ignore_index=True)
    train_dataset = encodedDataset(tokenizer, train, cf.length, cf.normalize)
    val_dataset = encodedDataset(tokenizer, read_texts(cf, "val"), cf.length, cf.normalize)
    print(f"Texts in {', '.join(cf.langs)}: train {len(train_dataset)} | val {len(val_dataset)}")
    train_dataloader = DataLoader(train_dataset, batch_size=cf.training.batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=cf.training.batch_size, shuffle=False)
    weights = class_weights(train_dataset.labels, cf.nclasses)
    print("Class weights: " + ", ".join(f"{l} {w:.2f}" for l, w in zip(LABELS, weights.tolist())))
    if cf.head == "evidence":
        loss_fun = noisyORLoss(model, weights.to(device), cf.evidence_penalty, cf.evidence_scale)
    else:
        loss_fun = smoothedCE(weights.to(device), 0.1)
    fit(model, loss_fun, train_dataloader, val_dataloader, cf.training, device)


def finetuned_probabilities(model: finetunedDetector, tokenizer, texts: list, length: int, device: str,
                            normalize: bool = False, batch_size: int = 128) -> np.ndarray:
    model.to(device).eval()
    encoded = encode_texts(tokenizer, texts, length, normalize)
    probabilities = []
    with to.no_grad():
        for start in tqdm(range(0, len(texts), batch_size), leave=False):
            batch = slice(start, start + batch_size)
            logits = model(encoded["input_ids"][batch].to(device), encoded["attention_mask"][batch].to(device))
            probabilities.append(to.softmax(logits, dim=1).cpu())
    return to.cat(probabilities).numpy()


def test_finetuned(model: finetunedDetector, tokenizer, cf: finetuneconfig, device: str):
    df = read_texts(cf, cf.testing.split)
    preds = finetuned_probabilities(model, tokenizer, df["text"].tolist(), cf.length, device, cf.normalize).argmax(axis=1)
    labels = list(range(len(LABELS)))
    for lang, part in df.assign(predicted=preds).groupby("lang"):
        print(f"*** {cf.testing.split} {lang} ***")
        print(classification_report(part["label"], part["predicted"], labels=labels, target_names=LABELS, digits=4, zero_division=0))
        print("Confusion matrix (rows: true, columns: predicted) " + str(LABELS))
        print(confusion_matrix(part["label"], part["predicted"], labels=labels))
