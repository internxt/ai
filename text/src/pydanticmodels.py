from typing import Literal, Optional
from pydantic import BaseModel
from .constants import LABELS


class traintic(BaseModel):
    batch_size: int = 64
    epochs: int = 20
    lr: float = 3e-4
    eps: float = 1e-7
    name: str = "text_v3"
    checkpoint: str = ""
    select: Literal["loss", "f1"] = "loss"
    head_lr: Optional[float] = None


class testic(BaseModel):
    checkpoint: str
    split: str = "test"
    batch_size: int = 256


class exportic(BaseModel):
    checkpoint: str
    outputonnx: str = "app_demo/onnx"
    opset: int = 17
    name: str = "text_v3"
    quantize: bool = True


class finetuneconfig(BaseModel):
    model: str = "Recognai/selectra_small"
    data_dir: str = "src/data"
    langs: list = ["es"]
    synthetic: list = []
    augment: float = 0.0
    strip_accents: Optional[bool] = None
    normalize: bool = False
    emojis: str = "src/config/emojis.txt"
    tokenizer_json: str = "app_demo/vocab/tokenizer_selectra_es_v1.json"
    head: Literal["classifier", "evidence"] = "classifier"
    evidence_source: Literal["contextual", "local"] = "contextual"
    evidence_words: bool = False
    evidence_penalty: float = 0.0
    evidence_scale: float = 0.01
    length: int = 128
    nclasses: int = len(LABELS)
    device: str = "mps"
    training: traintic
    testing: testic
    exporting: exportic
