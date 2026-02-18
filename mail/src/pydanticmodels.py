from pydantic import BaseModel

class hugface(BaseModel):
    pretrain: bool


class pretraintic(BaseModel):
    csv_train: str
    csv_val: str
    numworkers: int = 4
    batch_size: int
    epochs: int = 100
    lr: float = 1e-5
    eps: float = 1e-7
    name: str = ""
    tokenized: str = True
    checkpoint: str = ""


class traintic(BaseModel):
    csv_train: str
    csv_val: str
    numworkers: int = 4
    batch_size: int
    epochs: int = 100
    lr: float = 1e-5
    eps: float = 1e-7
    name: str = ""
    tokenized: str = True
    checkpoint: str = ""
    precheckpoint: str = ""


class testic(BaseModel):
    csv_test: list
    numworkers: int = 4
    batch_size: int
    tokenized: str = True
    checkpoint: str
    bits16: bool

class exportic(BaseModel):
    checkpoint: str = ""
    ouputonnx: str
    opset: int
    name: str = "prueba"
    bits16 : bool


class quantizetic(BaseModel):
    apply : bool = False
    mode: str = "static" # static, dynamic
    setup: str = "eager" # eager, fx


class configall(BaseModel):
    bowpath: str
    bowrules: str
    nlayers: int
    length: int = 350
    hidden_dim: int = 512
    number_heads: int = 8
    nclasses: int = 2
    classlayers: int = 1
    device: str = "cuda"
    pos_encoding: str = "cos"  # cos, abs, rope, alibi
    mode: str = "spam_nav"  # 'spam', 'spam_nav', "transformer", "huggingface", "hrm"
    quantize: quantizetic
    huggingface: hugface
    pretraining: pretraintic
    training: traintic
    testing: testic
    exporting: exportic


class LIMEpy(BaseModel):
    device: str
    length: int
    nsamples: int = 40
    nclasses: int = 2
    tolerance: float = 1e-5
    niterations: int = 40
    lr: float = 1e-2
