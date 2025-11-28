from pydantic import BaseModel

class traintic(BaseModel):
    bowpath: str
    bowrules : str
    csv_train: str
    csv_val : str
    nlayers: int
    hidden_dim: int = 512
    number_heads: int = 8
    numworkers: int = 4
    length: int
    batch_size: int
    epochs: int = 100
    lr: float = 1e-5
    eps: float = 1e-7
    name : str = ""
    tokenized: str = True
    checkpoint: str = ""
    precheckpoint: str = ""
    mode : str = "spam_nav" # 'spam','spam_nav',"transformer","cnn","hrm"
    ouputonnx: str
    opset : int

class testic(BaseModel):
    bowpath: str
    bowrules : str
    csv_test: str
    nlayers: int
    hidden_dim: int = 512
    number_heads: int = 8
    numworkers: int = 4
    length: int 
    batch_size: int
    name : str = ""
    tokenized: str = True
    checkpoint: str
    precheckpoint: str
    mode : str = "spam_nav" # 'spam','spam_nav',"transformer","cnn","hrm"
