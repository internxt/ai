from pydantic import BaseModel

class trainer(BaseModel):
    nclasses: str
    csv_train: str
    csv_val : str
    nlayers: int
    hidden_dim: int
    number_heads: int
    resolution: int 
    partition: int
    batch_size: int
    epochs: int
    lr: float
    eps: float
    name : str

class scores(BaseModel):
    loss : float
    iteration: int
    accuracies : dict[str,float]
    recalls: dict[str,float]
    fscores: dict[str,float]

class historic_scores(BaseModel):
    iteration: int
    logs: list[scores]
