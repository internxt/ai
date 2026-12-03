from typing import Literal, Optional
from pydantic import BaseModel


class traintic(BaseModel):
    batch_size: int = 64
    epochs: int = 20
    lr: float = 3e-4
    eps: float = 1e-7
    name: str = "text_v3"
    checkpoint: str = ""
    select: Literal["loss", "f1"] = "loss"
    head_lr: Optional[float] = None
