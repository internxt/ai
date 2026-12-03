import json
import torch as to
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR


def loadJSON(jsonpath: str) -> dict:
    with open(jsonpath, "r", encoding="utf-8") as openfile:
        json_object = json.load(openfile)
    return json_object


def cosine_schedule(optimizer: to.optim.Optimizer, num_warmup_steps: int, num_training_steps: int) -> SequentialLR:
    warmup_scheduler = LinearLR(optimizer, start_factor=0.001, end_factor=1.0, total_iters=num_warmup_steps)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=num_training_steps - num_warmup_steps, eta_min=0)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[num_warmup_steps])
    return scheduler
