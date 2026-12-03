import torch

from . import register
from ._common import encode, pairs


@torch.no_grad()
def _attentions(model, tokenizer, text):
    enc, offsets = encode(model, tokenizer, text)
    maps = model(**enc, output_attentions=True).attentions
    if not maps or maps[0] is None:
        raise ValueError("El modelo no devuelve mapas de atención; cárgalo con attention='eager'")
    return [a[0].mean(dim=0) for a in maps], offsets


@register("atencion_ultima_capa")
def last_layer(model, tokenizer, text, *, target=None, state=None, **_):
    maps, offsets = _attentions(model, tokenizer, text)
    return pairs(text, maps[-1][0].tolist(), offsets)


@register("attention_rollout")
def rollout(model, tokenizer, text, *, target=None, state=None, **_):
    maps, offsets = _attentions(model, tokenizer, text)
    eye = torch.eye(maps[0].shape[0], device=maps[0].device)
    joint = eye
    for a in maps:
        a = 0.5 * a + 0.5 * eye
        joint = (a / a.sum(dim=-1, keepdim=True)) @ joint
    return pairs(text, joint[0].tolist(), offsets)
