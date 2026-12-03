import torch
from captum.attr import IntegratedGradients

from . import register
from ._common import encode, pairs, predicted_class


@register("integrated_gradients")
def explain(model, tokenizer, text, *, target=None, state=None, steps=50, **_):
    target = predicted_class(model, tokenizer, text) if target is None else target
    enc, offsets = encode(model, tokenizer, text)
    ids = enc["input_ids"]
    special = torch.tensor([end <= start for start, end in offsets], device=ids.device)
    baseline_ids = torch.where(special, ids, torch.full_like(ids, tokenizer.pad_token_id))
    embed = model.get_input_embeddings()
    with torch.no_grad():
        inputs, baselines = embed(ids), embed(baseline_ids)

    def forward(embeddings, mask):
        logits = model(inputs_embeds=embeddings, attention_mask=mask).logits
        others = [c for c in range(logits.shape[1]) if c != target]
        return logits[:, target] - torch.logsumexp(logits[:, others], dim=1)

    attributions = IntegratedGradients(forward).attribute(
        inputs, baselines=baselines, additional_forward_args=(enc["attention_mask"],), n_steps=steps,
        internal_batch_size=steps)
    return pairs(text, attributions[0].sum(dim=-1).tolist(), offsets)
