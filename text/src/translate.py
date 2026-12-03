import os
import pandas as pd
from tqdm import tqdm
from .constants import TRANSLATION_MODEL


def translate_texts(texts: list, model_name: str = TRANSLATION_MODEL, batch_size: int = 32, max_words: int = 150) -> list:
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name).to(device).eval()
    cut = [" ".join(t.split()[:max_words]) for t in texts]
    order = sorted(range(len(cut)), key=lambda i: len(cut[i]))
    translated = [""] * len(cut)
    for start in tqdm(range(0, len(order), batch_size)):
        batch = order[start:start + batch_size]
        inputs = tokenizer([cut[i] for i in batch], return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            outputs = model.generate(**inputs.to(device), max_new_tokens=320)
        for i, text in zip(batch, tokenizer.batch_decode(outputs, skip_special_tokens=True)):
            translated[i] = text
    return translated


def translate_cached(texts: list, cache_path: str, translate=translate_texts) -> list:
    cache = {}
    if os.path.exists(cache_path):
        saved = pd.read_csv(cache_path, keep_default_na=False)
        cache = dict(zip(saved["en"], saved["es"]))
    missing = [t for t in dict.fromkeys(texts) if t not in cache]
    if missing:
        print(f"Translating {len(missing)} texts ({len(texts) - len(missing)} already in {cache_path})")
        new = translate(missing)
        cache.update(zip(missing, new))
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        pd.DataFrame({"en": list(cache), "es": list(cache.values())}).to_csv(cache_path, index=False)
    return [cache[t] for t in texts]
