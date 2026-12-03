import os
import re
import html
import time
import regex
import numpy as np
import pandas as pd
import wikipedia
from datetime import timedelta
from tqdm import tqdm
from .constants import LABELS, WIKI_USER_AGENT, AGORA_CATEGORIES, AGORA_EXCLUDED, ANNOTATION_LABELS


URL_RE = re.compile(r"(\bhttps?\S*|www\.\S+|\S+\.co/\S+)", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+:?")
HASHTAG_RE = re.compile(r"#(\w+)")
RT_RE = re.compile(r"^\s*RT\b:?", re.IGNORECASE)
TRANSLATION_RE = re.compile(r"english translation\s*:?", re.IGNORECASE)
AGORA_FIELD_RE = re.compile(r"\b(item|quanty)\s*::", re.IGNORECASE)
DECORATION_RE = re.compile(r"[*=~_\-#]{3,}")
TRUNCATION_RE = re.compile(r"\s*(\.\.\.|…)\s*$")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
WIKI_TAIL_RE = re.compile(
    r"\n\s*(See also|References|External links|Further reading|Notes|Bibliography|Sources|Related news"
    r"|Véase también|Referencias|Enlaces externos|Bibliografía|Notas|Fuentes|Noticias relacionadas)\s*\n"
)


def text_curate(longstr: str):
    accept = True
    newstr = ""
    cutstr = longstr.split(" ")
    for word in cutstr:
        if len(word) < 25:
            newstr += word +" "
    if len(newstr) < 8:
        accept = False
    return  newstr, accept


def with_retries(fn, *args, retries: int = 5, **kwargs):
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except wikipedia.exceptions.WikipediaException:
            raise
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))


def scrap_wiki(terms: list, output_folder: str, lang: str, api_url: str = "", nresults: int = 5):
    try:
        wikipedia.set_lang(lang)
    except:
        print("Could not set language")
        return
    if api_url:
        wikipedia.wikipedia.API_URL = api_url
    wikipedia.set_user_agent(WIKI_USER_AGENT)
    wikipedia.set_rate_limiting(True, min_wait=timedelta(milliseconds=200))
    os.makedirs(output_folder, exist_ok=True)

    failed = []
    for term in tqdm(terms):
        try:
            results = with_retries(wikipedia.search, term, results=nresults)
        except:
            failed.append(term)
            continue
        for r in results:
            try:
                page = with_retries(wikipedia.page, r, auto_suggest=False)
                text = page.content
                text = text.replace("=", "")
                title = page.title.replace("/", "_")
                out_file = os.path.join(output_folder, title + ".txt")
                if os.path.exists(out_file) is False:
                    with open(out_file, "w", encoding= "utf-8") as f:
                        f.write(text)
            except:
                failed.append(r)
    if failed:
        print(f"{len(failed)} searches or pages failed (disambiguation pages are expected): {failed[:10]}")


def clean_text(text: str) -> str:
    text = html.unescape(str(text))
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(lambda m: m.group(1).replace("_", " "), text)
    text = RT_RE.sub(" ", text)
    text = TRANSLATION_RE.sub(" ", text)
    text = AGORA_FIELD_RE.sub(" ", text)
    text = text.replace("::", ":")
    text = DECORATION_RE.sub(" ", text)
    text = " ".join(text.split())
    text = TRUNCATION_RE.sub("", text)
    return text


def dedup_key(text: str) -> str:
    return " ".join(re.sub(r"\W+", " ", text.lower()).split())


def agora_label(category: str):
    label = AGORA_CATEGORIES.get(category.split("/")[0].strip())
    if label == "weapons" and any(word in category for word in AGORA_EXCLUDED):
        return None
    return label


def load_agora(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="ignore")
    df.columns = df.columns.str.strip()
    category = df["Category"].fillna("").astype(str)
    names = category.map(agora_label)
    text = df["Item"].fillna("") + " " + df["Item Description"].fillna("")
    agora = pd.DataFrame({"text": text, "name": names, "category": category})[names.notna()]
    return pd.DataFrame({
        "text": agora["text"],
        "label": agora["name"].map(LABELS.index),
        "source": "agora_" + agora["name"],
        "category": agora["category"],
    })


def load_tweets(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="ignore")
    return pd.DataFrame({"text": df["tweets"].fillna(""), "label": LABELS.index("terrorism"), "source": "tweets"})


def apply_annotations(tweets: pd.DataFrame, annotations_csv: str):
    annotations = pd.read_csv(annotations_csv, keep_default_na=False)
    annotations = annotations[annotations["label"].str.strip() != ""]
    unknown = set(annotations["label"].str.strip()) - set(ANNOTATION_LABELS)
    if unknown:
        raise ValueError(f"Unknown labels in {annotations_csv}: {sorted(unknown)}, use {list(ANNOTATION_LABELS)}")
    names = dict(zip(annotations["key"], annotations["label"].str.strip().map(ANNOTATION_LABELS)))
    name = tweets["key"].map(names)
    glorification = tweets[name == "terrorism"].assign(label=LABELS.index("terrorism"), source="tweets")
    other = tweets[name == "safe"].assign(label=LABELS.index("safe"), source="tweets_other")
    return glorification, other


def chunk_article(text: str, lengths: np.ndarray, rng: np.random.Generator) -> list:
    body = WIKI_TAIL_RE.split(text)[0]
    paragraphs = [p.strip() for p in body.split("\n") if len(p.split()) >= 8]
    sentences = [s for p in paragraphs for s in SENTENCE_RE.split(p)]
    chunks = []
    current = []
    target = rng.choice(lengths)
    for sentence in sentences:
        current += sentence.split()
        if len(current) >= target:
            chunk, accept = text_curate(" ".join(current[:target]))
            if accept:
                chunks.append(chunk.strip())
            current = []
            target = rng.choice(lengths)
    return chunks


def load_wiki(folder: str, lengths: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    chunks = []
    if os.path.isdir(folder):
        for file in sorted(os.listdir(folder)):
            if file.endswith(".txt"):
                with open(os.path.join(folder, file), "r", encoding="utf-8") as f:
                    chunks += chunk_article(f.read(), lengths, rng)
    return pd.DataFrame({"text": chunks, "label": LABELS.index("safe")})


def latin_ratio(text: str) -> float:
    letters = regex.findall(r"\p{L}", text)
    return sum(1 for c in letters if regex.match(r"\p{Latin}", c)) / max(len(letters), 1)


def clean_and_dedup(df: pd.DataFrame, min_words: int) -> pd.DataFrame:
    df = df.assign(text=df["text"].map(clean_text).astype(object))
    df = df[df["text"].str.split().str.len() >= min_words]
    df = df[df["text"].map(latin_ratio) >= 0.5]
    return df.assign(key=df["text"].map(dedup_key)).drop_duplicates("key")
