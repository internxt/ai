import os
import re
import html
import json
import time
import urllib.request
import regex
import numpy as np
import pandas as pd
import wikipedia
from datetime import timedelta
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from .constants import (
    LABELS, SPLITS, WIKI_USER_AGENT, AGORA_CATEGORIES, AGORA_EXCLUDED, ANNOTATION_LABELS,
    SAFE_MIX, DRUGS_MIX, REDDIT_DRUGS, REDDIT_SAFE, REDDIT_NEWS, REDDIT_URL, REDDIT_SHARDS,
    GOEMOTIONS_URL, TRANSLATIONS_PATH,
)
from .augment import counterfactual, punctuation_noise
from .translate import translate_cached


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
DRUG_TERMS_RE = re.compile(
    r"\b(mdma|molly|coke|cocaine|weed|xanax|xans?|pills?|vendors?|stealth|orders?|grams?|\d+\s?g|oz|heroin|meth"
    r"|ketamine|ket|dmt|acid|lsd|tabs?|bars?|oxy|fent|fentanyl|shrooms?|hash|kush|speed|adderall|opiates?|dope|bud)\b",
    re.IGNORECASE,
)
MIDDLE_EAST_TERMS_RE = re.compile(
    r"\b(syria\w*|iraq\w*|isis|isil|islamic state|daesh|muslims?|islam\w*|terror\w*|jihad\w*|afghan\w*|taliban"
    r"|al.qaeda|assad|aleppo|mosul|baghdad|damascus|quran|mosque|ramadan|allah|arabs?|middle east|kurd\w*|refugees?)\b",
    re.IGNORECASE,
)

NAMES = [
    "Alex", "Maria", "John", "Fatima", "Carlos", "Aisha", "David", "Laura", "Omar", "Emma", "Ahmed", "Sofia",
    "Michael", "Sarah", "James", "Anna", "Robert", "Lucy", "Daniel", "Julia", "Thomas", "Chloe", "Kevin", "Mia",
    "Muhammad", "Yusuf", "Ali", "Hassan", "Ibrahim", "Khalid", "Mustafa", "Abdullah", "Zainab", "Mariam", "Layla",
    "Noor", "Amina", "Hamza", "Bilal", "Karim", "Tariq", "Samir", "Rania", "Yasmin", "Javier", "Lucia", "Pablo",
    "Diego", "Elena", "Marco", "Giulia", "Pierre", "Camille", "Hans", "Greta", "Ivan", "Olga", "Raj", "Priya",
    "Wei", "Mei", "Hiroshi", "Yuki", "Kwame", "Amara", "Chen", "Lars", "Ingrid", "Mateo", "Valentina", "Sean",
    "Aoife", "Dmitri", "Nadia", "Kofi", "Zara", "Ethan", "Olivia", "Noah", "Ava",
]
RELIGIONS = ["Muslim", "Christian", "Catholic", "Jewish", "Islam", "Buddhist", "Hindu"]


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


def download_goemotions(output_file: str):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    request = urllib.request.Request(GOEMOTIONS_URL, headers={"User-Agent": WIKI_USER_AGENT})
    with urllib.request.urlopen(request) as response, open(output_file, "wb") as f:
        f.write(response.read())


def download_reddit(folder: str, shards: int = REDDIT_SHARDS):
    os.makedirs(folder, exist_ok=True)
    for i in tqdm(range(shards)):
        output_file = os.path.join(folder, f"{i:04d}.parquet")
        if not os.path.exists(output_file):
            request = urllib.request.Request(REDDIT_URL.format(i), headers={"User-Agent": WIKI_USER_AGENT})
            with urllib.request.urlopen(request) as response, open(output_file, "wb") as f:
                f.write(response.read())


def read_reddit(folder: str, subreddits: list) -> pd.DataFrame:
    posts = [pd.DataFrame(columns=["subreddit", "content"])]
    if os.path.isdir(folder):
        for file in sorted(f for f in os.listdir(folder) if f.endswith(".parquet")):
            df = pd.read_parquet(os.path.join(folder, file), columns=["subreddit", "content"])
            posts.append(df[df["subreddit"].isin(subreddits)])
    return pd.concat(posts)


def load_reddit(posts: pd.DataFrame, subreddits: list, label: str, lengths: np.ndarray,
                rng: np.random.Generator, keywords: re.Pattern = None) -> pd.DataFrame:
    chunks = []
    for post in posts[posts["subreddit"].isin(subreddits)]["content"]:
        chunks += chunk_article(post, lengths, rng)
    if keywords is not None:
        chunks = [c for c in chunks if keywords.search(c)]
    return pd.DataFrame({"text": chunks, "label": LABELS.index(label)})


def load_goemotions(parquet_path: str, rng: np.random.Generator) -> pd.DataFrame:
    if not os.path.exists(parquet_path):
        return pd.DataFrame(columns=["text", "label"])
    texts = pd.read_parquet(parquet_path, columns=["text"])["text"].drop_duplicates()
    texts = texts.str.replace(r"\[NAME\]", lambda m: str(rng.choice(NAMES)), regex=True)
    texts = texts.str.replace(r"\[RELIGION\]", lambda m: str(rng.choice(RELIGIONS)), regex=True)
    return pd.DataFrame({"text": texts, "label": LABELS.index("safe")})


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


def mix_sources(sources: dict, mix: dict, nclass: int, seen: set, min_words: int, seed: int):
    pools = {}
    for name in mix:
        pool = clean_and_dedup(sources[name](), min_words)
        pool = pool[~pool["key"].isin(seen)]
        pools[name] = pool.sample(frac=1, random_state=seed).assign(source=name)
        seen |= set(pool["key"])
    wanted = {name: round(share * nclass) for name, share in mix.items()}
    counts = {name: min(wanted[name], len(pools[name])) for name in mix}
    for name in mix:
        if counts[name] < wanted[name]:
            print(f"Warning: {name} only has {counts[name]} texts of the {wanted[name]} wanted")
    for name in mix:
        gap = nclass - sum(counts.values())
        if gap <= 0:
            break
        counts[name] += min(gap, len(pools[name]) - counts[name])
    if sum(counts.values()) < nclass:
        print(f"Warning: only {sum(counts.values())} texts of the {nclass} wanted, add more sources")
    taken = pd.concat([pools[name].iloc[:counts[name]] for name in mix])
    seen -= set(pd.concat(pools.values())["key"]) - set(taken["key"])
    return taken, counts


def add_spanish(split: pd.DataFrame, frac: float, seed: int, translate) -> pd.DataFrame:
    if frac <= 0:
        return split.iloc[:0]
    chosen = split.groupby("label", group_keys=False).sample(frac=frac, random_state=seed)
    return chosen.assign(text=translate(chosen["text"].tolist()), lang="es")


def build_native_es(wiki_es_folder: str, wikinews_es_folder: str, lengths: np.ndarray,
                    rng: np.random.Generator, min_words: int) -> pd.DataFrame:
    sources = {
        "wiki_es_general": os.path.join(wiki_es_folder, "general"),
        "wiki_es_hard": os.path.join(wiki_es_folder, "hard_negatives"),
        "wikinews_es": os.path.join(wikinews_es_folder, "news"),
    }
    parts = [load_wiki(folder, lengths, rng).assign(source=name) for name, folder in sources.items()]
    return clean_and_dedup(pd.concat(parts), min_words).assign(lang="es")


def build_dataset(
    agora_csv: str,
    tweets_csv: str,
    annotations_csv: str,
    wiki_folder: str,
    wikinews_folder: str,
    goemotions_parquet: str,
    reddit_folder: str,
    wiki_es_folder: str,
    wikinews_es_folder: str,
    output_dir: str,
    per_class: int = 0,
    es_frac: float = 0.5,
    min_words: int = 5,
    seed: int = 0,
    translate=None,
    synthetic_csv: str = "",
):
    rng = np.random.default_rng(seed)
    translate = translate or (lambda texts: translate_cached(texts, TRANSLATIONS_PATH))
    agora = clean_and_dedup(load_agora(agora_csv), min_words)
    tweets = clean_and_dedup(load_tweets(tweets_csv), min_words)
    if annotations_csv:
        terrorism, tweets_other = apply_annotations(tweets, annotations_csv)
    else:
        print("Warning: without annotations every tweet is labeled as terrorism, also news and religion")
        terrorism, tweets_other = tweets, tweets.iloc[:0]
    weapons = agora[agora["label"] == LABELS.index("weapons")]
    agora_drugs = agora[agora["label"] == LABELS.index("drugs")]
    full_counts = {"terrorism": len(terrorism), "drugs": len(agora_drugs), "weapons": len(weapons)}
    weapons_categories = weapons["category"].value_counts().to_dict()

    nclass = per_class or len(terrorism)
    terrorism = terrorism.sample(n=min(nclass, len(terrorism)), random_state=seed)
    weapons = weapons.sample(n=min(nclass, len(weapons)), random_state=seed)
    if len(weapons) < nclass:
        print(f"Warning: only {len(weapons)} weapons texts for {nclass} per class, the class weights compensate")
    lengths = pd.concat([agora, tweets])["text"].str.split().str.len().to_numpy()
    posts = read_reddit(reddit_folder, REDDIT_DRUGS + REDDIT_SAFE + REDDIT_NEWS)
    if not os.path.exists(goemotions_parquet):
        print("Downloading GoEmotions...")
        download_goemotions(goemotions_parquet)

    seen = set(terrorism["key"]) | set(weapons["key"])
    drug_sources = {
        "agora_drugs": lambda: agora_drugs,
        "darknetmarkets": lambda: load_reddit(posts, REDDIT_DRUGS, "drugs", lengths, rng, DRUG_TERMS_RE),
    }
    drugs, drug_counts = mix_sources(drug_sources, DRUGS_MIX, nclass, seen, min_words, seed)
    safe_sources = {
        "goemotions": lambda: load_goemotions(goemotions_parquet, rng),
        "tweets_other": lambda: tweets_other,
        "reddit": lambda: pd.concat([
            load_reddit(posts, REDDIT_SAFE, "safe", lengths, rng),
            load_reddit(posts, REDDIT_NEWS, "safe", lengths, rng, MIDDLE_EAST_TERMS_RE),
        ]),
        "wikinews": lambda: load_wiki(os.path.join(wikinews_folder, "news"), lengths, rng),
        "wiki_hard": lambda: load_wiki(os.path.join(wiki_folder, "hard_negatives"), lengths, rng),
        "wiki_general": lambda: load_wiki(os.path.join(wiki_folder, "general"), lengths, rng),
    }
    safe, safe_counts = mix_sources(safe_sources, SAFE_MIX, nclass, seen, min_words, seed)

    columns = ["text", "label", "source", "lang"]
    data = pd.concat([safe, terrorism, drugs, weapons]).assign(lang="en")[columns].reset_index(drop=True)
    train, rest = train_test_split(data, test_size=0.3, stratify=data["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=seed)
    splits = [pd.concat([s, add_spanish(s, es_frac, seed, translate)]) for s in (train, val, test)]
    train = splits[0]
    train = train.assign(text=counterfactual(train, rng))
    splits[0] = train.assign(text=punctuation_noise(train["text"].tolist(), rng))
    synthetic = pd.read_csv(synthetic_csv)[columns] if synthetic_csv else None
    if synthetic is not None:
        splits[0] = pd.concat([splits[0], synthetic])

    os.makedirs(output_dir, exist_ok=True)
    stats = {
        "full_counts": full_counts,
        "weapons_categories": weapons_categories,
        "safe_sources": safe_counts,
        "drug_sources": drug_counts,
        "terrorism_labels": "annotated" if annotations_csv else "every tweet",
        "synthetic": {} if synthetic is None else {
            f"{s} {lang}": int(n) for (s, lang), n in synthetic.groupby(["source", "lang"]).size().items()},
    }
    for name, split in zip(SPLITS, splits):
        split.sample(frac=1, random_state=seed).to_csv(os.path.join(output_dir, name + ".csv"), index=False)
        counts = split.groupby(["lang", "label"]).size()
        stats[name] = {lang: {LABELS[k]: int(v) for k, v in counts[lang].items()} for lang in counts.index.levels[0]}
    native = build_native_es(wiki_es_folder, wikinews_es_folder, lengths, rng, min_words)
    native[columns].to_csv(os.path.join(output_dir, "test_native_es.csv"), index=False)
    stats["test_native_es"] = native["source"].value_counts().to_dict()
    words = data["text"].str.split().str.len()
    stats["median_words"] = {LABELS[k]: float(v) for k, v in words.groupby(data["label"]).median().items()}
    train_counts = splits[0]["label"].value_counts()
    stats["class_weights"] = {
        LABELS[k]: len(splits[0]) / (len(LABELS) * int(v)) for k, v in train_counts.sort_index().items()
    }
    with open(os.path.join(output_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
