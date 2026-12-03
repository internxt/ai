import os
import json
import click
import numpy as np
from .constants import *
from .utils import loadJSON
from .dataset import scrap_wiki, build_dataset, download_reddit
from .annotation import export_for_annotation, agreement, export_fragments, build_test_set
from .baseline import run_baseline, read_split
from .calibrate import decide, calibrate
from .pydanticmodels import exportic, finetuneconfig


def get_device(device: str) -> str:
    import torch as to
    if device == "mps" and to.backends.mps.is_available():
        return "mps"
    if device.startswith("cuda") and to.cuda.is_available():
        return device
    return "cpu"


def load_checkpoint(model, checkpoint: str):
    import torch as to
    model.load_state_dict(to.load(checkpoint, weights_only=True, map_location="cpu"))
    print("CHECKPOINT LOADED: " + checkpoint)


def thresholds_path(onnx_file: str) -> str:
    return os.path.splitext(onnx_file)[0] + "_thresholds.json"


def save_thresholds(probabilities: np.ndarray, labels: np.ndarray, onnx_file: str):
    thresholds = calibrate(probabilities, labels)
    with open(thresholds_path(onnx_file), "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)
    print("Thresholds saved in " + thresholds_path(onnx_file))


def exported_model(exporting: exportic, onnx_file: str = ""):
    suffix = "_int8.onnx" if exporting.quantize else ".onnx"
    onnx_file = onnx_file or os.path.join(exporting.outputonnx, exporting.name + suffix)
    with open(thresholds_path(onnx_file), "r", encoding="utf-8") as f:
        return onnx_file, json.load(f)


@click.group()
def main():
    """CLI interface for the illicit content detector: safe, terrorism, drugs and weapons"""


@click.command()
@click.option("--terms", help="JSON with lists of search terms, one per group", required=True)
@click.option("--out", "out_folder", help="Folder where a subfolder per group is created", default=os.path.join(DATA_DIR, "wiki"))
@click.option("--lang", help="Wiki language", default="en")
@click.option("--api_url", help="MediaWiki API of another wiki, e.g. https://es.wikinews.org/w/api.php", default="")
@click.option("--nresults", help="Articles saved per search term", default=5)
def buildWiki(terms: str, out_folder: str, lang: str, api_url: str, nresults: int):
    """Scraps wikipedia (or wikinews) articles for the safe class"""
    groups = loadJSON(terms)
    for group, group_terms in groups.items():
        print("*" * 20)
        print("Scraping group: " + group)
        print("*" * 20)
        scrap_wiki(group_terms, os.path.join(out_folder, group), lang, api_url, nresults)


@click.command()
@click.option("--out", "folder", help="Folder for the shards", default=os.path.join(DATA_DIR, "reddit"))
@click.option("--shards", help="Number of shards, ~300 MB each", default=REDDIT_SHARDS)
def downloadReddit(folder: str, shards: int):
    """Downloads the Reddit TL;DR shards (~3 GB) used for safe and drugs texts"""
    download_reddit(folder, shards)


@click.command()
@click.option("--tweets", help="Tweets csv", default=os.path.join(DATA_DIR, "Tweets.csv"))
@click.option("--out", "output_csv", help="Csv to annotate", default=os.path.join(DATA_DIR, "annotation", "tweets.csv"))
@click.option("--n", help="Number of tweets", default=3000)
@click.option("--min_words", help="Same value as in buildDataset", default=5)
@click.option("--seed", help="Random seed", default=0)
def exportAnnotation(tweets: str, output_csv: str, n: int, min_words: int, seed: int):
    """Writes a sample of tweets to annotate as glorification, other or unclear"""
    export_for_annotation(tweets, output_csv, n, min_words, seed)


@click.command(name="agreement")
@click.argument("csv_a")
@click.argument("csv_b")
def annotationAgreement(csv_a: str, csv_b: str):
    """Cohen's kappa between two annotations of the same tweets or fragments"""
    agreement(csv_a, csv_b)


@click.command()
@click.option("--files", "files_dir", help="Folder with the real files, a subfolder per origin", default=FILES_DIR)
@click.option("--out", "output_csv", help="Csv to annotate", default=os.path.join(DATA_DIR, "annotation", "fragments.csv"))
@click.option("--words", help="Maximum words per fragment, about what the model reads at once", default=80)
@click.option("--per_file", help="Maximum fragments per file", default=20)
@click.option("--min_words", help="Shorter fragments are dropped", default=5)
@click.option("--seed", help="Random seed", default=0)
def exportFragments(files_dir: str, output_csv: str, words: int, per_file: int, min_words: int, seed: int):
    """Splits real files into fragments to annotate as safe, terrorism, drugs, weapons or unclear"""
    export_fragments(files_dir, output_csv, words, per_file, min_words, seed)


@click.command()
@click.option("--annotations", help="Csv written by exportfragments, annotated", default=os.path.join(DATA_DIR, "annotation", "fragments.csv"))
@click.option("--out", "output_csv", help="Test csv", default=os.path.join(DATA_DIR, "test_real.csv"))
def buildTestSet(annotations: str, output_csv: str):
    """Builds the test of real files from the annotated fragments, for cli limits --test"""
    build_test_set(annotations, output_csv)


@click.command()
@click.option("--agora", help="Agora csv (drugs and weapons)", default=os.path.join(DATA_DIR, "Agora.csv"))
@click.option("--tweets", help="Tweets csv (terrorism)", default=os.path.join(DATA_DIR, "Tweets.csv"))
@click.option("--annotations", help="Annotated tweets, without them every tweet is terrorism", default="")
@click.option("--wiki", help="Folder written by buildwiki", default=os.path.join(DATA_DIR, "wiki"))
@click.option("--wikinews", help="Folder written by buildwiki from Wikinews", default=os.path.join(DATA_DIR, "wikinews"))
@click.option("--goemotions", help="GoEmotions parquet, downloaded if missing", default=os.path.join(DATA_DIR, "goemotions.parquet"))
@click.option("--reddit", help="Folder with the Reddit TL;DR shards (cli downloadreddit)", default=os.path.join(DATA_DIR, "reddit"))
@click.option("--wiki_es", help="Like --wiki, from the Spanish Wikipedia", default=os.path.join(DATA_DIR, "wiki_es"))
@click.option("--wikinews_es", help="Like --wikinews, from the Spanish Wikinews", default=os.path.join(DATA_DIR, "wikinews_es"))
@click.option("--out", "output_dir", help="Folder for train, val and test csvs", default=DATA_DIR)
@click.option("--per_class", help="Texts per class, 0 for the number of terrorism texts", default=0)
@click.option("--es_frac", help="Fraction of each split translated to Spanish", default=0.5)
@click.option("--min_words", help="Texts with fewer words are dropped", default=5)
@click.option("--seed", help="Random seed", default=0)
@click.option("--synthetic", help="Synthetic texts (cli buildsynthetic), added only to train", default="")
def buildDataset(agora: str, tweets: str, annotations: str, wiki: str, wikinews: str, goemotions: str, reddit: str,
                 wiki_es: str, wikinews_es: str, output_dir: str, per_class: int, es_frac: float, min_words: int, seed: int,
                 synthetic: str):
    """Cleans, deduplicates, balances, splits and translates the dataset"""
    build_dataset(agora, tweets, annotations, wiki, wikinews, goemotions, reddit, wiki_es, wikinews_es,
                  output_dir, per_class, es_frac, min_words, seed, synthetic_csv=synthetic)


@click.command()
@click.option("--config", "config_path", help="Templates and slang", default=os.path.join(CONFIG_DIR, "synthetic_slang_es.json"))
@click.option("--out", "output_csv", help="Csv of the texts", default=os.path.join(DATA_DIR, "synthetic_slang_es.csv"))
@click.option("--n", help="Texts per class and language (drugs, weapons)", default=1000)
@click.option("--safe_ratio", help="Hard negatives per text of another class", default=2)
@click.option("--seed", help="Random seed", default=0)
def buildSynthetic(config_path: str, output_csv: str, n: int, safe_ratio: int, seed: int):
    """Writes synthetic sale texts with slang and hard negatives, in the languages of the config, for train only"""
    from .synthetic import build_synthetic
    build_synthetic(config_path, output_csv, n, safe_ratio, seed)


@click.command()
@click.option("--data", "data_dir", help="Folder with train and val csvs", default=DATA_DIR)
@click.option("--probes", help="Fixed battery of sentences", default=PROBES_PATH)
def baseline(data_dir: str, probes: str):
    """TF-IDF + logistic regression to detect shortcuts in the dataset"""
    run_baseline(data_dir, probes)


@click.command()
@click.option("--config", help="Config json, see src/config/config_finetune_v3.json", required=True)
def fineTune(config: str):
    """Fine-tunes a pretrained model whole, encoder and classification head, on the texts of the
    languages of the config"""
    from .finetune import load_finetuned, train_finetuned
    cf = finetuneconfig(**loadJSON(config))
    tokenizer, model = load_finetuned(cf)
    device = get_device(cf.device)
    print("*" * 20)
    print(f"Model: {cf.model} | parameters: {sum(p.numel() for p in model.parameters()):,} | device: {device}")
    print("*" * 20)
    if len(cf.training.checkpoint) > 0:
        load_checkpoint(model, cf.training.checkpoint)
    train_finetuned(model, tokenizer, cf, device)


@click.command()
@click.option("--config", help="Config json", required=True)
def testFinetuned(config: str):
    """Scores of the fine-tuned checkpoint on a split, per language"""
    from .finetune import load_finetuned, test_finetuned
    cf = finetuneconfig(**loadJSON(config))
    tokenizer, model = load_finetuned(cf)
    load_checkpoint(model, cf.testing.checkpoint)
    test_finetuned(model, tokenizer, cf, get_device(cf.device))


@click.command()
@click.option("--config", help="Config json", required=True)
def exportFinetuned(config: str):
    """Exports the fine-tuned checkpoint to ONNX and its tokenizer for the demo, quantizes the model
    and calibrates the thresholds of the demo on val.csv, in the languages of the config. Besides the
    logits, the model gives what happens inside it, which the demo shows"""
    from .onnxexport import quantize_encoder_onnx, check_encoder_onnx, encoder_onnx_probabilities
    from .finetune import load_finetuned, read_texts, export_finetuned_onnx, prepare_texts
    cf = finetuneconfig(**loadJSON(config))
    tokenizer, model = load_finetuned(cf)
    load_checkpoint(model, cf.exporting.checkpoint)
    val = read_texts(cf, "val")
    texts = prepare_texts(val["text"], cf.normalize)
    output_file = os.path.join(cf.exporting.outputonnx, cf.exporting.name + ".onnx")
    export_finetuned_onnx(model, tokenizer, output_file, cf.exporting.opset)
    check_encoder_onnx(model, tokenizer, output_file, texts[:100], "", cf.length)
    if cf.exporting.quantize:
        output_file = quantize_encoder_onnx(output_file)
        check_encoder_onnx(model, tokenizer, output_file, texts[:100], "", cf.length)
    probabilities = encoder_onnx_probabilities(output_file, tokenizer, texts, "", cf.length)
    save_thresholds(probabilities, val["label"].to_numpy(), output_file)
    tokenizer.backend_tokenizer.save(cf.tokenizer_json)
    print("Tokenizer of the demo saved in " + cf.tokenizer_json)


@click.command(name="limits")
@click.option("--config", help="Config json of the fine-tuned model", required=True)
@click.option("--onnx", "onnx_file", help="ONNX model, by default the quantized export of the config", default="")
@click.option("--test", "test_csv", help="Labeled csv, by default test.csv of the config", default="")
@click.option("--n", help="Texts timed one at a time", default=200)
def checkLimits(config: str, onnx_file: str, test_csv: str, n: int):
    """Checks the ONNX model against the limits of a model for the browser: size, accuracy and time
    per text, the time on this CPU"""
    from transformers import PreTrainedTokenizerFast
    from .finetune import prepare_texts
    from .limits import cpu_latency, limits_report
    from .onnxexport import encode, encoder_onnx_probabilities
    cf = finetuneconfig(**loadJSON(config))
    test = read_split(test_csv or os.path.join(cf.data_dir, "test.csv"))
    test = test[test["lang"].isin(cf.langs)].reset_index(drop=True)
    timed = test["text"].sample(min(n, len(test)), random_state=0).tolist()
    onnx_file, thresholds = exported_model(cf.exporting, onnx_file)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=cf.tokenizer_json, pad_token="[PAD]")
    texts = prepare_texts(test["text"], cf.normalize)
    probabilities = encoder_onnx_probabilities(onnx_file, tokenizer, texts, "", cf.length)
    encoded = [encode(tokenizer, prepare_texts([t], cf.normalize), "", cf.length, "np") for t in timed]
    feeds = [{name: e[name].astype(np.int64) for name in ("input_ids", "attention_mask")} for e in encoded]
    limits_report(onnx_file, test, decide(probabilities, thresholds), cpu_latency(onnx_file, feeds))


main.add_command(buildWiki)
main.add_command(downloadReddit)
main.add_command(exportAnnotation)
main.add_command(annotationAgreement)
main.add_command(exportFragments)
main.add_command(buildTestSet)
main.add_command(buildDataset)
main.add_command(buildSynthetic)
main.add_command(baseline)
main.add_command(fineTune)
main.add_command(testFinetuned)
main.add_command(exportFinetuned)
main.add_command(checkLimits)

if __name__ == "__main__":
    main()
