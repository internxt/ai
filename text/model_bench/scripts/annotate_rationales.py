import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bench.config import DATA, load_config
from bench.data import prepare_splits
from bench.words import split_words


def parse(answer, n):
    chosen = set()
    for part in re.split(r"[\s,]+", answer.strip()):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            return None
        first, last = int(m[1]), int(m[2] or m[1])
        if not 1 <= first <= last <= n:
            return None
        chosen |= set(range(first - 1, last))
    return sorted(chosen)


def main():
    parser = argparse.ArgumentParser(
        description="Marca a mano qué palabras justifican la etiqueta de los mensajes positivos del test.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--annotator", required=True, help="alias corto, forma parte del nombre del fichero")
    parser.add_argument("--n", type=int, default=150)
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+", args.annotator):
        sys.exit("El alias solo puede llevar letras, números, guiones y guiones bajos.")
    cfg = load_config(args.config)
    spec = cfg["datasets"][cfg["dataset"]]
    test = prepare_splits(cfg["dataset"], spec)[0]["test"]
    sample = test[test.label == 1].sample(frac=1, random_state=cfg["explain"]["sample_seed"]).head(args.n)
    path = DATA / "annotations" / f"{cfg['dataset']}__{args.annotator}.jsonl"
    done = {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    pending = sample[~sample.id.isin(done)]
    print(f"{len(sample) - len(pending)} de {len(sample)} hechos. Clase: {spec['class_names'][1]}. "
          "Palabras (3 5-7), n = ninguna, s = saltar, q = salir.\n")
    for i, row in enumerate(pending.itertuples(), len(sample) - len(pending) + 1):
        words = [w.text for w in split_words(row.text)]
        print(f"[{i}/{len(sample)}] {row.text}\n   " + "  ".join(f"{k}:{w}" for k, w in enumerate(words, 1)))
        while True:
            answer = input("> ").strip().lower()
            if answer == "q":
                return
            if answer == "s":
                break
            chosen = [] if answer == "n" else parse(answer, len(words))
            if chosen is None:
                print("No lo entiendo. Ejemplo: 3 5-7")
                continue
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": row.id, "palabras": words, "rationale": chosen}, ensure_ascii=False) + "\n")
            break


if __name__ == "__main__":
    main()
