import re
from dataclasses import dataclass

_WORD = re.compile(r"[#@]?\w+(?:['’\-]\w+)*|[^\w\s]+")


@dataclass(frozen=True)
class Word:
    text: str
    start: int
    end: int

    @property
    def is_lexical(self):
        return any(c.isalnum() for c in self.text)


def split_words(text):
    return [Word(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]


def keep_words(text, words, keep):
    out, last = [], 0
    for i, w in enumerate(words):
        out.append(text[last:w.start])
        if i in keep:
            out.append(w.text)
        last = w.end
    out.append(text[last:])
    return re.sub(r"\s+", " ", "".join(out)).strip()


def remove_words(text, words, removed):
    return keep_words(text, words, set(range(len(words))) - set(removed))


def replace_words(text, words, new):
    out, last = [], 0
    for i, w in enumerate(words):
        out += [text[last:w.start], new.get(i, w.text)]
        last = w.end
    return "".join(out) + text[last:]


def tokens_to_words(scores, offsets, words):
    out = [0.0] * len(words)
    j = 0
    for score, (start, end) in zip(scores, offsets):
        if end <= start:
            continue
        while j < len(words) and words[j].end <= start:
            j += 1
        k = j
        if k + 1 < len(words) and words[k + 1].start < end and \
                min(end, words[k + 1].end) - words[k + 1].start > min(end, words[k].end) - max(start, words[k].start):
            k += 1
        if k < len(words) and words[k].start < end:
            out[k] += float(score)
    return out


def top_words(scores, k):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
