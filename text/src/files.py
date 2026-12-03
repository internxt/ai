import os
import re
import html
import shutil
import zipfile
import subprocess
from .dataset import SENTENCE_RE

TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".tsv", ".json", ".log", ".srt", ".vtt"}
CHAT_PREFIX_RE = re.compile(
    r"^\s*\[?\d{1,2}/\d{1,2}/\d{2,4},? \d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]\.?\s?m\.?)?\]?\s*-?\s*[^:]{1,40}:\s",
    re.IGNORECASE,
)
STOPWORDS = {
    "en": {"the", "and", "of", "to", "is", "in", "that", "it", "for", "you", "with", "on", "are", "this", "was", "have"},
    "es": {"el", "la", "de", "que", "y", "en", "los", "las", "del", "se", "por", "un", "una", "para", "con", "es"},
}


def read_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in TEXT_EXTENSIONS:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    if ext in (".html", ".htm"):
        from bs4 import BeautifulSoup
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text("\n")
    if ext == ".docx":
        with zipfile.ZipFile(path) as docx:
            xml = docx.read("word/document.xml").decode("utf-8", errors="replace")
        xml = re.sub(r"</w:p>|<w:br/>", "\n", xml).replace("<w:tab/>", " ")
        return html.unescape(re.sub(r"<[^>]+>", "", xml))
    if ext == ".pdf" and shutil.which("pdftotext"):
        text = subprocess.run(["pdftotext", "-enc", "UTF-8", path, "-"], capture_output=True, text=True).stdout
        return re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return ""


def split_fragments(text: str, words: int) -> list:
    sentences = [s for line in text.split("\n") for s in SENTENCE_RE.split(CHAT_PREFIX_RE.sub("", line))]
    fragments = []
    current = []
    for sentence in sentences:
        tokens = sentence.split()
        if current and len(current) + len(tokens) > words:
            fragments.append(" ".join(current))
            current = []
        while len(tokens) > words:
            fragments.append(" ".join(tokens[:words]))
            tokens = tokens[words:]
        current += tokens
    if current:
        fragments.append(" ".join(current))
    return fragments


def guess_lang(text: str) -> str:
    words = re.findall(r"\w+", text.lower())
    counts = {lang: sum(w in stop for w in words) for lang, stop in STOPWORDS.items()}
    if counts["en"] == counts["es"]:
        return ""
    return max(counts, key=counts.get)
