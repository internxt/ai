import zipfile
import pandas as pd
import pytest
from src.constants import LABELS
from src.files import read_file, split_fragments, guess_lang
from src.annotation import export_fragments, build_test_set


def test_split_fragments_starts_at_sentences_and_cuts_long_ones():
    text = "One two three. Four five six seven.\n" + " ".join(f"w{i}" for i in range(9))
    assert split_fragments(text, 4) == ["One two three.", "Four five six seven.", "w0 w1 w2 w3", "w4 w5 w6 w7", "w8"]
    assert split_fragments(text, 100) == [" ".join(text.split())]


def test_split_fragments_drops_the_date_and_sender_of_chat_exports():
    chat = "12/03/24, 21:15 - Juan Pérez: tengo de la buena\n[3/12/24, 9:15:03 PM] John: how much?"
    assert split_fragments(chat, 80) == ["tengo de la buena how much?"]


def test_read_file_reads_docx_and_html(tmp_path):
    docx = tmp_path / "a.docx"
    with zipfile.ZipFile(docx, "w") as z:
        z.writestr("word/document.xml", "<w:document><w:body><w:p><w:r><w:t>Hola &amp; </w:t></w:r><w:r>"
                   "<w:t>adiós</w:t></w:r></w:p><w:p><w:r><w:t>Línea</w:t><w:tab/><w:t>dos</w:t></w:r></w:p></w:body></w:document>")
    assert read_file(str(docx)).split("\n")[:2] == ["Hola & adiós", "Línea dos"]
    page = tmp_path / "a.html"
    page.write_text("<html><script>var x = 1;</script><body><p>Vendo</p><p>barato</p></body></html>", encoding="utf-8")
    assert read_file(str(page)).split() == ["Vendo", "barato"]
    assert read_file(str(tmp_path / "image.png")) == ""


def test_guess_lang():
    assert guess_lang("the price of the car is in the ad") == "en"
    assert guess_lang("el precio de la moto está en el anuncio") == "es"
    assert guess_lang("100 g 50 eur") == ""


def test_fragments_to_test_set(tmp_path):
    files = tmp_path / "files"
    (files / "chats").mkdir(parents=True)
    (files / "chats" / "chat.txt").write_text(
        "\n".join(f"12/03/24, 21:{i:02d} - Ana: mensaje número {i} de la conversación" for i in range(40)), encoding="utf-8")
    (files / "note.md").write_text("The meeting is on Monday at ten in the office of the company.", encoding="utf-8")
    (files / ".DS_Store").write_text("x")
    fragments = tmp_path / "fragments.csv"
    export_fragments(str(files), str(fragments), words=20, per_file=3)
    df = pd.read_csv(fragments, keep_default_na=False)
    assert df["file"].value_counts().to_dict() == {"chats/chat.txt": 3, "note.md": 1}
    assert set(df["lang"]) == {"es", "en"}
    with pytest.raises(FileExistsError):
        export_fragments(str(files), str(fragments))
    chat = df["file"] == "chats/chat.txt"
    df.loc[~chat, "label"] = "safe"
    df.loc[chat, "label"] = ["drugs", "Unclear", ""]
    df.to_csv(fragments, index=False)
    test = build_test_set(str(fragments), str(tmp_path / "test.csv"))
    assert sorted(zip(test["source"], test["label"])) == [("chats", LABELS.index("drugs")), ("files", LABELS.index("safe"))]
    df.loc[0, "label"] = "cocaine"
    df.to_csv(fragments, index=False)
    with pytest.raises(ValueError, match="cocaine"):
        build_test_set(str(fragments), str(tmp_path / "test.csv"))
    df.loc[0, "label"] = "drugs"
    df.loc[0, "lang"] = ""
    df.to_csv(fragments, index=False)
    with pytest.raises(ValueError, match="fill lang"):
        build_test_set(str(fragments), str(tmp_path / "test.csv"))
