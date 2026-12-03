from src.finetune import read_emojis, EMOJI_MODIFIERS


def test_read_emojis_skips_comments(tmp_path):
    path = tmp_path / "emojis.txt"
    path.write_text("# Drugs\n💊 🍃 # sale ads\n\n🔫 💣\n", encoding="utf-8")
    assert read_emojis(str(path)) == ["💊", "🍃", "🔫", "💣"]


def test_modifiers_leave_the_base_emoji():
    assert EMOJI_MODIFIERS.sub("", "te quiero ❤️ 👍🏽") == "te quiero ❤ 👍"
