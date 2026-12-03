from bench.words import keep_words, remove_words, replace_words, split_words, tokens_to_words, top_words

TEXT = "Hoy @usuario dice: ¡qué película tan mala!, de verdad 😀 url"


def test_words_cover_the_text_and_can_be_edited():
    words = split_words(TEXT)
    assert [TEXT[w.start:w.end] for w in words] == [w.text for w in words]
    assert "".join(w.text for w in words) == TEXT.replace(" ", "")
    everything = set(range(len(words)))
    assert keep_words(TEXT, words, everything) == TEXT
    assert keep_words(TEXT, words, set()) == ""
    i = [w.text for w in words].index("mala")
    assert "mala" not in remove_words(TEXT, words, [i])
    assert keep_words(TEXT, words, {i}) == "mala"
    assert replace_words(TEXT, words, {i: "buena"}) == TEXT.replace("mala", "buena")


def test_subtokens_are_added_to_their_word():
    words = split_words("odio esto")
    assert tokens_to_words([9, 1, 2, 4, 9], [(0, 0), (0, 2), (2, 4), (5, 9), (0, 0)], words) == [3, 4]
    assert tokens_to_words([1, 4], [(0, 4), (4, 9)], words) == [1, 4]
    assert tokens_to_words([1], [(0, 4)], words) == [1, 0]


def test_top_words_breaks_ties_by_position():
    assert top_words([0.1, 0.5, 0.5, 0.9], 3) == [3, 1, 2]
