from emotion_retrieval.data import EMOTIONS, TAXONOMIES, Split, parse_tsv, remove_leakage


def test_every_taxonomy_covers_every_emotion():
    assert len(EMOTIONS) == 28
    for mapping in TAXONOMIES.values():
        assert set(mapping) == set(EMOTIONS)


def test_multi_label_rows_are_dropped():
    split = parse_tsv("thanks\t15\tid1\nmixed feelings\t2,15\tid2\nhello\t27\tid3\n")
    assert split.texts == ["thanks", "hello"]
    assert split.labels == ["gratitude", "neutral"]


def test_leakage_is_found_despite_case_and_punctuation():
    index = Split(["Thank you!!", "unique text"], ["gratitude", "neutral"])
    clean, removed = remove_leakage(index, [Split(["thank you"], ["gratitude"])])
    assert removed == 1
    assert clean.texts == ["unique text"]
