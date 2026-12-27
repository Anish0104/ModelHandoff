from modelhandoff.data import Example, sha256
from modelhandoff.dedup import chunks, clean, close_matches, normalize, overlap


def examples(*rows):
    return [Example(f"t{i}", text, label) for i, (text, label) in enumerate(rows)]


def test_normalize():
    assert normalize("  My CARD, isn't\nworking?! ") == "my card isn t working"


def test_overlap_by_hand():
    assert overlap(frozenset("abc"), frozenset("bcd")) == 0.5
    assert overlap(chunks("Top up?"), chunks("top up")) == 1.0


def test_close_matches_agrees_with_direct_comparison(train):
    items = [chunks(e.text) for e in train[:400]]
    found = close_matches(items, items, 0.5)
    for i, item in enumerate(items):
        assert found[i].tolist() == [j for j, o in enumerate(items) if overlap(item, o) >= 0.5]


def test_planted_copies_are_removed():
    train = examples(
        ("My card payment still pending", "pending"),  # close to a test question
        ("Where is my new passport?", "travel"),
        ("where is my new passport", "travel"),  # repeats the row above
        ("How do I close the account today", "close"),
    )
    result = clean(train, ["My card payment is still pending."], 0.7)
    assert [e.id for e in result.kept] == ["t1", "t3"]
    assert (result.matched_test, result.matched_train, result.conflicting_labels) == (1, 1, 0)


def test_same_text_with_two_labels_is_dropped():
    train = examples(("Refund please", "refund"), ("refund, please!", "cancel"), ("Hello there", "hi"))
    result = clean(train, [], 0.7)
    assert [e.id for e in result.kept] == ["t2"]
    assert result.conflicting_labels == 2


def test_real_counts(cleaned):
    assert cleaned.conflicting_labels == 2
    assert cleaned.matched_test == 653
    assert cleaned.matched_train == 534
    assert len(cleaned.kept) == 8_814


def test_no_close_match_to_the_test_set_remains(cleaned, test_texts):
    """Slow, direct check that doesn't use the lookup the cleaning step relies on."""
    test_chunks = [chunks(t) for t in test_texts]
    for example in cleaned.kept[::20]:
        item = chunks(example.text)
        assert all(overlap(item, other) < 0.7 for other in test_chunks)


def test_test_file_is_unchanged(cleaned, config, raw_folder):
    assert sha256((raw_folder / "test.csv").read_bytes()) == config["data"]["test_sha256"]
