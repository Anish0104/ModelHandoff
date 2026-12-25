from collections import Counter

import pytest

from modelhandoff import data


def test_published_sizes(config, raw_folder, train):
    test = data.load_locked_test(config["data"], raw_folder)
    assert len(train) == 10_003
    assert len(test) == 3_080
    assert len({e.label for e in train}) == 77
    assert set(Counter(e.label for e in test).values()) == {40}
    assert {e.label for e in test} == {e.label for e in train}


def test_ids_are_unique(train):
    assert len({e.id for e in train}) == len(train)


def test_changed_file_is_rejected(tmp_path):
    (tmp_path / "train.csv").write_text("text,category\nhello,greeting\n")
    with pytest.raises(ValueError, match="expected hash"):
        data.fetch("unused", "train", "0" * 64, tmp_path)
