from collections import Counter

import pytest

from modelhandoff.data import Example
from modelhandoff.splits import make_splits


def test_real_sizes(real_splits):
    assert len(real_splits.tuning) == 770
    assert len(real_splits.pool1) == 770
    assert len(real_splits.pool2) == 7_274


def test_every_split_has_all_intents(real_splits):
    assert set(Counter(e.label for e in real_splits.tuning).values()) == {10}
    assert set(Counter(e.label for e in real_splits.pool1).values()) == {10}
    pool2 = Counter(e.label for e in real_splits.pool2)
    assert len(pool2) == 77
    assert (min(pool2.values()), max(pool2.values())) == (12, 157)


def test_no_example_is_shared(real_splits, cleaned):
    ids = [e.id for part in (real_splits.tuning, real_splits.pool1, real_splits.pool2) for e in part]
    assert len(ids) == len(set(ids)) == len(cleaned.kept)


def test_seed_controls_the_split(cleaned, real_splits, config):
    seed = config["data"]["split_seed"]
    assert make_splits(cleaned.kept, 10, 10, seed) == real_splits
    assert make_splits(list(reversed(cleaned.kept)), 10, 10, seed) == real_splits
    assert make_splits(cleaned.kept, 10, 10, seed + 1) != real_splits


def test_too_few_examples_is_an_error():
    with pytest.raises(ValueError, match="needs more than 20"):
        make_splits([Example(str(i), "x", "rare") for i in range(20)], 10, 10, 0)
