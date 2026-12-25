"""Remove repeated and nearly repeated questions from the training data."""

import math
import re
from collections import defaultdict
from dataclasses import dataclass

from modelhandoff.data import Example


def normalize(text: str) -> str:
    """Lowercase, drop punctuation and collapse spaces."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def chunks(text: str) -> frozenset[str]:
    """Every run of 3, 4 and 5 characters in the normalized text."""
    padded = f" {normalize(text)} "
    return frozenset(padded[i : i + n] for n in (3, 4, 5) for i in range(len(padded) - n + 1))


def overlap(a: frozenset[str], b: frozenset[str]) -> float:
    """Jaccard overlap: shared chunks divided by all chunks. 1 means the same set."""
    return len(a & b) / len(a | b) if a or b else 1.0


class Index:
    """Finds whether a close match has already been added, without comparing every pair.

    To reach the threshold, two items must share at least `threshold` of the new item's
    chunks. So a match always shares one of any `len - needed + 1` of them. Looking up
    only that many, rarest first, is fast and misses nothing.
    """

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.items: list[frozenset[str]] = []
        self.by_chunk: dict[str, list[int]] = defaultdict(list)

    def add(self, item: frozenset[str]) -> None:
        for chunk in item:
            self.by_chunk[chunk].append(len(self.items))
        self.items.append(item)

    def has_match(self, item: frozenset[str]) -> bool:
        # The small allowance keeps float rounding from ever skipping a match.
        needed = math.ceil(self.threshold * len(item) - 1e-9)
        rarest = sorted(item, key=lambda chunk: len(self.by_chunk.get(chunk, ())))
        candidates: set[int] = set()
        for chunk in rarest[: len(item) - needed + 1]:
            candidates.update(self.by_chunk.get(chunk, ()))
        return any(overlap(item, self.items[i]) >= self.threshold for i in candidates)


@dataclass(frozen=True)
class CleanResult:
    kept: list[Example]
    conflicting_labels: int
    matched_test: int
    matched_train: int


def clean(train: list[Example], test_texts: list[str], threshold: float) -> CleanResult:
    """Drop label conflicts, then look-alikes of test questions, then repeats within training."""
    labels: dict[str, set[str]] = defaultdict(set)
    for example in train:
        labels[normalize(example.text)].add(example.label)
    consistent = [e for e in train if len(labels[normalize(e.text)]) == 1]

    test_index = Index(threshold)
    for text in test_texts:
        test_index.add(chunks(text))
    unseen = [e for e in consistent if not test_index.has_match(chunks(e.text))]

    train_index = Index(threshold)
    kept: list[Example] = []
    for example in unseen:
        item = chunks(example.text)
        if not train_index.has_match(item):
            train_index.add(item)
            kept.append(example)

    return CleanResult(
        kept=kept,
        conflicting_labels=len(train) - len(consistent),
        matched_test=len(consistent) - len(unseen),
        matched_train=len(unseen) - len(kept),
    )
