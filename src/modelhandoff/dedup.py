"""Remove repeated and nearly repeated questions from the training data."""

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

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


def close_matches(
    queries: list[frozenset[str]], items: list[frozenset[str]], threshold: float
) -> list[np.ndarray]:
    """For each query, the positions of every item whose overlap reaches the threshold.

    A lookup from chunk to items gives the shared-chunk counts directly, so there is
    no need to compare every pair of sets.
    """
    positions: dict[str, list[int]] = defaultdict(list)
    for i, item in enumerate(items):
        for chunk in item:
            positions[chunk].append(i)
    lookup = {chunk: np.array(found) for chunk, found in positions.items()}
    sizes = np.array([len(item) for item in items])

    matches = []
    for query in queries:
        found = [lookup[chunk] for chunk in query if chunk in lookup]
        if not found:
            matches.append(np.array([], dtype=int))
            continue
        shared = np.bincount(np.concatenate(found), minlength=len(items))
        matches.append(np.flatnonzero(shared / (len(query) + sizes - shared) >= threshold))
    return matches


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

    test_matches = close_matches(
        [chunks(e.text) for e in consistent], [chunks(t) for t in test_texts], threshold
    )
    unseen = [e for e, found in zip(consistent, test_matches) if len(found) == 0]

    # Keep a question unless it matches an earlier one that was itself kept.
    unseen_chunks = [chunks(e.text) for e in unseen]
    is_kept = np.zeros(len(unseen), dtype=bool)
    for i, found in enumerate(close_matches(unseen_chunks, unseen_chunks, threshold)):
        is_kept[i] = not is_kept[found[found < i]].any()
    kept = [e for e, keep in zip(unseen, is_kept) if keep]

    return CleanResult(
        kept=kept,
        conflicting_labels=len(train) - len(consistent),
        matched_test=len(consistent) - len(unseen),
        matched_train=len(unseen) - len(kept),
    )
