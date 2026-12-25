"""Divide the cleaned training data into tuning, pool 1 and pool 2."""

import random
from collections import defaultdict
from dataclasses import dataclass

from modelhandoff.data import Example


@dataclass(frozen=True)
class Splits:
    tuning: list[Example]
    pool1: list[Example]
    pool2: list[Example]


def make_splits(
    examples: list[Example], tuning_per_intent: int, pool1_per_intent: int, seed: int
) -> Splits:
    """Give every intent the same share of tuning and pool 1. The rest goes to pool 2."""
    by_intent: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        by_intent[example.label].append(example)

    rng = random.Random(seed)
    reserved = tuning_per_intent + pool1_per_intent
    tuning: list[Example] = []
    pool1: list[Example] = []
    pool2: list[Example] = []
    for intent in sorted(by_intent):
        items = sorted(by_intent[intent], key=lambda e: e.id)
        if len(items) <= reserved:
            raise ValueError(f"{intent} has {len(items)} examples; it needs more than {reserved}")
        rng.shuffle(items)
        tuning += items[:tuning_per_intent]
        pool1 += items[tuning_per_intent:reserved]
        pool2 += items[reserved:]
    return Splits(tuning, pool1, pool2)
