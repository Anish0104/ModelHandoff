"""Turn right and wrong answers into the choices and the verdict in docs/DECISIONS.md.

Scores are compared as counts of right answers, not as decimals, so rounding can
never decide a tie. `Correct` has one row per seed and one column per question.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

Correct = np.ndarray


def mark(predictions: list[list[str]], labels: list[str]) -> Correct:
    """Right or wrong for each seed's predictions."""
    if any(len(row) != len(labels) for row in predictions):
        raise ValueError("Each seed needs one prediction per question")
    return np.array(predictions, dtype=object) == np.array(labels, dtype=object)


def accuracy(correct: Correct) -> float:
    return float(correct.mean())


def choose_reference_size(random_arm: Mapping[int, Correct]) -> int:
    """The size where random scores best on tuning. Ties go to the smaller size."""
    return min(random_arm, key=lambda size: (-int(random_arm[size].sum()), size))


def choose_blend(blends: Mapping[float, Mapping[int, Correct]]) -> float:
    """The blend that scores best on tuning over every size except the largest.

    Ties go to 50%, then to the smaller share.
    """

    def total(share: float) -> int:
        sizes = sorted(blends[share])
        used = sizes[:-1] or sizes
        return sum(int(blends[share][size].sum()) for size in used)

    return min(blends, key=lambda share: (-total(share), abs(share - 0.5), share))


def weakest_intents(error_rates: list[Mapping[str, float]], count: int) -> list[str]:
    """The intents A gets wrong most often, averaged over seeds. Ties go alphabetically."""
    mean = {i: sum(rates[i] for rates in error_rates) / len(error_rates) for i in error_rates[0]}
    return sorted(sorted(mean), key=lambda intent: -mean[intent])[:count]


def bootstrap_range(difference: np.ndarray, seed: int = 0, rounds: int = 10_000) -> tuple[float, float]:
    """95% range for the mean of per-question differences, from resampling questions."""
    rng = np.random.default_rng(seed)
    n = len(difference)
    means = [difference[rng.integers(0, n, n)].mean() for _ in range(rounds)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


@dataclass(frozen=True)
class Verdict:
    result: str  # "pass", "inconclusive" or "fail"
    reason: str
    reference_size: int
    target: float
    matched_size: int | None
    saving: float | None
    seed_differences: list[float] = field(default_factory=list)
    difference_range: tuple[float, float] | None = None
    group_differences: dict[str, float] = field(default_factory=dict)
    groups_worse: list[str] = field(default_factory=list)


def decide(
    random_arm: Mapping[int, Correct],
    blend: Mapping[int, Correct],
    reference_size: int,
    labels: list[str],
    groups: Mapping[str, list[str]],
    max_group_drop_points: int,
) -> Verdict:
    """Apply the pass, inconclusive or fail rule."""
    reference = random_arm[reference_size]
    target = accuracy(reference)
    reached = [size for size in sorted(blend) if blend[size].sum() >= reference.sum()]
    if not reached:
        return Verdict("fail", "The blend never reached random's best score",
                       reference_size, target, None, None)

    size = reached[0]
    matched = blend[size]
    difference = matched.astype(int) - reference.astype(int)
    seed_differences = [float(row.mean()) for row in difference]

    group_differences: dict[str, float] = {}
    worse: list[str] = []
    for name, intents in groups.items():
        columns = np.isin(labels, intents)
        if not columns.any():
            raise ValueError(f"No questions belong to group {name}")
        in_group = difference[:, columns]
        group_differences[name] = float(in_group.mean())
        if -int(in_group.sum()) * 100 > max_group_drop_points * in_group.size:
            worse.append(name)

    if size * 10 > reference_size * 7:
        result, reason = "fail", "The saving is under 30%"
    elif worse:
        result, reason = "fail", "At least one important group got worse"
    elif (difference.sum(axis=1) < 0).any():
        result, reason = "inconclusive", "At least one seed fell short of random"
    else:
        result, reason = "pass", "At least 30% fewer examples, in every seed, with no group worse"

    return Verdict(
        result=result,
        reason=reason,
        reference_size=reference_size,
        target=target,
        matched_size=size,
        saving=1 - size / reference_size,
        seed_differences=seed_differences,
        difference_range=bootstrap_range(difference.mean(axis=0)),
        group_differences=group_differences,
        groups_worse=worse,
    )
