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
    """Differences are blend minus random, as a share of questions (0.01 is one point)."""

    result: str  # "pass", "inconclusive" or "fail"
    reasons: list[str]
    reference_size: int
    target: float
    matched_size: int | None  # n*, the smallest size where the blend reaches the target
    saving: float | None
    random_matched_size: int  # the same rule applied to the random arm itself
    random_saving: float
    random_dips_above: list[int]
    dips_above: list[int] = field(default_factory=list)  # larger sizes where the blend misses the target
    seed_differences: list[float] = field(default_factory=list)  # against random at the reference size
    difference_range: tuple[float, float] | None = None
    same_size_differences: list[float] = field(default_factory=list)  # against random at n*
    same_size_range: tuple[float, float] | None = None
    group_differences: dict[str, float] = field(default_factory=dict)
    groups_worse: list[str] = field(default_factory=list)


def reach(arm: Mapping[int, Correct], target_count: int) -> tuple[int | None, list[int]]:
    """The smallest size that reaches the target, and any larger sizes that miss it."""
    reached = [size for size in sorted(arm) if arm[size].sum() >= target_count]
    if not reached:
        return None, []
    return reached[0], [s for s in sorted(arm) if s > reached[0] and s not in reached]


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
    target_count = int(reference.sum())
    random_size, random_dips = reach(random_arm, target_count)
    base = {
        "reference_size": reference_size,
        "target": accuracy(reference),
        "random_matched_size": random_size,
        "random_saving": 1 - random_size / reference_size,
        "random_dips_above": random_dips,
    }
    size, dips = reach(blend, target_count)
    if size is None:
        return Verdict(result="fail", reasons=["The blend never reached random's best score"],
                       matched_size=None, saving=None, **base)

    matched = blend[size].astype(int)
    difference = matched - reference.astype(int)
    same_size = matched - random_arm[size].astype(int)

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

    failed = []
    if size * 10 > reference_size * 7:
        failed.append("The saving is under 30%")
    if worse:
        failed.append("At least one important group got worse")
    doubts = []
    if (difference.sum(axis=1) < 0).any():
        doubts.append("At least one seed fell short of random at its best size")
    if same_size.sum() <= 0:
        doubts.append("The blend's mean did not beat random at the same size")
    if (same_size.sum(axis=1) <= 0).any():
        doubts.append("The blend did not beat random at the same size in every seed")
    if dips:
        doubts.append(f"The blend missed the target again at larger sizes: {dips}")

    if failed:
        result, reasons = "fail", failed + doubts
    elif doubts:
        result, reasons = "inconclusive", doubts
    else:
        result, reasons = "pass", ["Every condition was met"]
    return Verdict(
        result=result,
        reasons=reasons,
        matched_size=size,
        saving=1 - size / reference_size,
        dips_above=dips,
        seed_differences=[float(row.mean()) for row in difference],
        difference_range=bootstrap_range(difference.mean(axis=0)),
        same_size_differences=[float(row.mean()) for row in same_size],
        same_size_range=bootstrap_range(same_size.mean(axis=0)),
        group_differences=group_differences,
        groups_worse=worse,
        **base,
    )
