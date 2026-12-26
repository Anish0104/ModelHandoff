"""Turn two models' answers to the same questions into a verdict. Rules: docs/DECISIONS.md.

There are two scorers. `score_all` uses every true label. `score_disagreements` asks for a
label only where the two answers differ, as a customer would. They count separately, so
comparing them checks the code. Neither reads a file: the caller hands over the labels.
"""

import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass

INVALID = "(invalid)"  # an answer that isn't one of the labels, so it is always wrong

PASS = "pass"
FAIL = "fail"
NOT_ENOUGH = "not enough data"
FULL_PASS = "full pass"
UNPROVEN = "overall pass, group unproven"

Answers = Mapping[str, str]  # question id -> answer


@dataclass(frozen=True)
class Part:
    """The whole exam or one group. Gap and range are new minus old; 0.01 is one point."""

    questions: int
    old_only: int  # questions only the old model got right
    new_only: int
    margin_points: float
    gap: float | None
    low: float
    high: float
    result: str


@dataclass(frozen=True)
class Verdict:
    result: str
    overall: Part
    groups: dict[str, Part]
    unproven: list[str]  # these groups stay on the old model
    failed: list[str]


def gap_range(old_only: int, new_only: int, questions: int) -> tuple[float, float]:
    """95% range for the accuracy gap when both models answer the same questions.

    Only questions that exactly one model got right move the gap. One is added to each of
    those counts (Bonett and Price, 2012), so a few lucky answers can't look certain.
    """
    n = questions + 2
    old, new = (old_only + 1) / n, (new_only + 1) / n
    middle = new - old
    half = 1.96 * math.sqrt((old + new - middle**2) / n)
    return middle - half, middle + half


def judge(old_only: int, new_only: int, questions: int, margin_points: float) -> Part:
    low, high = gap_range(old_only, new_only, questions)
    limit = -margin_points / 100
    result = PASS if low > limit else FAIL if high < limit else NOT_ENOUGH
    gap = (new_only - old_only) / questions if questions else None
    return Part(questions, old_only, new_only, margin_points, gap, low, high, result)


def combine(overall: Part, groups: dict[str, Part]) -> Verdict:
    failed = [name for name, part in {"overall": overall, **groups}.items() if part.result == FAIL]
    unproven = [name for name, part in groups.items() if part.result == NOT_ENOUGH]
    if failed:
        result = FAIL
    elif overall.result == NOT_ENOUGH:
        result = NOT_ENOUGH
    else:
        result = UNPROVEN if unproven else FULL_PASS
    return Verdict(result, overall, groups, unproven, failed)


def check_same_questions(old: Answers, new: Answers) -> None:
    if not old or set(old) != set(new):
        raise ValueError("Both models must answer exactly the same questions")


def in_group(old: Answers, new: Answers, labels: set[str]) -> set[str]:
    """Questions where either model's answer is in the group. No true label is needed."""
    return {i for i in old if old[i] in labels or new[i] in labels}


def score_all(
    old: Answers, new: Answers, truth: Mapping[str, str], groups: Mapping[str, set[str]],
    margin: float, group_margin: float,
) -> Verdict:
    """Mark every answer of both models."""
    check_same_questions(old, new)
    old_right = {i: old[i] == truth[i] for i in old}
    new_right = {i: new[i] == truth[i] for i in new}

    def part(ids: set[str], points: float) -> Part:
        old_only = sum(old_right[i] and not new_right[i] for i in ids)
        new_only = sum(new_right[i] and not old_right[i] for i in ids)
        return judge(old_only, new_only, len(ids), points)

    return combine(part(set(old), margin), {
        name: part(in_group(old, new, labels), group_margin) for name, labels in groups.items()})


def score_disagreements(
    old: Answers, new: Answers, ask: Callable[[str], str], groups: Mapping[str, set[str]],
    margin: float, group_margin: float,
) -> tuple[Verdict, int]:
    """Ask for the true label only where the answers differ. Also returns how many were asked."""
    check_same_questions(old, new)
    winner = {}
    asked = 0
    for i in old:
        if old[i] == new[i]:
            continue  # both right or both wrong, so the gap doesn't move
        asked += 1
        label = ask(i)
        winner[i] = "old" if label == old[i] else "new" if label == new[i] else "neither"

    def part(ids: set[str], points: float) -> Part:
        found = [winner[i] for i in ids if i in winner]
        return judge(found.count("old"), found.count("new"), len(ids), points)

    verdict = combine(part(set(old), margin), {
        name: part(in_group(old, new, labels), group_margin) for name, labels in groups.items()})
    return verdict, asked


def aws_may_start(new_model: Verdict, bad_model: Verdict) -> bool:
    """The exam must catch the bad model, and the new model must pass overall with no failed group."""
    return bad_model.result == FAIL and new_model.result in (FULL_PASS, UNPROVEN)


def missed_by_a_router(old: Answers, new: Answers, labels: set[str]) -> float | None:
    """Of the old model's answers in a group, the share the new model puts outside it.

    A router sees only the new model's answer, so it can't send these back to the old model.
    """
    inside = [i for i in old if old[i] in labels]
    return sum(new[i] not in labels for i in inside) / len(inside) if inside else None


def agreements_to_check(old: Answers, new: Answers, count: int = 50) -> list[str]:
    """A fixed random sample of questions with equal answers, to look for shared mistakes."""
    same = sorted(i for i in old if old[i] == new[i])
    return random.Random("agreements").sample(same, min(count, len(same)))
