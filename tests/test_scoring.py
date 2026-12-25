import numpy as np
import pytest

from modelhandoff.scoring import (
    accuracy, bootstrap_range, choose_blend, choose_reference_size, decide, mark, weakest_intents,
)


def right(*counts, n=100):
    """One row per seed, with the first `count` answers right."""
    return np.array([[i < count for i in range(n)] for count in counts])


def verdict(random_arm, blend, reference=1400, groups=None, labels=None):
    labels = labels or ["x"] * 100
    return decide(random_arm, blend, reference, labels, groups or {"all": ["x"]}, 3)


def test_mark_and_accuracy():
    correct = mark([["a", "b", "a"], ["a", "a", "a"]], ["a", "b", "b"])
    assert correct.tolist() == [[True, True, False], [True, False, False]]
    assert accuracy(correct) == 0.5
    with pytest.raises(ValueError):
        mark([["a"]], ["a", "b"])


def test_reference_size_tie_goes_to_smaller():
    assert choose_reference_size({480: right(70), 1400: right(80), 980: right(80)}) == 980


def test_blend_choice_ignores_largest_size():
    blends = {0.25: {980: right(80), 1400: right(81)}, 0.75: {980: right(79), 1400: right(99)}}
    assert choose_blend(blends) == 0.25


def test_blend_choice_ties():
    same = {980: right(80), 1400: right(80)}
    assert choose_blend({0.25: same, 0.5: same, 0.75: same}) == 0.5
    assert choose_blend({0.75: same, 0.25: same}) == 0.25


def test_weakest_intents():
    rates = [{"a": 0.1, "b": 0.5, "c": 0.3}, {"a": 0.3, "b": 0.1, "c": 0.1}]
    assert weakest_intents(rates, 2) == ["b", "a"]


def test_pass_at_exactly_30_percent():
    v = verdict({1400: right(80, 81, 82)}, {980: right(80, 81, 82), 1400: right(90, 90, 90)})
    assert (v.result, v.matched_size) == ("pass", 980)
    assert v.saving == pytest.approx(0.3)


def test_smallest_matching_size_is_used():
    v = verdict({1400: right(80)}, {480: right(79), 686: right(80), 980: right(85)})
    assert v.matched_size == 686
    assert v.saving == pytest.approx(0.51)


def test_inconclusive_when_one_seed_falls_short():
    v = verdict({1400: right(80, 80, 80)}, {980: right(85, 85, 79)})
    assert v.result == "inconclusive"
    assert v.seed_differences == pytest.approx([0.05, 0.05, -0.01])


def test_fail_when_saving_is_too_small():
    v = verdict({1400: right(80)}, {980: right(79), 1400: right(85)})
    assert (v.result, v.saving) == ("fail", 0)


def test_fail_when_target_is_not_reached():
    v = verdict({1400: right(80)}, {980: right(70), 1400: right(79)})
    assert (v.result, v.matched_size, v.saving) == ("fail", None, None)


@pytest.mark.parametrize("dropped, result", [(3, "pass"), (4, "fail")])
def test_group_may_drop_three_points_but_not_more(dropped, result):
    """200 questions: the first 100 are `risky`. Random gets 80 + 80 right."""
    labels = ["risky"] * 100 + ["other"] * 100
    random_arm = np.hstack([right(80), right(80)])
    blend = np.hstack([right(80 - dropped), right(90)])
    groups = {"risky": ["risky"], "ordinary": ["other"]}
    v = verdict({1400: random_arm}, {980: blend}, groups=groups, labels=labels)
    assert v.result == result
    assert v.group_differences["risky"] == pytest.approx(-dropped / 100)
    assert v.groups_worse == (["risky"] if result == "fail" else [])


def test_bootstrap_range():
    assert bootstrap_range(np.ones(50), rounds=100) == (1.0, 1.0)
    low, high = bootstrap_range(np.array([1, -1] * 200), rounds=2000)
    assert -0.12 < low < -0.07 and 0.07 < high < 0.12
