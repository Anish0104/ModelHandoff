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
    v = verdict({980: right(75, 75, 75), 1400: right(80, 81, 82)},
                {980: right(80, 81, 82), 1400: right(90, 90, 90)})
    assert (v.result, v.matched_size) == ("pass", 980)
    assert v.saving == pytest.approx(0.3)
    assert v.same_size_differences == pytest.approx([0.05, 0.06, 0.07])


def test_smallest_matching_size_is_used():
    low = right(70)
    v = verdict({480: low, 686: low, 980: low, 1400: right(80)},
                {480: right(79), 686: right(80), 980: right(85), 1400: right(85)})
    assert (v.result, v.matched_size) == ("pass", 686)
    assert v.saving == pytest.approx(0.51)


def test_inconclusive_when_one_seed_falls_short():
    v = verdict({980: right(70, 70, 70), 1400: right(80, 80, 80)}, {980: right(85, 85, 79)})
    assert v.result == "inconclusive"
    assert v.seed_differences == pytest.approx([0.05, 0.05, -0.01])


def test_inconclusive_when_random_does_as_well_at_the_same_size():
    """The blend reaches the target at 980, but so does random, so reuse earned nothing."""
    v = verdict({980: right(80, 80, 80), 1400: right(80, 80, 80)}, {980: right(80, 80, 80)})
    assert v.result == "inconclusive"
    assert v.reasons == ["The blend's mean did not beat random at the same size",
                         "The blend did not beat random at the same size in every seed"]
    assert (v.random_matched_size, v.random_saving) == (980, pytest.approx(0.3))


def test_inconclusive_when_one_seed_ties_at_the_same_size():
    """Means are 82 against 77.3, but the last seed is 82 against 82."""
    v = verdict({980: right(75, 75, 82), 1400: right(80, 80, 80)}, {980: right(82, 82, 82)})
    assert v.result == "inconclusive"
    assert v.reasons == ["The blend did not beat random at the same size in every seed"]


def test_inconclusive_when_the_blend_dips_at_a_larger_size():
    low = right(70)
    v = verdict({686: low, 980: low, 1400: right(80)},
                {686: right(81), 980: right(79), 1400: right(85)})
    assert (v.result, v.matched_size, v.dips_above) == ("inconclusive", 686, [980])


def test_old_failures_still_fail_when_new_checks_fail_too():
    v = verdict({980: right(79), 1400: right(80)}, {980: right(79), 1400: right(80)})
    assert v.result == "fail"
    assert v.reasons[0] == "The saving is under 30%"
    assert len(v.reasons) == 3


def test_random_arms_own_saving():
    """Random's best tuning size is 1400, but on test it already gets there at 686."""
    arm = {480: right(70), 686: right(80), 980: right(78), 1400: right(80)}
    v = verdict(arm, {480: right(80), 686: right(85), 980: right(85), 1400: right(85)})
    assert (v.random_matched_size, v.random_dips_above) == (686, [980])
    assert v.random_saving == pytest.approx(0.51)


def test_random_arm_with_no_saving_of_its_own():
    v = verdict({980: right(79), 1400: right(80)}, {980: right(81), 1400: right(82)})
    assert (v.result, v.random_matched_size, v.random_saving) == ("pass", 1400, 0)


def test_fail_when_saving_is_too_small():
    v = verdict({980: right(70), 1400: right(80)}, {980: right(79), 1400: right(85)})
    assert (v.result, v.saving) == ("fail", 0)


def test_fail_when_target_is_not_reached():
    v = verdict({980: right(70), 1400: right(80)}, {980: right(70), 1400: right(79)})
    assert (v.result, v.matched_size, v.saving) == ("fail", None, None)


@pytest.mark.parametrize("dropped, result", [(3, "pass"), (4, "fail")])
def test_group_may_drop_three_points_but_not_more(dropped, result):
    """200 questions: the first 100 are `risky`. Random gets 80 + 80 right."""
    labels = ["risky"] * 100 + ["other"] * 100
    random_arm = np.hstack([right(80), right(80)])
    blend = np.hstack([right(80 - dropped), right(90)])
    groups = {"risky": ["risky"], "ordinary": ["other"]}
    weak = np.hstack([right(60), right(60)])
    v = verdict({980: weak, 1400: random_arm}, {980: blend}, groups=groups, labels=labels)
    assert v.result == result
    assert v.group_differences["risky"] == pytest.approx(-dropped / 100)
    assert v.groups_worse == (["risky"] if result == "fail" else [])


def test_bootstrap_range():
    assert bootstrap_range(np.ones(50), rounds=100) == (1.0, 1.0)
    low, high = bootstrap_range(np.array([1, -1] * 200), rounds=2000)
    assert -0.12 < low < -0.07 and 0.07 < high < 0.12
