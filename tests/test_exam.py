"""The verdict, checked with made-up answers and labels."""

import random

import numpy as np
import pytest

from modelhandoff import exam
from modelhandoff.exam import FAIL, FULL_PASS, INVALID, NOT_ENOUGH, PASS, UNPROVEN


def test_range_worked_by_hand():
    # (49 + 1) / 1000 and (29 + 1) / 1000: middle -0.02, half 1.96 * sqrt((0.08 - 0.0004) / 1000)
    low, high = exam.gap_range(old_only=49, new_only=29, questions=998)
    assert (low, high) == (pytest.approx(-0.0374870, abs=1e-6), pytest.approx(-0.0025130, abs=1e-6))
    assert exam.judge(49, 29, 998, 3).result == NOT_ENOUGH
    assert exam.judge(49, 29, 998, 5).result == PASS
    assert exam.judge(150, 29, 998, 5).result == FAIL
    assert exam.judge(49, 29, 998, 3).gap == pytest.approx(-20 / 998)


def test_no_disagreements_still_needs_enough_questions():
    assert exam.judge(0, 0, 20, 3).result == NOT_ENOUGH
    assert exam.judge(0, 0, 1000, 3).result == PASS
    assert exam.judge(0, 0, 0, 5).result == NOT_ENOUGH


@pytest.mark.parametrize("questions, margin", [(5500, 3), (900, 5)])
def test_a_model_exactly_at_the_limit_rarely_passes_or_fails(questions, margin):
    """Its true gap equals the margin, so each happens about 2.5% of the time by luck."""
    worse, better = 0.10 + margin / 200, 0.10 - margin / 200
    counts = np.random.default_rng(0).multinomial(questions, [worse, better, 1 - worse - better], 20_000)
    results = [exam.judge(int(o), int(n), questions, margin).result for o, n, _ in counts]
    for outcome in (PASS, FAIL):
        assert 0.02 < results.count(outcome) / len(results) < 0.031


def part(result):
    return exam.Part(1, 0, 0, 3, 0.0, 0.0, 0.0, result)


@pytest.mark.parametrize("overall, a, b, expected", [
    (PASS, PASS, PASS, FULL_PASS),
    (PASS, NOT_ENOUGH, PASS, UNPROVEN),
    (PASS, PASS, FAIL, FAIL),
    (PASS, NOT_ENOUGH, FAIL, FAIL),
    (NOT_ENOUGH, PASS, PASS, NOT_ENOUGH),
    (NOT_ENOUGH, FAIL, PASS, FAIL),
    (FAIL, PASS, PASS, FAIL),
])
def test_every_kind_of_result(overall, a, b, expected):
    verdict = exam.combine(part(overall), {"a": part(a), "b": part(b)})
    assert verdict.result == expected
    assert verdict.unproven == [n for n, r in (("a", a), ("b", b)) if r == NOT_ENOUGH]
    caught, missed = exam.combine(part(FAIL), {}), exam.combine(part(PASS), {})
    assert exam.aws_may_start(verdict, caught) == (expected in (FULL_PASS, UNPROVEN))
    assert not exam.aws_may_start(verdict, missed)


def test_groups_use_either_answer_and_invalid_is_wrong():
    truth = {"q1": "x", "q2": "x", "q3": "y", "q4": "z", "q5": "x"}
    old = {"q1": "x", "q2": "y", "q3": "y", "q4": INVALID, "q5": "z"}
    new = {"q1": "y", "q2": "x", "q3": "y", "q4": "z", "q5": "z"}
    verdict = exam.score_all(old, new, truth, {"has_x": {"x"}}, 3, 5)
    assert (verdict.overall.old_only, verdict.overall.new_only, verdict.overall.questions) == (1, 2, 5)
    group = verdict.groups["has_x"]  # q5 is truly x, but neither said so, and it can't move the gap
    assert (group.old_only, group.new_only, group.questions) == (1, 1, 2)
    assert exam.missed_by_a_router(old, new, {"x"}) == 1.0
    assert exam.missed_by_a_router(old, new, {"nothing"}) is None


def made_up_exam(rng):
    labels = [f"l{i}" for i in range(rng.randint(2, 12))]
    skill_old, skill_new = rng.random(), rng.random()
    truth, old, new = {}, {}, {}
    for i in range(rng.randint(1, 400)):
        truth[i] = rng.choice(labels)
        old[i] = truth[i] if rng.random() < skill_old else rng.choice([*labels, INVALID])
        new[i] = truth[i] if rng.random() < skill_new else rng.choice(labels)
    groups = {"a": set(labels[:2]), "b": {labels[-1]}}
    return old, new, truth, groups


def test_both_scorers_always_agree():
    rng = random.Random(0)
    seen = set()
    for _ in range(3000):
        old, new, truth, groups = made_up_exam(rng)
        asked = []

        def ask(i):
            asked.append(i)
            return truth[i]

        short, count = exam.score_disagreements(old, new, ask, groups, 3, 5)
        assert short == exam.score_all(old, new, truth, groups, 3, 5)
        assert sorted(asked) == sorted(i for i in old if old[i] != new[i])
        assert count == len(asked)
        seen.add(short.result)
    assert {FAIL, NOT_ENOUGH} <= seen


def test_every_question_in_a_group_that_one_model_got_right_is_counted():
    rng = random.Random(1)
    for _ in range(300):
        old, new, truth, groups = made_up_exam(rng)
        for labels in groups.values():
            members = exam.in_group(old, new, labels)
            assert all(i in members for i in old
                       if truth[i] in labels and (old[i] == truth[i]) != (new[i] == truth[i]))


def test_a_model_with_a_blind_spot_fails_its_group():
    """An 80% old model, and a new one that matches it except on a third of one group."""
    truth = {i: f"l{i % 150}" for i in range(4500)}
    rng = random.Random(0)
    old = {i: t if rng.random() < 0.8 else "l149" for i, t in truth.items()}
    new = {i: "l140" if truth[i] in {f"l{k}" for k in range(10)} else a for i, a in old.items()}
    group = {"money": {f"l{k}" for k in range(30)}}
    assert exam.score_all(old, new, truth, group, 3, 5).failed == ["overall", "money"]
    assert exam.score_all(old, old, truth, group, 3, 5).result == FULL_PASS


def test_different_questions_are_refused():
    with pytest.raises(ValueError, match="same questions"):
        exam.score_all({"a": "x"}, {"b": "x"}, {"a": "x"}, {}, 3, 5)


def test_agreement_sample_is_fixed_and_only_agreements():
    old = {i: "x" for i in range(200)}
    new = {i: "x" if i % 2 else "y" for i in range(200)}
    picked = exam.agreements_to_check(old, new)
    assert len(set(picked)) == 50 and all(i % 2 for i in picked)
    assert picked == exam.agreements_to_check(old, new)
