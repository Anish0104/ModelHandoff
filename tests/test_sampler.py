import pytest

from modelhandoff.sampler import failures_wanted, largest_top_size, sample, size_ladder

POOL = [f"p{i:04d}" for i in range(2000)]
FAILURES = POOL[::4]  # 500 of them
SIZES = [67, 96, 137, 196, 280]


def test_size_ladder():
    assert size_ladder(1400, 5) == [336, 480, 686, 980, 1400]


def test_each_step_saves_at_least_30_percent():
    for top in range(100, 1500, 100):
        sizes = size_ladder(top, 5)
        assert all(small * 10 <= large * 7 for small, large in zip(sizes, sizes[1:]))


@pytest.mark.parametrize("share", [0, 0.25, 0.5, 0.75])
@pytest.mark.parametrize("size", SIZES)
def test_size_share_and_no_repeats(size, share):
    chosen = sample(POOL, FAILURES, size, share, seed=1)
    assert len(chosen) == len(set(chosen)) == size
    assert set(chosen) <= set(POOL)
    wanted = failures_wanted(size, share)
    assert set(chosen[size - wanted :]) <= set(FAILURES)


@pytest.mark.parametrize("share", [0, 0.25, 0.5, 0.75])
def test_smaller_sets_are_nested(share):
    sets = [set(sample(POOL, FAILURES, size, share, seed=2)) for size in SIZES]
    assert all(small < large for small, large in zip(sets, sets[1:]))


def test_blend_shares_its_random_part_with_the_random_arm():
    random_arm = sample(POOL, FAILURES, 200, 0, seed=0)
    blend = sample(POOL, FAILURES, 200, 0.5, seed=0)
    assert blend[:100] == random_arm[:100]


def test_random_arm_ignores_failures():
    assert sample(POOL, FAILURES, 200, 0, 0) == sample(POOL, [], 200, 0, 0)


def test_seed_and_input_order():
    first = sample(POOL, FAILURES, 100, 0.5, seed=0)
    assert first == sample(POOL[::-1], FAILURES[::-1], 100, 0.5, seed=0)
    assert first != sample(POOL, FAILURES, 100, 0.5, seed=1)


def test_errors():
    with pytest.raises(ValueError, match="unused failures"):
        sample(POOL, FAILURES[:10], 100, 0.5, 0)
    with pytest.raises(ValueError, match="pool 2"):
        sample(POOL, ["elsewhere"], 100, 0.5, 0)
    with pytest.raises(ValueError, match="pool 2 has"):
        sample(POOL, FAILURES, 2001, 0, 0)


def test_top_size_drops_when_failures_run_short():
    assert largest_top_size(POOL, {0: POOL[:1500]}, [0.75], 1400) == 1400
    # 500 failures: 600 needs 450 and 700 needs 525.
    assert largest_top_size(POOL, {0: POOL[:1500], 1: FAILURES}, [0.25, 0.75], 1400) == 600
    with pytest.raises(ValueError, match="too few mistakes"):
        largest_top_size(POOL, {0: FAILURES[:20]}, [0.75], 1400)
