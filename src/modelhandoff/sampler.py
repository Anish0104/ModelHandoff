"""Choose B's training examples: all random, or part random and part A's failures.

Everything here works on example ids. For one seed, a smaller set always sits inside
a larger one, and the random part of a blend is also in the random arm.
"""

import random

SIZE_STEP_TENTHS = 7  # each size is 0.7 of the one above, rounded down


def size_ladder(top_size: int, count: int) -> list[int]:
    """Training sizes from smallest to largest."""
    sizes = [top_size]
    while len(sizes) < count:
        sizes.append(sizes[-1] * SIZE_STEP_TENTHS // 10)
    return sizes[::-1]


def failures_wanted(size: int, share: float) -> int:
    return int(size * share + 0.5)


def shuffled(ids: list[str], seed: int, purpose: str) -> list[str]:
    """Shuffle so the result depends only on the ids, the seed and the purpose."""
    result = sorted(ids)
    random.Random(f"{purpose}-{seed}").shuffle(result)
    return result


def sample(pool2: list[str], failures: list[str], size: int, share: float, seed: int) -> list[str]:
    """Draw `size` ids. `share` is the part drawn from failures; 0 is the random arm."""
    if not set(failures) <= set(pool2):
        raise ValueError("Failures must come from pool 2")
    if size > len(pool2):
        raise ValueError(f"Asked for {size} examples but pool 2 has {len(pool2)}")
    wanted = failures_wanted(size, share)
    random_part = shuffled(pool2, seed, "random")[: size - wanted]
    taken = set(random_part)
    available = [i for i in shuffled(failures, seed, "failures") if i not in taken]
    if len(available) < wanted:
        raise ValueError(f"Need {wanted} unused failures but only {len(available)} are left")
    return random_part + available[:wanted]


def largest_top_size(
    pool2: list[str], failures_by_seed: dict[int, list[str]], shares: list[float], planned: int
) -> int:
    """The planned top size, or the largest multiple of 100 every seed and blend can fill."""

    def fits(size: int) -> bool:
        try:
            for seed, failures in failures_by_seed.items():
                for share in shares:
                    sample(pool2, failures, size, share, seed)
        except ValueError:
            return False
        return True

    if fits(planned):
        return planned
    for size in range((planned - 1) // 100 * 100, 0, -100):
        if fits(size):
            return size
    raise ValueError("A made too few mistakes for any size")
