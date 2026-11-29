import numpy as np

from strokebench.failure import auroc


def test_auroc_perfect_random_and_ties():
    pos = np.array([True, True, False, False])
    assert auroc(np.array([0.9, 0.8, 0.1, 0.2]), pos) == 1.0
    assert auroc(np.array([0.1, 0.2, 0.9, 0.8]), pos) == 0.0
    assert auroc(np.array([0.5, 0.5, 0.5, 0.5]), pos) == 0.5


def test_auroc_matches_pair_count():
    rng = np.random.default_rng(0)
    s = rng.normal(size=60)
    y = rng.random(60) < 0.3
    pairs = [(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]]
    assert abs(auroc(s, y) - np.mean(pairs)) < 1e-12
