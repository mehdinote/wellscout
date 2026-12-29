import numpy as np

from wellscout.model import assign_folds, spatial_blocks, top_decile_lift


def test_spatial_blocks_group_nearby_points():
    x = np.array([0.0, 1000.0, 60_000.0])
    y = np.array([0.0, 1000.0, 0.0])
    blocks = spatial_blocks(x, y, 50.0)
    assert blocks[0] == blocks[1]
    assert blocks[0] != blocks[2]


def test_assign_folds_keeps_blocks_together():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 20, size=400).astype(str)
    folds = assign_folds(groups, 5, seed=1)
    for g in set(groups):
        assert len(set(folds[groups == g])) == 1
    assert set(folds) == set(range(5))


def test_top_decile_lift_perfect_ranking():
    y = np.array([0] * 90 + [1] * 10)
    p = np.linspace(0, 1, 100)
    assert abs(top_decile_lift(y, p) - 10.0) < 1e-9
