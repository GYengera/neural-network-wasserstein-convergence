from __future__ import annotations

import numpy as np

from clt_sim.distances import SlicedW2Distance


def test_sliced_w2_zero_for_identical_clouds() -> None:
    rng = np.random.default_rng(0)
    metric = SlicedW2Distance(n_projections=128)
    x = rng.normal(size=(200, 31))
    assert metric.estimate_with_seed(x, x, seed=1) == 0.0


def test_sliced_w2_small_for_independent_same_law() -> None:
    rng = np.random.default_rng(0)
    metric = SlicedW2Distance(n_projections=512)
    x = rng.normal(size=(300, 31))
    y = rng.normal(size=(300, 31))
    dist = metric.estimate_with_seed(x, y, seed=2)
    assert dist < 0.15


def test_sliced_w2_detects_shift() -> None:
    rng = np.random.default_rng(0)
    metric = SlicedW2Distance(n_projections=256)
    x = rng.normal(size=(200, 31))
    y = x + 1.0
    dist = metric.estimate_with_seed(x, y, seed=3)
    assert dist > 0.5
