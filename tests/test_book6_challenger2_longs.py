"""Batch-2 longs pure-helper tests (hand-computed)."""
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from book6.challenger2_longs import (posterior_p_positive,
                                     tilt_multiplier,
                                     year_block_bootstrap)


def test_posterior_hand_computed():
    # r = [1, -1, 1, -1]: mean 0 -> posterior mean 0 -> P = 0.5
    out = posterior_p_positive([1, -1, 1, -1])
    assert out["mean_r"] == 0.0
    assert abs(out["p_positive"] - 0.5) < 1e-12
    # r all +0.3, n=100, sd=0.1 approx via alternating 0.2/0.4
    r = [0.2, 0.4] * 50
    out = posterior_p_positive(r, prior_sd=0.15)
    mean, sd = 0.3, float(np.std(r, ddof=1))
    se = sd / 10
    post_var = 1 / (1 / 0.15**2 + 1 / se**2)
    expected = NormalDist().cdf(
        post_var * mean / se**2 / math.sqrt(post_var))
    assert abs(out["p_positive"] - expected) < 1e-12
    assert out["p_positive"] > 0.99
    # skeptical prior shrinks a small-n mean hard
    out = posterior_p_positive([0.5, -0.5, 1.5])
    assert 0.5 < out["p_positive"] < 0.85


def test_tilt_multiplier_bounds_and_rank():
    oof = np.linspace(-1, 1, 101)
    assert abs(tilt_multiplier(-2.0, oof) - 0.75) < 1e-12
    assert abs(tilt_multiplier(2.0, oof) - 1.25) < 1e-12
    # median pred: (50 below + 0.5*1 equal)/101
    m = tilt_multiplier(0.0, oof)
    assert abs(m - (0.75 + 0.5 * 50.5 / 101)) < 1e-12


def test_year_block_bootstrap_deterministic_and_paired():
    var = pd.DataFrame({
        "decision_time": pd.to_datetime(
            ["2019-03-01", "2019-05-01", "2021-02-01", "2022-01-01"]),
        "r_multiple": [1.0, 1.0, -0.5, 2.0]})
    ctrl = pd.DataFrame({
        "decision_time": pd.to_datetime(
            ["2019-03-01", "2021-02-01", "2023-06-01"]),
        "r_multiple": [0.5, 0.5, 1.0]})
    out = year_block_bootstrap(var, ctrl, b=2000, seed=7)
    # per-year diffs: 2019 +1.5, 2021 -1.0, 2022 +2.0, 2023 -1.0
    assert out["years"] == [2019, 2021, 2022, 2023]
    assert abs(out["observed_total_diff_r"] - 1.5) < 1e-12
    assert out["years_variant_ahead"] == 2
    out2 = year_block_bootstrap(var, ctrl, b=2000, seed=7)
    assert out["boot_share_gt0"] == out2["boot_share_gt0"]
    assert 0.0 <= out["boot_share_gt0"] <= 1.0
