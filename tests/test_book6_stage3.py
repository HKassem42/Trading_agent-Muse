"""Book #6 stage-3 baseline evaluation helpers — synthetic pins only.
No real data is touched here; every real-data evaluation is recorded
in data/book6/trial_ledger.json by the stage-3 runner."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from book6 import stage3  # noqa: E402


def trades(r, sides=None, years=None):
    n = len(r)
    return pd.DataFrame({
        "r_multiple": r,
        "side": sides or [1] * n,
        "net_pnl": [x * 500.0 for x in r],
        "decision_time": pd.to_datetime(
            [f"{y}-06-01" for y in (years or [2020] * n)]),
    })


def test_summarize_trades_hand_computed():
    s = stage3.summarize_trades(trades([2.0, -1.0, 0.5, -1.0],
                                       sides=[1, 1, -1, -1]))
    assert s["n_trades"] == 4
    assert s["expectancy_r"] == 0.125
    assert s["total_r"] == 0.5
    assert s["win_rate"] == 0.5
    assert s["long_n"] == 2 and s["long_expectancy_r"] == 0.5
    assert s["short_n"] == 2 and s["short_expectancy_r"] == -0.25


def test_summarize_empty_is_blank_not_fake():
    s = stage3.summarize_trades(trades([]))
    assert s["n_trades"] == 0
    assert s["expectancy_r"] is None and s["win_rate"] is None


def test_path_pooling_median_and_positive_count():
    # 3 fake paths, each a list of per-split trade frames
    paths = [[trades([1.0, -0.5])], [trades([-1.0, -1.0])],
             [trades([2.0])]]
    out = stage3.pool_paths(paths)
    assert out["path_expectancy_r"] == [0.25, -1.0, 2.0]
    assert out["median_expectancy_r"] == 0.25
    assert out["paths_positive"] == 2
    assert out["n_paths"] == 3


def test_cscv_pbo_dominant_config_zero():
    # config 0 beats config 1 in every group -> IS-best is OOS-best
    m = np.array([[2.0] * 12, [1.0] * 12, [0.0] * 12])
    assert stage3.cscv_pbo(m)["pbo"] == 0.0


def test_cscv_pbo_antipersistent_config_high():
    # config 0 wins first half groups, loses second half; config 1 mirror.
    # IS-best (chosen on 6 groups) tends to be OOS-worst.
    m = np.array([[10.0] * 6 + [-10.0] * 6,
                  [-10.0] * 6 + [10.0] * 6,
                  [0.0] * 12])
    out = stage3.cscv_pbo(m)
    assert out["pbo"] > 0.5
    assert out["n_combinations"] == 924  # C(12,6)


def test_year_by_year():
    s = stage3.year_by_year(trades([1.0, -1.0, 2.0],
                                   years=[2019, 2019, 2020]))
    assert s["2019"]["n_trades"] == 2
    assert s["2019"]["expectancy_r"] == 0.0
    assert s["2020"]["expectancy_r"] == 2.0
