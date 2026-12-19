"""Book #6 candidate-A primary rule — tests written BEFORE implementation.

Pre-declared rule (design v2.1, stage 3, no ML): mirrored trend rule on
the 6h decision clock.
  LONG : close > EMA24 > EMA72  (ema24_dist_atr > 0 and
         ema72_dist_atr > ema24_dist_atr, since (EMA24-EMA72)/ATR =
         ema72_dist_atr - ema24_dist_atr)
         AND donchian72_pos >= 0.80 (top quintile of 72h range)
         AND er72 >= 0.30 (Kaufman efficiency: trending, not chop)
  SHORT: exact mirror (ema24_dist_atr < 0, ema72_dist_atr <
         ema24_dist_atr, donchian72_pos <= 0.20, er72 >= 0.30)
  else 0. Any NaN input -> 0 (blank, never guessed).

Pins: exact boundary semantics, long/short mirror symmetry under the
mirror transform of the inputs, row-locality/causality (future rows
cannot change past signals), NaN handling, random-entry placebo
(count/mix preserved, seeded), plateau neighbor construction.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from book6 import rule  # noqa: E402


def feats(rows):
    idx = pd.date_range("2020-01-01", periods=len(rows), freq="6h")
    return pd.DataFrame(rows, index=idx,
                        columns=["ema24_dist_atr", "ema72_dist_atr",
                                 "donchian72_pos", "er72"])


LONG = (1.0, 2.0, 0.90, 0.50)     # close>EMA24>EMA72, top of range, trending
SHORT = (-1.0, -2.0, 0.10, 0.50)  # exact mirror


def test_long_short_and_flat():
    sig = rule.trend_signals(feats([LONG, SHORT, (0.1, 0.2, 0.5, 0.5)]))
    assert sig["side"].tolist() == [1, -1, 0]


def test_each_condition_is_required():
    rows = [
        (1.0, 2.0, 0.79, 0.50),    # donchian just below quintile
        (1.0, 2.0, 0.90, 0.29),    # efficiency just below threshold
        (-0.1, 2.0, 0.90, 0.50),   # close below EMA24
        (2.0, 1.0, 0.90, 0.50),    # EMA24 below EMA72 (no alignment)
        (-1.0, -2.0, 0.21, 0.50),  # short donchian just above mirror
        (-1.0, -2.0, 0.10, 0.29),  # short efficiency below
        (0.1, -2.0, 0.10, 0.50),   # close above EMA24, short blocked
        (-2.0, -1.0, 0.10, 0.50),  # EMA24 above EMA72, short blocked
    ]
    assert rule.trend_signals(feats(rows))["side"].tolist() == [0] * 8


def test_boundaries_inclusive_thresholds_strict_alignment():
    rows = [
        (1.0, 2.0, 0.80, 0.30),    # donchian/er exactly at threshold -> long
        (-1.0, -2.0, 0.20, 0.30),  # mirror boundary -> short
        (0.0, 2.0, 0.90, 0.50),    # close == EMA24 -> flat
        (1.0, 1.0, 0.90, 0.50),    # EMA24 == EMA72 -> flat
        (-1.0, -1.0, 0.10, 0.50),  # mirror equality -> flat
    ]
    assert rule.trend_signals(feats(rows))["side"].tolist() == [1, -1, 0, 0, 0]


def test_nan_inputs_are_flat_never_guessed():
    nan = np.nan
    rows = [(nan, 2.0, 0.9, 0.5), (1.0, nan, 0.9, 0.5),
            (1.0, 2.0, nan, 0.5), (1.0, 2.0, 0.9, nan),
            (-1.0, -2.0, 0.1, nan)]
    assert rule.trend_signals(feats(rows))["side"].tolist() == [0] * 5


def test_mirror_symmetry_random_rows():
    rng = np.random.default_rng(7)
    n = 5000
    f = pd.DataFrame({
        "ema24_dist_atr": rng.normal(0, 2, n),
        "ema72_dist_atr": rng.normal(0, 3, n),
        "donchian72_pos": rng.uniform(0, 1, n),
        "er72": rng.uniform(0, 1, n),
    }, index=pd.date_range("2020-01-01", periods=n, freq="6h"))
    mirror = f.copy()
    mirror["ema24_dist_atr"] = -f["ema24_dist_atr"]
    mirror["ema72_dist_atr"] = -f["ema72_dist_atr"]
    mirror["donchian72_pos"] = 1.0 - f["donchian72_pos"]
    # er72 is unsigned: unchanged under mirroring
    a = rule.trend_signals(f)["side"].to_numpy()
    b = rule.trend_signals(mirror)["side"].to_numpy()
    assert (a == -b).all()
    assert (a == 1).sum() > 0 and (a == -1).sum() > 0  # both sides fire


def test_causality_future_rows_cannot_change_past_signals():
    rng = np.random.default_rng(11)
    n = 400
    f = pd.DataFrame({
        "ema24_dist_atr": rng.normal(0, 2, n),
        "ema72_dist_atr": rng.normal(0, 3, n),
        "donchian72_pos": rng.uniform(0, 1, n),
        "er72": rng.uniform(0, 1, n),
    }, index=pd.date_range("2020-01-01", periods=n, freq="6h"))
    base = rule.trend_signals(f)["side"].to_numpy()
    garbled = f.copy()
    garbled.iloc[200:] = rng.normal(0, 100, (200, 4))  # destroy the future
    after = rule.trend_signals(garbled)["side"].to_numpy()
    assert (base[:200] == after[:200]).all()
    # truncation invariance: prefix signals identical
    prefix = rule.trend_signals(f.iloc[:200])["side"].to_numpy()
    assert (base[:200] == prefix).all()


def test_placebo_preserves_counts_mix_and_is_seeded():
    sig = pd.DataFrame({"side": [1] * 30 + [-1] * 20 + [0] * 950},
                       index=pd.date_range("2020-01-01", periods=1000,
                                           freq="6h"))
    p1 = rule.placebo_signals(sig, seed=42)
    p2 = rule.placebo_signals(sig, seed=42)
    p3 = rule.placebo_signals(sig, seed=43)
    for p in (p1, p2, p3):
        assert (p["side"] == 1).sum() == 30
        assert (p["side"] == -1).sum() == 20
        assert p.index.equals(sig.index)
    assert p1["side"].tolist() == p2["side"].tolist()   # seeded
    assert p1["side"].tolist() != p3["side"].tolist()   # seed matters
    assert sig["side"].tolist()[:30] == [1] * 30        # input untouched


def test_plateau_neighbors_pm20pct():
    base = rule.RuleParams()
    assert base.donchian_hi == 0.80 and base.er72_min == 0.30
    nb = rule.plateau_neighbors(base, frac=0.20)
    # donchian: +-20% of the 0.30 offset from the 0.50 midpoint
    assert nb["donchian_hi-20%"].donchian_hi == pytest.approx(0.5 + 0.30 * 0.8)
    assert nb["donchian_hi+20%"].donchian_hi == pytest.approx(0.5 + 0.30 * 1.2)
    assert nb["er72_min-20%"].er72_min == pytest.approx(0.30 * 0.8)
    assert nb["er72_min+20%"].er72_min == pytest.approx(0.30 * 1.2)
    # one-at-a-time: the other parameter stays at base
    assert nb["donchian_hi+20%"].er72_min == 0.30
    assert nb["er72_min+20%"].donchian_hi == 0.80
