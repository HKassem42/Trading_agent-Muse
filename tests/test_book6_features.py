"""Book #6 features — adversarial tests written BEFORE implementation.

Pins: exact 25 core + 2 gated names, decision clock (00/06/12/18 UTC),
causality (garbling the future must not move the past; the bar starting
AT decision time T is not used), hand-computed HA/RSI/ER/Donchian/
vol-normalized return, gap windows -> NaN (never fabricated), gated
DVOL features NA without a source and hand-checked with one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from book6 import data as bd          # noqa: E402
from book6 import features as bf      # noqa: E402
from book6.config import FEATURES_CORE, FEATURES_GATED  # noqa: E402


def synth(n=24 * 220, seed=7, start="2025-01-01"):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=n, freq="h")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    open_ = np.r_[100.0, close[:-1]]
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    vol = rng.uniform(50, 150, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low,
                       "close": close, "volume": vol}, index=t)
    return bd.clean_bars(df)


# ------------------------------------------------------------------- shape
def test_exactly_25_core_2_gated_and_clock():
    assert len(FEATURES_CORE) == 25 and len(FEATURES_GATED) == 2
    feats = bf.build_features(synth())
    for name in FEATURES_CORE + FEATURES_GATED:
        assert name in feats.columns
    assert set(feats.index.hour) <= {0, 6, 12, 18}
    # gated features are NA (blank, not fake) with no DVOL source
    assert feats[list(FEATURES_GATED)].isna().all().all()
    # core features populate after warmup
    tail = feats.iloc[-100:]
    assert tail[list(FEATURES_CORE)].notna().all().all()


# --------------------------------------------------------------- causality
def test_garbling_future_does_not_move_past():
    df = synth()
    base = bf.build_features(df)
    cut = df.index[len(df) // 2]
    garbled = df.copy()
    m = garbled.index >= cut
    garbled.loc[m, ["open", "high", "low", "close"]] *= 3.7
    garbled.loc[m, "volume"] *= 11.0
    after = bf.build_features(garbled)
    past = base.index[base.index <= cut]
    pd.testing.assert_frame_equal(base.loc[past], after.loc[past])


def test_bar_starting_at_decision_time_not_used():
    df = synth()
    base = bf.build_features(df)
    t_dec = base.index[-10]
    mutated = df.copy()
    mutated.loc[t_dec, ["open", "high", "low", "close"]] *= 2.0
    after = bf.build_features(mutated)
    pd.testing.assert_series_equal(base.loc[t_dec], after.loc[t_dec],
                                   check_names=False)
    # ...but the last CLOSED bar (starting T-1h) must matter
    mutated2 = df.copy()
    mutated2.loc[t_dec - pd.Timedelta(hours=1), "close"] *= 1.05
    after2 = bf.build_features(mutated2)
    assert not np.allclose(base.loc[t_dec, list(FEATURES_CORE)].astype(float),
                           after2.loc[t_dec, list(FEATURES_CORE)].astype(float),
                           equal_nan=True)


def test_truncation_causality_all_rows():
    """Features from truncated history equal full-history features on the
    shared decision rows (the pandas label-realignment trap guard)."""
    df = synth()
    full = bf.build_features(df)
    trunc = bf.build_features(df.iloc[: len(df) - 500])
    shared = trunc.index.intersection(full.index)
    pd.testing.assert_frame_equal(full.loc[shared], trunc.loc[shared])


# --------------------------------------------------------- hand computations
def test_heikin_ashi_hand_values():
    bars = pd.DataFrame({
        "open": [10.0, 11.0, 12.0], "high": [12.0, 13.0, 13.0],
        "low": [9.0, 10.0, 11.0], "close": [11.0, 12.0, 11.5]},
        index=pd.date_range("2026-01-01", periods=3, freq="6h"))
    ha = bf.heikin_ashi(bars)
    # ha_close = (o+h+l+c)/4 ; ha_open seeded (o0+c0)/2, then avg of prev
    assert ha["ha_close"].tolist() == pytest.approx([10.5, 11.5, 11.875])
    assert ha["ha_open"].tolist() == pytest.approx([10.5, 10.5, 11.0])


def test_rsi_extremes_and_flat():
    up = pd.Series(np.arange(1.0, 60.0))
    down = pd.Series(np.arange(60.0, 1.0, -1.0))
    flat = pd.Series(np.full(60, 5.0))
    assert bf.rsi_wilder(up, 14).iloc[-1] == pytest.approx(100.0)
    assert bf.rsi_wilder(down, 14).iloc[-1] == pytest.approx(0.0)
    assert bf.rsi_wilder(flat, 14).iloc[-1] == pytest.approx(50.0)


def test_efficiency_ratio_straight_vs_roundtrip():
    straight = pd.Series(np.arange(0.0, 25.0))
    assert bf.efficiency_ratio(straight, 24).iloc[-1] == pytest.approx(1.0)
    rt = pd.Series(np.r_[np.arange(0.0, 13.0), np.arange(11.0, -1.0, -1.0)])
    assert bf.efficiency_ratio(rt, 24).iloc[-1] == pytest.approx(0.0)


def test_donchian_position_at_bounds():
    t = pd.date_range("2026-01-01", periods=80, freq="h")
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0,
                       "close": 100.0, "volume": 1.0}, index=t)
    df.loc[t[-1], ["high", "close"]] = [103.0, 103.0]
    pos = bf.donchian_position(df, 72)
    # (103 - 99) / (103 - 99) = 1 at the top of the 72h range
    assert pos.iloc[-1] == pytest.approx(1.0)
    df.loc[t[-1], ["high", "low", "close"]] = [101.0, 97.0, 97.0]
    assert bf.donchian_position(df, 72).iloc[-1] == pytest.approx(0.0)


def test_har_sigma_hand_value():
    # sqrt(0.5*0.02^2 + 0.3*0.03^2 + 0.2*0.04^2), computed independently
    expect = (0.5 * 0.0004 + 0.3 * 0.0009 + 0.2 * 0.0016) ** 0.5
    assert bf.har_sigma(0.02, 0.03, 0.04, (0.5, 0.3, 0.2)) == \
        pytest.approx(expect)


def test_atr_fee_feature_units():
    """Constant bars, range 2 on price 100: ATR=2, ATR%/fee = .02/.0015."""
    t = pd.date_range("2025-01-01", periods=24 * 60, freq="h")
    df = bd.clean_bars(pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
         "volume": 10.0}, index=t))
    feats = bf.build_features(df)
    assert feats["atr_over_fee"].iloc[-1] == pytest.approx(0.02 / 0.0015,
                                                           rel=1e-6)


def test_calendar_sin_cos_hour_of_week():
    feats = bf.build_features(synth(n=24 * 40))
    row = feats.iloc[-1]
    how = row.name.dayofweek * 24 + row.name.hour
    assert row["cal_sin"] == pytest.approx(np.sin(2 * np.pi * how / 168))
    assert row["cal_cos"] == pytest.approx(np.cos(2 * np.pi * how / 168))


# --------------------------------------------------------------------- gaps
def test_gap_window_yields_nan_not_fabrication():
    df = synth()
    t_gap = df.index[-30]
    df2 = df.copy()
    df2.loc[t_gap, ["open", "high", "low", "close", "volume"]] = np.nan
    df2.loc[t_gap, "is_gap"] = True
    feats = bf.build_features(df2)
    after = feats[feats.index > t_gap].iloc[0]
    # 72h Donchian / 24h return windows contain the gap -> NaN
    assert np.isnan(after["donchian72_pos"])
    assert np.isnan(after["ret24_volnorm"])


# --------------------------------------------------------------------- DVOL
def test_dvol_gated_features_hand_checked():
    df = synth()
    t = df.index
    dvol = pd.DataFrame({"dvol": np.full(len(t), 50.0)}, index=t)
    dvol.iloc[-1, 0] = 50.0
    feats = bf.build_features(df, dvol=dvol)
    tail = feats.iloc[-1]
    # constant DVOL: change 0, level z-score 0 (zero variance -> 0 by rule)
    assert tail["dvol_chg_24h"] == pytest.approx(0.0)
    assert tail["dvol_z"] == pytest.approx(0.0)
    # a jump in the last closed bar shows in the 24h change
    dvol2 = dvol.copy()
    dvol2.iloc[-12:, 0] = 60.0   # jump inside last 12h; -24h still 50
    feats2 = bf.build_features(df, dvol=dvol2)
    assert feats2["dvol_chg_24h"].iloc[-1] == pytest.approx(10.0)
