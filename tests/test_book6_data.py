"""Book #6 data layer — adversarial tests written BEFORE implementation.

Pins: hourly-grid cleaning (dupes, gaps never fabricated, invalid OHLC
becomes a gap), gap report arithmetic, 6h/1d resampling of closed bars
(incomplete bucket = NaN, never partial), lockbox split boundary,
Coinbase wire-format mapping (low BEFORE high — the known trap), and
DVOL parsing. Design: next-model-design 2026-12-18 v2.1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from book6 import data as bd  # noqa: E402


def _bars(times, close=100.0):
    idx = pd.DatetimeIndex(times)
    c = np.full(len(idx), float(close)) if np.isscalar(close) else np.asarray(close, float)
    return pd.DataFrame(
        {"open": c, "high": c + 1, "low": c - 1, "close": c,
         "volume": np.full(len(idx), 10.0)}, index=idx)


# ---------------------------------------------------------------- cleaning
def test_clean_reindexes_gap_as_nan_never_fabricated():
    t = pd.date_range("2026-01-01", periods=5, freq="h")
    df = _bars(t.delete(2))                      # 02:00 missing
    out = bd.clean_bars(df)
    assert list(out.index) == list(t)            # complete hourly grid
    assert bool(out.loc[t[2], "is_gap"]) is True
    assert np.isnan(out.loc[t[2], "close"])      # blank, not filled
    assert out["is_gap"].sum() == 1
    assert out.loc[t[1], "close"] == 100.0


def test_clean_dedupes_keep_last_and_sorts():
    t = pd.date_range("2026-01-01", periods=3, freq="h")
    df = pd.concat([_bars(t, [1, 2, 3]), _bars(t[1:2], [22])])
    df = df.iloc[[3, 2, 0, 1]]   # shuffled; duplicate row stays last-in-input
    # keep-last is by input order, so put the correction last explicitly:
    df = pd.concat([_bars(t, [1, 2, 3]).iloc[::-1], _bars(t[1:2], [22])])
    out = bd.clean_bars(df)
    assert list(out.index) == list(t)
    assert out.loc[t[1], "close"] == 22.0


def test_clean_invalid_ohlc_becomes_gap():
    t = pd.date_range("2026-01-01", periods=3, freq="h")
    df = _bars(t)
    df.loc[t[1], "high"] = 50.0                  # high < close: corrupt
    df.loc[t[2], "volume"] = -1.0                # negative volume: corrupt
    out = bd.clean_bars(df)
    assert out["is_gap"].tolist() == [False, True, True]
    assert np.isnan(out.loc[t[1], "open"])


def test_clean_rejects_non_hour_aligned():
    df = _bars(pd.DatetimeIndex(["2026-01-01 00:30"]))
    with pytest.raises(ValueError):
        bd.clean_bars(df)


def test_gap_report_hand_arithmetic():
    t = pd.date_range("2026-01-01", periods=10, freq="h")
    keep = [0, 1, 4, 5, 6, 9]                   # gaps: 2h run, 2h run
    rep = bd.gap_report(bd.clean_bars(_bars(t[keep])))
    assert rep["rows"] == 10 and rep["present"] == 6
    assert rep["missing"] == 4
    assert rep["coverage"] == pytest.approx(0.6)
    assert rep["largest_gap_h"] == 2
    assert rep["gap_runs"] == [(str(t[2]), 2), (str(t[7]), 2)]


# --------------------------------------------------------------- resampling
def test_resample_6h_ohlcv_hand_values():
    t = pd.date_range("2026-01-01", periods=12, freq="h")
    closes = np.arange(100.0, 112.0)
    df = _bars(t, closes)
    df["open"] = closes - 0.5
    df["volume"] = 1.0
    out = bd.resample_bars(bd.clean_bars(df), 6)
    assert list(out.index) == [t[0], t[6]]
    r = out.iloc[0]
    assert (r["open"], r["close"]) == (99.5, 105.0)
    assert r["high"] == 106.0 and r["low"] == 99.0   # max/min of h/l (+-1)
    assert r["volume"] == 6.0
    assert not out["is_gap"].any()


def test_resample_incomplete_bucket_is_nan_not_partial():
    t = pd.date_range("2026-01-01", periods=12, freq="h")
    df = _bars(t.delete(3))                      # one missing hour in bucket 0
    out = bd.resample_bars(bd.clean_bars(df), 6)
    assert bool(out.iloc[0]["is_gap"]) is True
    assert np.isnan(out.iloc[0]["close"])
    assert bool(out.iloc[1]["is_gap"]) is False


def test_resample_1d_alignment_utc_midnight():
    t = pd.date_range("2026-01-01 06:00", periods=48, freq="h")
    out = bd.resample_bars(bd.clean_bars(_bars(t)), 24)
    assert out.index[0] == pd.Timestamp("2026-01-01")
    assert bool(out.iloc[0]["is_gap"]) is True   # partial first day
    assert bool(out.iloc[1]["is_gap"]) is False


# ------------------------------------------------------------------ lockbox
def test_lockbox_split_boundary_and_no_overlap():
    t = pd.date_range("2026-01-01", periods=24 * 400, freq="h")
    df = bd.clean_bars(_bars(t))
    start = bd.default_lockbox_start(df.index[-1])
    dev, lock = bd.lockbox_split(df, start)
    assert dev.index.max() < start <= lock.index.min()
    assert len(dev) + len(lock) == len(df)
    # 6 months before the last bar (2027-02-04 23:00), floored to the day
    assert start == pd.Timestamp("2026-08-04")
    assert lock.index.min() == start


# ------------------------------------------------------------- wire formats
def test_coinbase_wire_row_mapping_low_before_high(monkeypatch):
    # Coinbase row: [ts, low, high, open, close, volume]
    ts = int(pd.Timestamp("2026-01-01", tz="UTC").timestamp())
    rows = [[ts, 90.0, 110.0, 100.0, 105.0, 7.0],
            [ts + 3600, 95.0, 115.0, 105.0, 112.0, 8.0]]
    monkeypatch.setattr(bd, "_coinbase_chunk", lambda s, a, b: rows)
    out = bd.fetch_coinbase_history(
        pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-01 02:00"))
    r = out.iloc[0]
    assert (r["open"], r["high"], r["low"], r["close"], r["volume"]) == \
        (100.0, 110.0, 90.0, 105.0, 7.0)


def test_dvol_parse_and_chunking(monkeypatch):
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(params)
        t0 = params["start_timestamp"]
        data = [[t0 + i * 3_600_000, 50.0, 51.0, 49.0, 50.5]
                for i in range(3)]

        class R:
            status_code = 200
            def raise_for_status(self):
                pass
            def json(self):
                return {"result": {"data": data, "continuation": None}}
        return R()

    monkeypatch.setattr(bd.requests, "get", fake_get)
    out = bd.fetch_dvol(pd.Timestamp("2026-01-01"),
                        pd.Timestamp("2026-01-03"))
    assert list(out.columns) == ["dvol"]
    assert out["dvol"].iloc[0] == 50.5           # close of DVOL candle
    assert len(calls) >= 1
    # no request may span more than the 1000-row Deribit cap
    for p in calls:
        assert p["end_timestamp"] - p["start_timestamp"] <= 1000 * 3_600_000
