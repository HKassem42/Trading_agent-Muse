"""Book #6 data layer: Coinbase BTC-USD 1h history + Deribit DVOL.

Reuse: chunk fetching delegates to src/data/market_data.py's Coinbase
client (300-candle cap, retries, wire-format mapping) — imported lazily
so this package never drags the live books' adapters in at import time.
Nothing here writes to the live books' cache or state; Book #6 keeps its
own cache under data/book6/.

GAP POLICY (blank-not-fake): bars live on a complete hourly UTC grid.
A missing or corrupt hour is a gap row: OHLCV = NaN, is_gap=True.
Gaps are NEVER forward-filled, interpolated, or synthesized. Window
features whose window contains a gap are NaN; the backtester takes no
fill on a gap bar and skips that hour's stop check (the first post-gap
bar's range is checked against the stop as usual — intra-gap excursion
is unknowable and is not invented).

LOCKBOX: the last 6 months are held out, read once per design version.
The lockbox start is frozen into the cache manifest at first build so
later data extensions cannot quietly move the boundary.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

COLUMNS = ["open", "high", "low", "close", "volume"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "book6"
BARS_CSV = CACHE_DIR / "btc_usd_1h_coinbase.csv"
DVOL_CSV = CACHE_DIR / "dvol_btc_1h_deribit.csv"
MANIFEST_JSON = CACHE_DIR / "manifest.json"
# Coinbase BTC-USD hourly begins 2015-07-20 (probed 2026-12-18); the
# design's analysis start is 2018-01-01 (config.DESIGN_START). We cache
# the longest history and slice at analysis time.
EARLIEST = pd.Timestamp("2015-07-20")


# ------------------------------------------------------------------ cleaning
def clean_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw bars onto a complete hourly grid with gap flags.

    Duplicates keep last, order is sorted, corrupt rows (high < max(o,c),
    low > min(o,c), non-positive price, negative volume, any NaN) become
    gap rows. Non-hour-aligned timestamps are a hard error — silently
    flooring them would fabricate bar boundaries.
    """
    if df.empty:
        raise ValueError("clean_bars: empty frame")
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    if (idx != idx.floor("h")).any():
        raise ValueError("clean_bars: timestamps must be hour-aligned (UTC)")
    out = df.copy()
    out.index = idx
    out = out[COLUMNS].astype(float)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    grid = pd.date_range(out.index[0], out.index[-1], freq="h")
    out = out.reindex(grid)
    out.index.name = "Datetime"
    valid = (
        out[COLUMNS].notna().all(axis=1)
        & (out["high"] >= out[["open", "close"]].max(axis=1))
        & (out["low"] <= out[["open", "close"]].min(axis=1))
        & (out["high"] >= out["low"])
        & (out[["open", "high", "low", "close"]] > 0).all(axis=1)
        & (out["volume"] >= 0)
    )
    out.loc[~valid, COLUMNS] = np.nan
    out["is_gap"] = ~valid
    return out


def gap_report(df: pd.DataFrame) -> dict:
    """Coverage arithmetic for a cleaned frame (hand-checkable)."""
    gaps = df["is_gap"].to_numpy()
    runs, start = [], None
    for i, g in enumerate(gaps):
        if g and start is None:
            start = i
        if start is not None and (not g or i == len(gaps) - 1):
            end = i if not g else i + 1
            runs.append((str(df.index[start]), int(end - start)))
            start = None
    missing = int(gaps.sum())
    return {
        "rows": int(len(df)),
        "present": int(len(df) - missing),
        "missing": missing,
        "coverage": float((len(df) - missing) / len(df)) if len(df) else 0.0,
        "first": str(df.index[0]) if len(df) else None,
        "last": str(df.index[-1]) if len(df) else None,
        "largest_gap_h": max((n for _, n in runs), default=0),
        "gap_runs": runs,
    }


def resample_bars(df1h: pd.DataFrame, hours: int) -> pd.DataFrame:
    """Aggregate cleaned 1h bars into UTC-aligned `hours` buckets labeled
    by bucket start. A bucket with any gap hour (or truncated at the
    frame edge) is NaN + is_gap — never a partial aggregate."""
    if hours not in (6, 24):
        raise ValueError("resample_bars supports 6h and 24h buckets")
    rule = f"{hours}h"
    agg = df1h.resample(rule, origin="start_day").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
        n_present=("is_gap", lambda s: int((~s).sum())))
    complete = agg["n_present"] == hours
    out = agg[COLUMNS].copy()
    out.loc[~complete, COLUMNS] = np.nan
    out["is_gap"] = ~complete
    out.index.name = "Datetime"
    return out


# ------------------------------------------------------------------ lockbox
def default_lockbox_start(last_bar_start: pd.Timestamp) -> pd.Timestamp:
    """6 months before the last bar, floored to the UTC day."""
    return (pd.Timestamp(last_bar_start)
            - pd.DateOffset(months=6)).floor("D")


def lockbox_split(df: pd.DataFrame, lockbox_start) -> tuple:
    start = pd.Timestamp(lockbox_start)
    return df[df.index < start], df[df.index >= start]


# ------------------------------------------------------------------ fetching
def _coinbase_chunk(symbol: str, start: datetime, end: datetime) -> list:
    """Delegate to the production adapter's chunk client (lazy import)."""
    from data import market_data
    return market_data._coinbase_chunk(symbol, start, end)


def fetch_coinbase_history(start, end, symbol: str = "BTC-USD") -> pd.DataFrame:
    """Coinbase 1h bars for [start, end), cleaned onto the hourly grid.

    Wire rows are [ts, low, high, open, close, volume] (low BEFORE high).
    Chunked at the 300-candle API cap with a polite pause, mirroring
    market_data's own fetcher.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    rows, t = [], start
    while t < end:
        t_end = min(t + pd.Timedelta(hours=300), end)
        rows.extend(_coinbase_chunk(
            symbol,
            t.to_pydatetime().replace(tzinfo=timezone.utc),
            t_end.to_pydatetime().replace(tzinfo=timezone.utc)))
        t = t_end
        if t < end:
            time.sleep(0.12)
    if not rows:
        raise RuntimeError(f"coinbase returned no rows for {start}..{end}")
    raw = pd.DataFrame(rows, columns=["ts", "low", "high", "open",
                                      "close", "volume"])
    raw = raw.drop_duplicates(subset="ts", keep="last")
    df = pd.DataFrame({
        "open": raw["open"].astype(float).to_numpy(),
        "high": raw["high"].astype(float).to_numpy(),
        "low": raw["low"].astype(float).to_numpy(),
        "close": raw["close"].astype(float).to_numpy(),
        "volume": raw["volume"].astype(float).to_numpy(),
    }, index=pd.to_datetime(raw["ts"], unit="s", utc=True).dt.tz_localize(None))
    df = df[(df.index >= start) & (df.index < end)]
    return clean_bars(df)


_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"


def fetch_dvol(start, end) -> pd.DataFrame:
    """Deribit BTC DVOL hourly closes (free public API, no auth).

    Rows are [ts_ms, open, high, low, close]; we keep the close. The API
    caps responses at 1000 rows, so requests span at most 999 hours.
    DVOL history begins in 2021; earlier ranges return empty — callers
    must treat pre-DVOL periods as NA, never backfilled.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    frames, t = [], start
    while t < end:
        t_end = min(t + pd.Timedelta(hours=999), end)
        resp = requests.get(_DVOL_URL, params={
            "currency": "BTC",
            "start_timestamp": int(t.timestamp() * 1000),
            "end_timestamp": int(t_end.timestamp() * 1000),
            "resolution": 3600,
        }, timeout=30)
        resp.raise_for_status()
        data = resp.json().get("result", {}).get("data", [])
        if data:
            arr = np.asarray(data, dtype=float)
            frames.append(pd.DataFrame(
                {"dvol": arr[:, 4]},
                index=pd.to_datetime(arr[:, 0], unit="ms", utc=True)
                        .tz_localize(None)))
        t = t_end
        if t < end:
            time.sleep(0.12)
    if not frames:
        return pd.DataFrame(columns=["dvol"],
                            index=pd.DatetimeIndex([], name="Datetime"))
    out = pd.concat(frames)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.index.name = "Datetime"
    return out[(out.index >= start) & (out.index < end)]


# --------------------------------------------------------------------- cache
def save_frame(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    df.to_csv(tmp, index_label="Datetime")
    tmp.replace(path)


def load_bars(path: Path = BARS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Datetime"], index_col="Datetime")
    if "is_gap" in df.columns:
        df["is_gap"] = df["is_gap"].astype(bool)
        return df
    return clean_bars(df)


def load_dvol(path: Path = DVOL_CSV) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Datetime"], index_col="Datetime")


def build_cache(start=EARLIEST, end=None) -> dict:
    """Fetch longest Coinbase history + DVOL, write cache + manifest.

    The manifest freezes lockbox_start on first build; rebuilds extend
    data but never move the lockbox boundary.
    """
    end = pd.Timestamp(end) if end else \
        pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")
    bars = fetch_coinbase_history(start, end)
    # Exclude the still-forming final hour: only closed bars are data.
    bars = bars[bars.index < end]
    save_frame(bars, BARS_CSV)
    manifest = {}
    if MANIFEST_JSON.exists():
        manifest = json.loads(MANIFEST_JSON.read_text())
    lockbox_start = manifest.get("lockbox_start") or \
        str(default_lockbox_start(bars.index[-1]))
    dvol_info = {"rows": 0}
    try:
        dvol = fetch_dvol(pd.Timestamp("2021-01-01"), end)
        if not dvol.empty:
            save_frame(dvol, DVOL_CSV)
            grid = pd.date_range(dvol.index[0], dvol.index[-1], freq="h")
            dvol_info = {"rows": int(len(dvol)),
                         "first": str(dvol.index[0]),
                         "last": str(dvol.index[-1]),
                         "missing_hours": int(len(grid) - len(dvol))}
    except Exception as e:  # DVOL is gated/optional; failure = NA, noted
        dvol_info = {"rows": 0, "error": str(e)}
    manifest.update({
        "source": "coinbase BTC-USD 1h (api.exchange.coinbase.com)",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "bars": gap_report(bars),
        "dvol": dvol_info,
        "lockbox_start": lockbox_start,
        "gap_policy": "gap hours are NaN + is_gap; never filled",
    })
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=1))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(prog="book6.data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="build/refresh the Book #6 cache")
    f.add_argument("--start", default=str(EARLIEST.date()))
    args = ap.parse_args()
    if args.cmd == "fetch":
        m = build_cache(start=pd.Timestamp(args.start))
        print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
