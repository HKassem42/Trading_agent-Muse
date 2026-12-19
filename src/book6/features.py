"""Book #6 features: 25 core + 2 gated, causal by construction.

Decision clock: 00/06/12/18 UTC. The feature row at decision time T is
computed ONLY from bars that closed before T (last closed 1h bar starts
T-1h; last closed 6h bar starts T-6h; last closed 1d bar is the prior
UTC day). The bar starting AT T is the fill bar and is never read.
Leak tests (garble-the-future, truncation) pin this in
tests/test_book6_features.py.

Gap policy: window features (rolling min/max/std/sum with
min_periods=window) are NaN when their window contains a gap hour.
Recursive indicators (EMA, ATR, RSI, HA) carry state across a gap and
are NaN on gap bars themselves; HA restarts its seed after a gap.

Definitions (all trailing, last-closed bars):
- ha{6,1d}_run: signed Heikin-Ashi color run length, capped +/-20.
- ha{6,1d}_body: 6-bar mean of signed HA body / HA range in [-1, 1]
  (smoothness/direction of the HA structure).
- ha{6,1d}_flips24: HA color flips in the last 24 bars.
- ema{24,72,168}_dist_atr: (close - EMA_h) / ATR14(1h), price units.
- donchian72_pos: (close - min low 72h) / (max high 72h - min low 72h).
- er{24,72}: Kaufman efficiency ratio |net move| / sum |1h moves|.
- ret{1,4,24,72}_volnorm: log return over h hours / (sigma_1h * sqrt(h)),
  sigma_1h = std of 1h log returns over trailing 168h.
- rsi{6h,1d}: Wilder RSI(14) on 6h / 1d closes, 0-100 (flat = 50).
- rv{24,168}_pct: percentile (0-1) of realized vol (std of 1h log
  returns over 24h/168h, scaled to 24h units) vs its trailing 180d
  distribution (min 30d of history).
- rv_ratio: rv24 / rv168 (both in 24h vol units).
- atr_over_fee: (ATR14 / close) / fee_per_side.
- vol_z_how: z-score of log1p volume vs the same hour-of-week over the
  prior 26 weeks (current bar excluded; min 8 obs; zero variance -> 0).
- cal_sin/cos: hour-of-week cycle of the decision time.
- dvol_z (gated): DVOL z vs trailing 720h (min 168h; zero var -> 0).
- dvol_chg_24h (gated): DVOL change over 24h, vol points.
Aux columns (not features): aux_close, aux_atr, aux_sigma24_har,
aux_r_frac — execution inputs for the backtester.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from book6 import data as bd
from book6.config import (DECISION_HOURS_UTC, FEATURES_CORE, FEATURES_GATED,
                          Book6Config)


# ------------------------------------------------------------- pure helpers
def heikin_ashi(bars: pd.DataFrame) -> pd.DataFrame:
    """HA open/close, recursive and causal. Gap bars -> NaN and the
    recursion reseeds on the next valid bar (ha_open = (open+close)/2)."""
    o = bars["open"].to_numpy(float)
    h = bars["high"].to_numpy(float)
    lo = bars["low"].to_numpy(float)
    c = bars["close"].to_numpy(float)
    ha_close = (o + h + lo + c) / 4.0
    ha_open = np.full(len(bars), np.nan)
    for t in range(len(bars)):
        if np.isnan(ha_close[t]):
            continue
        if t == 0 or np.isnan(ha_open[t - 1]):
            ha_open[t] = 0.5 * (o[t] + c[t])
        else:
            ha_open[t] = 0.5 * (ha_open[t - 1] + ha_close[t - 1])
    return pd.DataFrame({"ha_open": ha_open, "ha_close": ha_close},
                        index=bars.index)


def _ha_features(bars: pd.DataFrame, prefix: str) -> pd.DataFrame:
    ha = heikin_ashi(bars)
    body = ha["ha_close"] - ha["ha_open"]
    ha_high = pd.concat([bars["high"], ha["ha_open"], ha["ha_close"]],
                        axis=1).max(axis=1)
    ha_low = pd.concat([bars["low"], ha["ha_open"], ha["ha_close"]],
                       axis=1).min(axis=1)
    rng = (ha_high - ha_low).replace(0.0, np.nan)
    color = np.sign(body).replace(0.0, 1.0)      # doji counts green
    color[body.isna()] = np.nan
    # signed run length, capped +/-20, resets on gap/flip
    run = np.full(len(bars), np.nan)
    cur, prev = 0.0, np.nan
    for t, col in enumerate(color.to_numpy()):
        if np.isnan(col):
            cur, prev = 0.0, np.nan
            continue
        cur = cur + col if col == prev else col
        prev = col
        run[t] = np.clip(cur, -20, 20)
    flip = (color != color.shift(1)).astype(float)
    flip[color.isna() | color.shift(1).isna()] = np.nan
    return pd.DataFrame({
        f"{prefix}_run": run,
        f"{prefix}_body": (body / rng).rolling(6, min_periods=6).mean(),
        f"{prefix}_flips24": flip.rolling(24, min_periods=24).sum(),
    }, index=bars.index)


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False,
                                    min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False,
                                       min_periods=period).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(loss != 0, 100.0)            # all gains
    rsi = rsi.where(~((gain == 0) & (loss == 0)), 50.0)   # flat
    return rsi.where(close.notna())


def efficiency_ratio(close: pd.Series, n: int) -> pd.Series:
    net = (close - close.shift(n)).abs()
    path = close.diff().abs().rolling(n, min_periods=n).sum()
    return net / path.replace(0.0, np.nan)


def donchian_position(df: pd.DataFrame, n: int = 72) -> pd.Series:
    hi = df["high"].rolling(n, min_periods=n).max()
    lo = df["low"].rolling(n, min_periods=n).min()
    return (df["close"] - lo) / (hi - lo).replace(0.0, np.nan)


def atr_wilder(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False,
                  min_periods=period).mean()


def har_sigma(rv_daily, rv_weekly, rv_monthly, weights=(0.5, 0.3, 0.2)):
    """HAR-style 24h vol forecast: sqrt of weighted mean of squared
    realized vols (daily 24h / weekly 168h / monthly 720h, all in 24h
    units). Fixed weights — a proxy, plateau-testable, not a fitted
    regression (fitting HAR coefficients is a stage-3+ trial)."""
    w = np.asarray(weights, float)
    return np.sqrt(w[0] * rv_daily ** 2 + w[1] * rv_weekly ** 2
                   + w[2] * rv_monthly ** 2)


# ------------------------------------------------------------------- builder
def build_features(df1h: pd.DataFrame, dvol: pd.DataFrame | None = None,
                   config: Book6Config | None = None) -> pd.DataFrame:
    cfg = config or Book6Config()
    df = df1h
    close, logc = df["close"], np.log(df["close"])
    logret = logc.diff()
    atr = atr_wilder(df, 14)

    hourly = pd.DataFrame(index=df.index)
    for span in (24, 72, 168):
        ema = close.ewm(span=span, adjust=False, min_periods=span).mean()
        hourly[f"ema{span}_dist_atr"] = (close - ema) / atr
    hourly["donchian72_pos"] = donchian_position(df, 72)
    hourly["er24"] = efficiency_ratio(close, 24)
    hourly["er72"] = efficiency_ratio(close, 72)
    sigma1h = logret.rolling(168, min_periods=168).std()
    for h in (1, 4, 24, 72):
        hourly[f"ret{h}_volnorm"] = (logc - logc.shift(h)) / \
            (sigma1h * np.sqrt(h))
    rv = {}
    for h in (24, 168, 720):
        rv[h] = logret.rolling(h, min_periods=h).std() * np.sqrt(24)
    for h in (24, 168):
        hourly[f"rv{h}_pct"] = rv[h].rolling(4320, min_periods=720) \
            .rank(pct=True)
    hourly["rv_ratio"] = rv[24] / rv[168].replace(0.0, np.nan)
    hourly["atr_over_fee"] = (atr / close) / cfg.fee
    # volume z vs same hour-of-week, prior 26 weeks, current excluded
    logv = np.log1p(df["volume"])
    how = df.index.dayofweek * 24 + df.index.hour
    grp = logv.groupby(how)
    prior = grp.shift(1)
    mu = prior.groupby(how).transform(
        lambda s: s.rolling(26, min_periods=8).mean())
    sd = prior.groupby(how).transform(
        lambda s: s.rolling(26, min_periods=8).std())
    hourly["vol_z_how"] = ((logv - mu) / sd.replace(0.0, np.nan)) \
        .where(sd != 0, 0.0).where(logv.notna())
    hourly["aux_close"] = close
    hourly["aux_atr"] = atr
    hourly["aux_sigma24_har"] = har_sigma(rv[24], rv[168], rv[720],
                                          cfg.har_weights)

    bars6 = bd.resample_bars(df, 6)
    bars1d = bd.resample_bars(df, 24)
    feat6 = _ha_features(bars6, "ha6")
    feat6["rsi6h"] = rsi_wilder(bars6["close"], 14)
    feat1d = _ha_features(bars1d, "ha1d")
    feat1d["rsi1d"] = rsi_wilder(bars1d["close"], 14)

    # decision rows: boundaries whose last closed 1h bar exists
    first = df.index[0].ceil("6h")
    if first == df.index[0]:
        first += pd.Timedelta(hours=6)
    last = (df.index[-1] + pd.Timedelta(hours=1)).floor("6h")
    decisions = pd.date_range(first, last, freq="6h")
    decisions = decisions[decisions.hour.isin(DECISION_HOURS_UTC)]

    out = pd.DataFrame(index=decisions)
    out.index.name = "decision_time"
    sampled = hourly.reindex(decisions - pd.Timedelta(hours=1))
    sampled.index = decisions
    out = out.join(sampled)
    s6 = feat6.reindex(decisions - pd.Timedelta(hours=6))
    s6.index = decisions
    out = out.join(s6)
    # last COMPLETED UTC day: at any decision hour the current
    # day bucket is still forming and must never be read
    s1d = feat1d.reindex(decisions.floor("D") - pd.Timedelta(days=1))
    s1d.index = decisions
    out = out.join(s1d)

    how_dec = decisions.dayofweek * 24 + decisions.hour
    out["cal_sin"] = np.sin(2 * np.pi * how_dec / 168)
    out["cal_cos"] = np.cos(2 * np.pi * how_dec / 168)

    if dvol is not None and not dvol.empty:
        dv = dvol["dvol"].reindex(df.index)
        mu = dv.rolling(720, min_periods=168).mean()
        sd = dv.rolling(720, min_periods=168).std()
        z = ((dv - mu) / sd.replace(0.0, np.nan)).where(sd != 0, 0.0) \
            .where(dv.notna())
        gated = pd.DataFrame({"dvol_z": z,
                              "dvol_chg_24h": dv - dv.shift(24)})
        g = gated.reindex(decisions - pd.Timedelta(hours=1))
        g.index = decisions
        out = out.join(g)
    else:
        for name in FEATURES_GATED:
            out[name] = np.nan

    out["aux_r_frac"] = np.maximum(out["aux_sigma24_har"], cfg.r_floor)
    cols = list(FEATURES_CORE) + list(FEATURES_GATED) + \
        ["aux_close", "aux_atr", "aux_sigma24_har", "aux_r_frac"]
    return out[cols]
