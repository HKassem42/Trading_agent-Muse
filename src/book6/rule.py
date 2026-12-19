"""Book #6 candidate-A primary rule (stage 3, no ML) + placebo.

PRE-DECLARED 2026-12-18 BEFORE any evaluation run, from design v2.1
(goals/.../files/next-model-design-2026-12-18/): "Mirrored trend rule —
long and short are exact mirror images." The design names the
ingredients (EMA24 vs EMA72, Donchian position, efficiency ratio) but
no thresholds; the thresholds below are canonical round values chosen
a priori, NOT tuned on data:

  LONG : close > EMA24 > EMA72
         AND donchian72_pos >= 0.80   (top quintile of the 72h range)
         AND er72 >= 0.30             (Kaufman efficiency: trending)
  SHORT: exact mirror
         close < EMA24 < EMA72
         AND donchian72_pos <= 0.20
         AND er72 >= 0.30
  else flat. Any NaN input -> flat.

EMA alignment from the feature frame: ema{24,72}_dist_atr =
(close - EMA)/ATR, so (EMA24 - EMA72)/ATR = ema72_dist_atr -
ema24_dist_atr. close > EMA24 > EMA72  <=>  ema24_dist_atr > 0 and
ema72_dist_atr > ema24_dist_atr. Mirroring negates both distances and
maps donchian72_pos -> 1 - donchian72_pos; er72 is unsigned. The rule
is exactly antisymmetric under that transform (test-pinned).

Changing any threshold is a new trial — record it in the trial ledger.
The meta-gate (stage 4) may only veto/size these candidates; direction
comes from here alone.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RuleParams:
    donchian_hi: float = 0.80   # long needs top-quintile 72h position
    er72_min: float = 0.30      # Kaufman efficiency-ratio floor


def trend_signals(feats: pd.DataFrame,
                  params: RuleParams | None = None) -> pd.DataFrame:
    """Side in {-1, 0, +1} per decision row. Row-local: the signal at T
    is a function of the feature row at T only (features themselves are
    causal — see book6.features leak tests)."""
    p = params or RuleParams()
    d24 = feats["ema24_dist_atr"].to_numpy(float)
    d72 = feats["ema72_dist_atr"].to_numpy(float)
    don = feats["donchian72_pos"].to_numpy(float)
    er = feats["er72"].to_numpy(float)
    ok = ~(np.isnan(d24) | np.isnan(d72) | np.isnan(don) | np.isnan(er))
    # 1e-12 tolerance keeps the mirror exact in floating point
    # (1 - 0.80 = 0.19999... would otherwise exclude don == 0.20)
    eps = 1e-12
    long = ok & (d24 > 0) & (d72 > d24) & (don >= p.donchian_hi - eps) \
        & (er >= p.er72_min - eps)
    short = ok & (d24 < 0) & (d72 < d24) \
        & (don <= 1.0 - p.donchian_hi + eps) & (er >= p.er72_min - eps)
    side = np.zeros(len(feats), dtype=int)
    side[long] = 1
    side[short] = -1
    return pd.DataFrame({"side": side}, index=feats.index)


def placebo_signals(signals: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Random-entry placebo: permute sides across decision rows,
    preserving the exact long/short/flat counts (same candidate
    turnover and mix, timing destroyed). Run through the identical
    backtester/exit policy — the honesty check the rule must beat."""
    rng = np.random.default_rng(seed)
    out = signals.copy()
    out["side"] = rng.permutation(signals["side"].to_numpy())
    return out


def plateau_neighbors(params: RuleParams | None = None,
                      frac: float = 0.20) -> dict[str, RuleParams]:
    """One-at-a-time +/-frac neighbors for the plateau check.
    donchian_hi is perturbed on its offset from the 0.50 midpoint
    (0.80 -> 0.74 / 0.86 at frac=0.20, staying a quintile-style
    threshold); er72_min multiplicatively (0.30 -> 0.24 / 0.36)."""
    p = params or RuleParams()
    offset = p.donchian_hi - 0.5
    return {
        f"donchian_hi-{int(frac * 100)}%": replace(
            p, donchian_hi=0.5 + offset * (1 - frac)),
        f"donchian_hi+{int(frac * 100)}%": replace(
            p, donchian_hi=0.5 + offset * (1 + frac)),
        f"er72_min-{int(frac * 100)}%": replace(
            p, er72_min=p.er72_min * (1 - frac)),
        f"er72_min+{int(frac * 100)}%": replace(
            p, er72_min=p.er72_min * (1 + frac)),
    }
